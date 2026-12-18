"""Offline invariants for the fixed OpenArm checkpoint, no network or hardware needed."""

import unittest

import torch


class TorchSmolTests(unittest.TestCase):
    def test_non_square_rgb_fills_bottom_right_and_preserves_axis_order(self):
        from pi1.smol4090 import resize_rgb

        image = torch.ones(1, 3, 3, 4)
        image[:, 1] = 0.5
        actual = resize_rgb(image)
        self.assertEqual(actual.shape, (1, 3, 512, 512))
        self.assertTrue((actual[:, :, :128] == -1).all())
        torch.testing.assert_close(actual[:, 0, 128:], torch.ones_like(actual[:, 0, 128:]))
        torch.testing.assert_close(actual[:, 1, 128:], torch.zeros_like(actual[:, 1, 128:]))

    def test_spatial_grouping_in_connector_is_row_major(self):
        from pi1.smol4090 import group_patches

        seq = torch.arange(1024).reshape(1, 1024, 1)
        grouped = group_patches(seq)
        self.assertEqual(grouped.shape, (1, 64, 16))
        self.assertEqual(grouped[0, 1].tolist(), [32 * y + x for y in range(4) for x in range(4, 8)])

    def test_visible_keys_and_causal_policy(self):
        from pi1.smol4090 import masks

        valid = torch.tensor([[True, False, True, True]])
        pre, step = masks(valid, 3)
        # Image + text look both ways, except for masked positions and the state.
        self.assertEqual(pre[0, 0].tolist(), [True, False, True, False])
        self.assertFalse(pre[0, 1].any())
        self.assertEqual(pre[0, -1].tolist(), valid[0].tolist())
        self.assertEqual(step[0, 1].tolist(), [True, False, True, True, True, True, False])

    def test_position_rotation_and_broadcast(self):
        from pi1.smol4090 import rotation, rotate

        pos = torch.tensor([[0, 1, 2], [2, 1, 0]])
        vec = torch.zeros(2, 3, 5, 64)
        vec[..., 0] = 1
        out = rotate(vec, rotation(pos))
        self.assertEqual(out.shape, vec.shape)
        torch.testing.assert_close(out[..., 0, 0], pos.float().cos())
        torch.testing.assert_close(out[..., 0, 32], pos.float().sin())
        torch.testing.assert_close(out.norm(dim=-1), vec.norm(dim=-1))


class InferenceInputs(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace
        from evidence.vla4090 import Bundle

        class Tokenizer:
            def encode(self, s):
                return SimpleNamespace(
                    ids=[198 if s == "\n" else 12] + [2] * 47, attention_mask=[1] + [0] * 47
                )

        self.inputs = {
            "observation.images.body_cam": torch.full((1, 3, 4, 4), 0.75),
            "observation.images.wrist_cam": torch.full((1, 3, 4, 4), 0.50),
            "observation.images.right_wrist_cam": torch.full((1, 3, 4, 4), 0.25),
        }
        stats = {
            "observation.state.mean": torch.ones(16),
            "observation.state.std": torch.full((16,), 2.0),
            "action.mean": torch.full((16,), 3.0),
            "action.std": torch.full((16,), 0.5),
        }
        self.bundle = Bundle(None, Tokenizer(), stats)
        self.state = torch.arange(16).float()

    def test_frame_seed_camera_role_masking_and_normalization(self):
        from evidence.vla4090 import prepare
        from evidence.openarm_smol import MODES, NOISE_SEED

        rgb, camera, tokens, mask, normalized, noise = prepare(
            self.bundle, self.inputs, self.state, "pickup", 2575, MODES
        )
        self.assertEqual(rgb[:, 0, 0, 0].tolist(), [-0.5, 0.0, 0.5])
        self.assertEqual(camera[MODES.index("normal")].tolist(), [True] * 3)
        self.assertEqual(camera[MODES.index("no_images")].tolist(), [False] * 3)
        self.assertEqual(camera[MODES.index("no_right")].tolist(), [False, True, True])
        self.assertEqual(camera[MODES.index("no_left")].tolist(), [True, False, True])
        self.assertEqual(camera[MODES.index("no_body")].tolist(), [True, True, False])
        self.assertEqual(tokens[MODES.index("empty_prompt"), 0], 198)
        self.assertEqual(mask.sum().item(), len(MODES))
        torch.testing.assert_close(normalized[0, :16], (self.state - 1) / 2)
        self.assertFalse(normalized[:, 16:].any())
        self.assertFalse(normalized[MODES.index("mean_state")].any())
        expected = torch.randn((1, 50, 32), generator=torch.Generator().manual_seed(NOISE_SEED + 2575))
        self.assertTrue(torch.equal(noise, expected.repeat(len(MODES), 1, 1)))

    def test_bad_rgb_state_mode_and_action_leaks_are_rejected(self):
        from evidence.vla4090 import prepare, CAMERAS

        for bad in [
            {},
            dict(self.inputs, action=torch.zeros(16)),
            {**self.inputs, CAMERAS[0]: torch.full((1, 3, 4, 4), float("nan"))},
            {**self.inputs, CAMERAS[0]: torch.ones((1, 3, 4, 4)) * 1.1},
        ]:
            with self.assertRaises(ValueError):
                prepare(self.bundle, bad, self.state, "pickup", 0, ("normal",))
        for bad in [torch.zeros(32), torch.zeros(1, 16), torch.full((16,), float("inf"))]:
            with self.assertRaises(ValueError):
                prepare(self.bundle, self.inputs, bad, "pickup", 0, ("normal",))
        for modes in [(), ("unknown",), ("normal", "normal")]:
            with self.assertRaises(ValueError):
                prepare(self.bundle, self.inputs, self.state, "pickup", 0, modes)

    def test_chunk_unpadding_denormalization_and_nan_guard(self):
        from evidence.vla4090 import infer_rgb

        class FakePolicy:
            device = torch.device("cpu")
            invalid = False

            def __call__(self, *args):
                out = torch.ones_like(args[-1])
                out[:, :, 16:] = 999
                if self.invalid:
                    out[0, 0, 0] = float("nan")
                return out

        self.bundle.policy = FakePolicy()
        args = self.bundle, self.inputs, self.state, "pickup", 0
        chunk, _ = infer_rgb(*args)
        torch.testing.assert_close(chunk, torch.full((1, 50, 16), 3.5))
        self.bundle.policy.invalid = True
        with self.assertRaises(ValueError):
            infer_rgb(*args)

    def test_weighting_is_by_episode_and_comparison_requires_the_same_frames(self):
        from evidence.vla4090 import aggregate, reference_report
        from copy import deepcopy

        reference = reference_report()
        self.assertEqual(reference["queries"], 315)
        rows = deepcopy(reference["episodes"][:2])
        zero = aggregate(rows, reference)
        self.assertEqual(zero["normal"]["max_abs_query_error_delta"], 0)
        rows[0]["errors"]["normal"]["mean"] += 0.1
        rows[0]["errors"]["normal"]["per_query"][0] += 0.25
        changed = aggregate(rows, reference)["normal"]
        self.assertAlmostEqual(changed["gpu"] - changed["reference_cpu"], 0.05)
        self.assertAlmostEqual(changed["max_abs_query_error_delta"], 0.25)
        rows[0]["frames"][0] += 1
        with self.assertRaises(ValueError):
            aggregate(rows, reference)

    def test_latency_requires_finite_times_and_reports_distribution(self):
        from evidence.vla4090 import timings

        for invalid in ([], [0], [1, float("inf")], [float("nan")]):
            with self.assertRaises(ValueError):
                timings(invalid)
        data = timings([3, 1, 2])
        self.assertEqual(data["p50_ms"], 2.0)
        self.assertAlmostEqual(data["p95_ms"], 2.9)

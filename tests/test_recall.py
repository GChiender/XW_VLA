import unittest

import torch

from pi1 import recall


class RecallTests(unittest.TestCase):
    def test_write_and_revoke_only_visible_colour(self):
        before = torch.tensor([[0, 1], [1, 1], [0, 0], [1, 0]], dtype=torch.bool)
        gates = torch.tensor([[1, 0], [0, 2], [0, 0], [0, 1]])
        expected = [[True, True], [True, False], [False, False], [True, True]]
        self.assertEqual(recall.advance(before, gates).tolist(), expected)
        self.assertEqual(before.tolist(), [[0, 1], [1, 1], [0, 0], [1, 0]])

    def test_order_and_visibility(self):
        from pi1.recall_data import Scene

        scene = Scene.sample(9, torch.Generator().manual_seed(21))
        colour = torch.arange(9) % 2
        frames = scene.clip(colour)
        self.assertTrue(torch.equal(frames.flip(1), scene.clip(colour, reverse=True)))
        self.assertTrue(torch.equal(frames[:, -1], scene.clip(1 - colour)[:, -1]))
        self.assertFalse(torch.equal(frames, scene.clip(1 - colour)))
        self.assertFalse(torch.equal(frames, scene.clip(colour, outside=-1)))

    def test_no_future_context_and_split_replay(self):
        model = recall.VisualMemory().eval()
        frames = torch.rand(5, 13, 3, 16, 16)
        whole = model.read(frames)
        start = model.read(frames[:, :6])
        self.assertTrue(torch.equal(whole[:, :6], start))
        self.assertTrue(torch.equal(whole[:, 5:], model.read(frames[:, 5:], start[:, -1])))
        self.assertTrue(torch.equal(whole.flip(0), model.read(frames.flip(0))))
        with self.assertRaises(ValueError):
            model.read(frames[:, :0])

    def test_training_uses_paired_priors_not_phase_inputs(self):
        from pi1.recall_data import train_batch

        rgb, targets, motion, visible = train_batch(128, torch.Generator().manual_seed(27))
        self.assertEqual(rgb.shape, (128, 2, 3, 16, 16))
        gates = targets[:, :, 0] == targets[:, :, 1]
        self.assertFalse(gates.all(1).any())
        active = gates.any(1)
        self.assertTrue(active.any() and (~active).any())
        self.assertTrue(visible[active].all())
        self.assertTrue(torch.equal(motion[active, 1] > 0, targets[gates][:, 0].bool()))

    def test_pairs_share_the_entire_tail_and_start_from_opposite_colours(self):
        from pi1.recall_eval import paired_cases

        for shift in (0, 2):
            scenes, colour, goal, opening, tail = paired_cases(21, 37, shift)
            self.assertTrue(torch.equal(goal[:21], goal[21:]))
            self.assertTrue(torch.equal(colour[:21], 1 - colour[21:]))
            self.assertGreaterEqual(tail.size(1), 6)
            self.assertTrue(torch.equal(tail[:21], tail[21:]))
            self.assertTrue(torch.equal(opening[:21, -1], opening[21:, -1]))
            self.assertFalse(torch.equal(opening[:21], opening[21:]))
            self.assertTrue(torch.equal(opening.flip(1), scenes.clip(colour, reverse=True)))

    def test_change_only_vertical_training_range(self):
        from pi1.recall_data import Scene

        narrow, wide = [
            Scene.sample(128, torch.Generator().manual_seed(31), vertical_range=r) for r in (0.65, 2.65)
        ]
        self.assertTrue(torch.equal(narrow.centre[:, 0], wide.centre[:, 0]))
        self.assertTrue(torch.equal(narrow.gain, wide.gain))
        self.assertTrue(torch.equal(narrow.path, wide.path))
        self.assertLessEqual((narrow.centre[:, 1] - 7.5).abs().max().item(), 0.651)
        self.assertGreater((wide.centre[:, 1] - 7.5).abs().max().item(), 2.5)

    def test_a_transient_clear_is_a_failure_even_if_recovered(self):
        from pi1.recall_eval import all_frames

        expected = torch.ones((2, 3, 2), dtype=torch.bool)
        actual = expected.clone()
        actual[0, 1, 1] = False
        self.assertEqual(all_frames(actual, expected).tolist(), [False, True])

    def test_training_data_seed_cannot_be_used_for_eval(self):
        from pathlib import Path
        from pi1.recall_eval import run
        import tempfile

        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            torch.save(
                dict(config={"seed": 31}, state=recall.VisualMemory().state_dict()), Path(tmp) / "31.pt"
            )
            with self.assertRaisesRegex(ValueError, "training"):
                run(Path(tmp), 1, 1031, root / "runs/gqa/model.pt")

    def test_visible_rim_alignment_uses_only_each_image_and_does_not_wrap(self):
        frames = torch.zeros(1, 3, 3, 16, 16)
        frames[0, 0, :, 4:6, 3:8] = 0.4
        frames[0, 1, :, 10:12, 3:8] = 0.4
        frames[0, 0, 0, 14, 4] = 0.97
        frames[0, 2, 0, 1, 2] = 1
        aligned = recall.centre_on_rim(frames)
        self.assertTrue(torch.equal(aligned[0, 0], aligned[0, 1]))
        self.assertTrue(torch.equal(aligned[0, 2], frames[0, 2]))
        self.assertEqual(aligned[0, 0, :, 7:9, 3:8].min().item(), frames[0, 0].amin(0).max().item())
        self.assertTrue(torch.equal(aligned[:, :1], recall.centre_on_rim(frames[:, :1])))

    def test_archived_memory_depends_on_pre_window_events(self):
        from pathlib import Path
        from pi1.recall_eval import evaluate_memory, read_model

        root = Path(__file__).resolve().parents[1]
        model, _ = read_model(root / "runs/recall_wide/31_motion.pt")
        result, _, _, _ = evaluate_memory(model, 16, 26121973, 0)
        self.assertEqual(result["normal"]["pairs"], 16)
        self.assertEqual(result["erased"]["pairs"], 0)
        self.assertEqual(result["erased"]["correct"], 16)
        self.assertEqual(result["swapped"]["correct"], 0)
        self.assertEqual(result["strict_through_slip"], 32)
        self.assertEqual(result["false_clear_outside_ever"], 0)

    def test_motion_supervision_changes_encoder_gradient_only_if_enabled(self):
        from pi1.recall_data import train_batch
        from pi1.recall_train import loss

        model = recall.VisualMemory()
        batch = train_batch(64, torch.Generator().manual_seed(203))

        def grads(weight):
            value, _, _ = loss(model, batch, weight)
            return torch.autograd.grad(
                value, (model.encoder[0].weight, model.motion.weight, model.gates.weight)
            )

        a, b = grads(0), grads(0.25)
        self.assertFalse(torch.allclose(a[0], b[0]))
        self.assertEqual(a[1].count_nonzero().item(), 0)
        self.assertGreater(b[1].count_nonzero().item(), 0)
        self.assertTrue(torch.equal(a[2], b[2]))

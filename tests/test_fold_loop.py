"""Use a stateful policy double to test causality and scoring without weights."""

from importlib.util import find_spec
import math
import unittest

import numpy as np
import torch
from pi1.cloth4090 import LiveCloth, simulate


class Stepper:
    def __init__(self):
        self.calls = []

    def predict(self, state, rgb, tasks, seeds):
        self.calls.append((state.copy(), rgb.copy(), tasks, list(seeds)))
        actions = np.repeat(state[:, None], 50, axis=1)
        actions[:, :2, 7] += 0.05
        actions[:, 2:, 7] = 0.0
        return dict(actions=actions, ms=0.1, peak_bytes=42, tokens=np.zeros((len(state), 16), np.int64))


def pose():
    q = torch.zeros(2, 16)
    q[:, [3, 11]] = math.pi / 2
    return q


def camera(p, tip, rotation, width, side):
    x = (p[..., 0].mean((1, 2)) * 1000 + 90).to(torch.uint8)
    return x[:, None, None, None, None].expand(-1, 2, side, side, 3).clone()


class LoopTests(unittest.TestCase):
    def test_policy_sees_executed_state_and_only_first_two_frames_run(self):
        self.assertIsNotNone(find_spec("pi1.fold_env"), "missing interactive rollout")
        from pi1.fold_env import rollout

        s = LiveCloth(2, n=5, seed=78)
        policy = Stepper()
        t = rollout(
            s,
            pose(),
            policy,
            "fold",
            stride=2,
            cycles=3,
            seeds=[500, 510],
            shift=0.03,
            camera=camera,
            side=48,
        )
        self.assertEqual(len(policy.calls), 3)
        self.assertEqual(t["state"].shape, (2, 37, 16))
        self.assertEqual(t["sample"].shape, (2, 3, 50, 16))
        self.assertTrue(np.all(policy.calls[1][1] > policy.calls[0][1]))
        self.assertEqual(policy.calls[1][2], ["fold"] * 2)
        self.assertTrue(t["slew"][:, 1].all())
        np.testing.assert_allclose(policy.calls[1][0][:, 7], 0.04)
        np.testing.assert_allclose(t["state"][:, 2, 7], 0.04)
        np.testing.assert_allclose(t["sample"][:, 0, 1, 7], 0.05)
        np.testing.assert_array_equal(t["state"][:, -30:], np.repeat(t["state"][:, 6:7], 30, axis=1))
        np.testing.assert_array_equal(t["noise"][:, 1], policy.calls[1][3])
        self.assertFalse(t["held"].any())

    def test_only_vision_is_frozen_disturbance_has_identical_prefix(self):
        from pi1.fold_env import rollout

        base, live, fixed = Stepper(), Stepper(), Stepper()

        def run(policy, shift, mode):
            return rollout(
                LiveCloth(2, n=5, seed=78),
                pose(),
                policy,
                "x",
                seeds=[600, 610],
                stride=2,
                cycles=2,
                mode=mode,
                shift=shift,
                camera=camera,
                side=36,
            )

        t0 = run(base, 0.0, "live")
        t1 = run(live, 0.03, "live")
        t2 = run(fixed, 0.03, "frozen")
        np.testing.assert_array_equal(t1["mesh"][:, :2], t0["mesh"][:, :2])
        np.testing.assert_array_equal(t1["sample"][:, 0], t0["sample"][:, 0])
        np.testing.assert_array_equal(t1["noise"], t2["noise"])
        from pi1.fold_env import fold_scores

        for r in fold_scores(t1, 0.36, 0.48):
            self.assertLess(r["far_max_mm"], 0.01)
        np.testing.assert_array_equal(fixed.calls[1][1], live.calls[0][1])
        np.testing.assert_array_equal(fixed.calls[1][0], live.calls[1][0])
        self.assertTrue(np.any(fixed.calls[1][0] != fixed.calls[0][0]))
        self.assertTrue(np.any(fixed.calls[1][1] != live.calls[1][1]))
        self.assertFalse(np.array_equal(t2["observed"], t2["provided"]))
        for step in (0, 26):
            with self.assertRaises(ValueError):
                rollout(LiveCloth(2), pose(), fixed, "x", seeds=[55, 56], stride=step)

    def test_no_pair_no_release_and_real_fold_are_separated(self):
        from pi1.fold_env import fold_scores

        ref = simulate(3, seed=34, n=7, steps=80)
        ref["closed"][1, :, 0] = False
        ref["closed"][2, 40:] = True
        x = simulate(3, seed=34, n=7, steps=80, replay=ref)

        def pad(a):
            return torch.cat([a, a[:, -1:].expand(-1, 30, *a.shape[2:])], 1).numpy()

        t = dict(
            mesh=pad(x["positions"]),
            jaw=pad(x["grippers"]),
            held=pad(x["attached"]),
            closed=pad(x["closed"]),
            tip=pad(x["grippers"]),
        )
        rows = fold_scores(t, 0.36, 0.48)
        self.assertEqual([r["both"] for r in rows], [True, False, True])
        self.assertEqual([r["released"] for r in rows], [True, False, False])
        self.assertLess(rows[0]["pair_mm"], rows[1]["pair_mm"])
        self.assertEqual(rows[0]["end_speed_mm_s"], 0)
        self.assertIsNone(rows[1]["release_at"])
        self.assertEqual(rows[2]["end_held"], [True, True])
        self.assertTrue(rows[0]["stable_release"])
        t["mesh"][0, -1, 0, 0, 1] = float("nan")
        with self.assertRaises(ValueError):
            fold_scores(t, 0.36, 0.48)


class AuditTests(unittest.TestCase):
    def test_missing_query_and_wrong_prefix_are_detected(self):
        self.assertIsNotNone(find_spec("evidence.fold_audit"))
        from evidence.fold_audit import validate_trace
        from pi1.fold_env import rollout

        conf = dict(kind="pi05", stride=2, cycles=3, mode="frozen", shift=0.0, noise=[610, 620], batch=2)
        t = rollout(
            LiveCloth(2, n=5, seed=10),
            pose(),
            Stepper(),
            "test",
            seeds=conf["noise"],
            cycles=3,
            stride=2,
            mode="frozen",
            camera=camera,
            side=36,
        )
        validate_trace(t, conf)
        for k, key in [
            ("command", (1, 2, 0)),
            ("sample", (0, 2, 1, 0)),
            ("tip", (0, 1, 1, 2)),
            ("held", (1, 0, 1)),
            ("noise", (1, 2)),
            ("observed", (1, 0)),
            ("state", (1, 6, 1)),
        ]:
            with self.subTest(field=k):
                corrupt = t[k].copy()
                corrupt[key] = b"bad" if corrupt.dtype.kind == "S" else 1 - corrupt[key]
                with self.assertRaises(ValueError):
                    validate_trace({**t, k: corrupt}, conf)
        with self.assertRaises(ValueError):
            validate_trace({**t, "sample": t["sample"][:, :-1]}, conf)


class WristOnlyTests(unittest.TestCase):
    def test_assist_has_no_overhead_and_uses_only_wrist_stream(self):
        if not find_spec("warp"):
            self.skipTest("optional render")
        from unittest.mock import patch
        from pi1.fold_env import rollout

        class Receiver:
            sensor = "wrist"

            def __call__(self, q, rgb, action, k):
                if rgb.ndim != 5:
                    raise AssertionError("wrong sensor")
                return action[:, :k], {}

        with patch("pi1.fold_camera.overhead", side_effect=AssertionError("privileged camera")):
            t = rollout(
                LiveCloth(2, n=5, seed=781),
                pose(),
                Stepper(),
                "x",
                seeds=[1, 2],
                cycles=2,
                stride=2,
                shift=0.03,
                adapter=Receiver(),
                body_mode="live",
                camera=camera,
                side=48,
            )
        np.testing.assert_array_equal(t["assist_input"], t["observed"])
        self.assertNotIn("body_seen", t)


class FoldQuality(unittest.TestCase):
    def test_projected_coverage_and_unsafe_overextension_flagged_separately(self):
        self.assertIsNotNone(find_spec("evidence.fold_quality"))
        if not find_spec("cv2"):
            self.skipTest("optional vision")
        from evidence.fold_quality import coverage, conservative

        flat = LiveCloth(1, n=7, width=0.34, length=0.22, spread=0.0).mesh[0].numpy()
        self.assertLess(coverage(flat), 0.012)
        flat[:3] = flat[-3:][::-1]
        self.assertGreater(coverage(flat), 0.999)
        stats = dict(
            screen=True,
            open_end=True,
            paired_iou=0.91,
            support_fraction=0.7,
            max_stretch=0.07,
            worst_below_mm=0,
            peak_ik_mm=0.2,
            end_speed_mm_s=0.07,
        )
        self.assertTrue(conservative(stats))
        for k, v in [
            ("screen", False),
            ("open_end", False),
            ("paired_iou", 0.69),
            ("support_fraction", 0.3),
            ("max_stretch", 0.42),
            ("worst_below_mm", 4),
            ("peak_ik_mm", 12),
            ("end_speed_mm_s", 14),
        ]:
            self.assertFalse(conservative({**stats, k: v}), k)


class InterventionTests(unittest.TestCase):
    def test_only_declared_sensor_and_input_can_reach_assist(self):
        from evidence import fold_audit

        self.assertTrue(hasattr(fold_audit, "check_auxiliary"))
        seen = np.array([[b"a" * 64, b"b" * 64]])
        t = dict(observed=seen, assist_input=seen)
        cfg = dict(sensor="wrist", body_mode="live")
        fold_audit.check_auxiliary(t, cfg)
        corrupt = {**t, "assist_input": seen[:, ::-1]}
        with self.assertRaises(ValueError):
            fold_audit.check_auxiliary(corrupt, cfg)
        with self.assertRaises(ValueError):
            fold_audit.check_auxiliary({**t, "body_seen": seen}, cfg)
        with self.assertRaises(ValueError):
            fold_audit.check_auxiliary(t, {**cfg, "body_mode": "frozen"})
        fold_audit.check_auxiliary(
            {**t, "assist_input": np.repeat(seen[:, :1], 2, axis=1)}, {**cfg, "body_mode": "frozen"}
        )

    def test_pairs_reject_post_hoc_changes_and_nonidentical_prefix(self):
        self.assertIsNotNone(find_spec("evidence.fold_summary"))
        from evidence.fold_summary import paired_prefix

        t = {
            k: np.zeros((2, 5, 1), np.float32)
            for k in ("sample", "command", "state", "noise", "held", "observed", "mesh", "tokens")
        }
        t["mesh"] = np.zeros((2, 5, 3, 3, 3), np.float32)
        other = {k: v.copy() for k, v in t.items()}
        other["mesh"][:, 2:, :, :, 0] = 0.030
        paired_prefix(t, other, 2, 0.030)
        for k in ("state", "command", "sample", "noise", "mesh", "observed", "tokens", "held"):
            bad = other[k].copy()
            bad[:, 0] = 1.0
            with self.subTest(field=k), self.assertRaises(ValueError):
                paired_prefix(t, {**other, k: bad}, 2, 0.030)
        with self.assertRaises(ValueError):
            paired_prefix(t, other, 2, -0.03)


class ComparisonTests(unittest.TestCase):
    def test_direct_and_frozen_groups_are_not_conflated_with_geometry(self):
        from evidence import fold_summary as f

        self.assertTrue(hasattr(f, "paired_groups"))
        base = [dict(group="A", index=0, strict=True)]
        other = [dict(group="A", index=0, strict=False)]
        groups = {
            "vary.live.shift.servo.live.wrist": base,
            "vary.live.shift": other,
            "vary.frozen.shift": other,
            "large.live.0": base,
        }
        result = f.paired_groups(groups)
        self.assertEqual(set(result), {"vary.live.shift", "vary.frozen.shift"})
        self.assertEqual(result["vary.live.shift"]["only_assist"], 1)
        t = dict(
            sample=np.zeros((1, 2, 2, 16), np.float32),
            tip=np.zeros((1, 5, 2, 3), np.float32),
            observed=np.array([[1, 4]]),
            provided=np.array([[1, 1]]),
            assist_input=np.array([[1, 4]]),
        )
        compared = f.contrasts({**t, "observed": np.array([[1, 2]])}, t, 2)
        self.assertEqual(compared["changed_scene"], 1)
        self.assertEqual(compared["model_updated"], 0)
        self.assertEqual(compared["locator_updated"], 1)

    def test_same_shift_separates_image_path_from_action_path(self):
        from evidence import fold_summary as f

        self.assertTrue(hasattr(f, "intervention"))
        t = {
            k: np.zeros((2, 5, 1))
            for k in (
                "state",
                "sample",
                "tokens",
                "noise",
                "mesh",
                "observed",
                "provided",
                "assist_input",
                "command",
            )
        }
        extra = {k: v.copy() for k, v in t.items()}
        extra["assist_input"][0, 1] = 1.0
        extra["command"][0, 4] = 2.0
        result = f.intervention(t, extra, 2, "freeze_locator")
        self.assertEqual(result["changed_sample"], 0)
        self.assertEqual(result["changed_assist_input"], 1)
        self.assertEqual(result["changed_command"], 1)
        extra["sample"][0, 1] = 2.0
        with self.assertRaises(ValueError):
            f.intervention(t, extra, 2, "freeze_locator")


class EdgeTests(unittest.TestCase):
    def test_no_intervention_without_second_query(self):
        from evidence import fold_audit as audit

        self.assertTrue(hasattr(audit, "shift_at"))
        self.assertFalse(audit.shift_at(dict(shift=0.03, cycles=1, stride=25), 25))
        self.assertTrue(audit.shift_at(dict(shift=0.03, cycles=2, stride=25), 25))
        self.assertFalse(audit.shift_at(dict(shift=0.03, cycles=2, stride=25), 24))
        self.assertFalse(audit.shift_at(dict(kind="demo"), 25))

    def test_camera_table_boundary_is_scored_even_when_solver_supports_cloth(self):
        from evidence import fold_summary as summary

        self.assertTrue(hasattr(summary, "overflow"))
        x = np.asarray([[0.55, 0.375, 0.0], [-0.55, -0.275, 0.1], [0.2, -0.30, 0.1], [0.56, 0.0, 0.03]])
        np.testing.assert_allclose(summary.overflow(x), [0.0, 0.0, 0.025, 0.01], atol=1.0e-6)

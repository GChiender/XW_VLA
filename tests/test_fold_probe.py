"""Only the simulated environment knows whether a closure acquired a corner."""

from importlib.util import find_spec
import inspect
import unittest
import numpy as np

import torch


class ProofTests(unittest.TestCase):
    def test_observing_a_miss_is_distinct_from_acting_on_it(self):
        from evidence.fold_recovery_summary import outcomes

        t = dict(
            held=np.zeros((1, 5, 2), bool),
            probe_inspect=np.array([[False, True]]),
            probe_lift=np.array([[True, False]]),
            retry=np.zeros((1, 2, 2), bool),
            probe_visible=np.array([[[False, False], [True, False]]]),
            extra_pixels=np.array([[[0, 0], [48, 0]]]),
            suppressed=np.array([[True, False]]),
        )
        rows = [{}]
        outcomes(t, rows, 2)
        self.assertEqual(rows[0]["missing_not_retried"], 2)
        self.assertEqual(rows[0]["valid_miss_unflagged"], 0)
        self.assertEqual(rows[0]["invalid_missing"], 1)
        t["extra_pixels"][0, 1, 0] = 100
        outcomes(t, rows, 2)
        self.assertEqual(rows[0]["valid_miss_unflagged"], 1)
        # An invalid image can still contain yellow. It is counted separately.
        t["extra_pixels"][0, 1, 1] = 100
        outcomes(t, rows, 2)
        self.assertEqual(rows[0]["valid_miss_unflagged"], 1)
        self.assertEqual(rows[0]["invalid_missing"], 1)

    def test_missing_hand_decision_is_compared_with_actual_pins_only_afterwards(self):
        from evidence.fold_recovery_summary import outcomes

        # The first row missed left, the second never reached the probe phase.
        t = {
            "held": np.zeros((2, 7, 2), bool),
            "probe_inspect": np.array([[False, True, False], [False] * 3]),
            "probe_lift": np.array([[True, False, False], [False] * 3]),
            "retry": np.zeros((2, 3, 2), bool),
            "probe_visible": np.ones((2, 3, 2), bool),
            "extra_pixels": np.zeros((2, 3, 2), int),
            "suppressed": np.array([[True, False], [False, False]]),
        }
        t["held"][0, :, 1] = True
        t["held"][0, 4:, 0] = True
        t["retry"][0, 1, 0] = True
        r = [{}, {}]
        outcomes(t, r, 2)
        self.assertEqual(r[0]["inspected_at"], 2)
        self.assertEqual(r[0]["restored"], 1)
        self.assertEqual(r[0]["incorrect_retries"], 0)
        self.assertEqual(r[0]["unnecessary_releases"], 0)
        self.assertIsNone(r[1]["inspected_at"])
        self.assertEqual(r[1]["restored"], 0)
        t["retry"][0, 0, 0] = True
        with self.assertRaises(ValueError):
            outcomes(t, [{}, {}], 2)

    def test_check_only_diverges_after_the_inspection_query(self):
        from evidence.fold_recovery_summary import paired_at

        t = {
            k: np.zeros((1, 6, 1))
            for k in ("state", "command", "mesh", "held", "provided", "tokens", "sample", "noise", "observed")
        }
        other = {k: x.copy() for k, x in t.items()}
        other["state"][0, 3] += 1
        paired_at(t, other, 0, 1, 2)
        other["provided"][0, 1] += 1
        with self.assertRaises(ValueError):
            paired_at(t, other, 0, 1, 2)

    def test_plan_rejects_same_noise_and_missing_comparators(self):
        from evidence.fold_recover import validate
        import json
        from pathlib import Path

        plan = json.loads((Path(__file__).resolve().parents[1] / "runs/fold_loop/recover.json").read_text())
        validate(plan)
        with self.assertRaises(ValueError):
            validate([plan[0], {**plan[1], "noise": plan[0]["noise"]}])
        with self.assertRaises(ValueError):
            validate([plan[0], {**plan[1], "cases": plan[1]["cases"][:-1]}])


class MissTests(unittest.TestCase):
    def test_fault_is_once_on_rising_edge_not_sustained_or_cross_hand(self):
        self.assertIsNotNone(find_spec("pi1.fold_probe"))
        from pi1.fold_probe import FirstMiss

        s = FirstMiss(2, n=5, miss="left", seed=22)
        tips = s.mesh[:, 0, [0, -1]].clone()
        shut = torch.ones(2, 2, dtype=torch.bool)
        s.start(tips, ~shut)
        s.step(tips, shut)
        self.assertTrue(s.closed.all())
        self.assertEqual(s.held.tolist(), [[False, True]] * 2)
        s.step(tips, shut)
        self.assertFalse(s.held[:, 0].any())
        opened = shut.clone()
        opened[:, 0] = False
        s.step(tips, opened)
        s.step(tips, shut)
        self.assertTrue(s.held.all())
        self.assertEqual(s.suppressed.tolist(), [[1, 0], [1, 0]])
        with self.assertRaises(ValueError):
            FirstMiss(1, miss="normal-ish")

    def test_control_path_matches_original_step_when_unperturbed(self):
        from pi1.fold_probe import FirstMiss
        from pi1.cloth4090 import LiveCloth

        a, b = FirstMiss(3, miss="none", n=5, seed=12), LiveCloth(3, n=5, seed=12)
        tip = a.mesh[:, 0, [0, -1]].clone()
        closed = torch.ones(3, 2, dtype=torch.bool)
        for s in [a, b]:
            s.start(tip, ~closed)
            s.step(tip, closed)
            s.step(tip + torch.tensor([0.0, 0.0, 0.004]), closed)
        self.assertTrue(torch.equal(a.mesh, b.mesh))
        self.assertTrue(torch.equal(a.held, b.held))


class ProbeTests(unittest.TestCase):
    def test_detector_uses_only_present_rgb_pose_and_prior_corner_estimate(self):
        from pi1.fold_probe import evidence, Probe

        self.assertEqual(
            list(inspect.signature(Probe.__call__).parameters), ["self", "q", "image", "sample", "stride"]
        )
        self.assertEqual(list(inspect.signature(evidence).parameters), ["q", "rgb", "corners"])
        rgb = torch.zeros(3, 2, 240, 320, 3, dtype=torch.uint8)
        q = torch.ones(3, 16)
        corners = torch.rand(3, 2, 2, 2)
        extra, valid = evidence(q, rgb, corners)
        self.assertEqual(tuple(extra.shape), (3, 2))
        self.assertFalse(valid.any())
        with self.assertRaises(ValueError):
            evidence(q, rgb[:, :, :120], corners)
        with self.assertRaises(ValueError):
            Probe("use_contacts")

    def test_threshold_and_masking_consume_no_contact_or_scene_id(self):
        from pi1.fold_probe import decisions

        counts = torch.tensor([[94, 95], [22, 251], [0, 0]])
        usable = torch.tensor([[True, True], [True, True], [False, False]])
        active = torch.tensor([True, False, True])
        self.assertEqual(
            decisions(counts, usable, active, "select").tolist(),
            [[True, False], [False, False], [False, False]],
        )
        self.assertFalse(decisions(counts, usable, active, "observe").any())
        self.assertEqual(
            decisions(counts, usable, active, "always").tolist(), [[True, True], [False, False], [True, True]]
        )

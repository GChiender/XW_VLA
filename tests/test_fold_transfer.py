"""Counterfactual and denominator checks for fresh cross-size verification."""

import unittest
import numpy as np


class TransferTests(unittest.TestCase):
    def test_only_first_intent_is_a_commit_and_existing_narrowing_is_not_new(self):
        from evidence.fold_transfer import augment_rows

        t = {
            "sample": np.full((1, 4, 50, 16), 0.03, dtype="f"),
            "anticipated_close": np.ones((1, 4, 2), bool),
            "grasp": np.array([[[0, 0], [1, 0], [1, 1], [1, 1]]], bool),
        }
        t["sample"][0, 2, :4, 15] = 0.05
        rows = [dict(peak_ik_mm=0.03)]
        augment_rows(t, rows)
        self.assertEqual(rows[0]["forecast_hand_blocks"], 8)
        self.assertEqual(rows[0]["intent_changes"], 2)
        self.assertEqual(rows[0]["forecast_at_intent"], 2)
        self.assertEqual(rows[0]["forecast_only_narrowing"], 1)
        self.assertEqual(rows[0]["forecast_after_intent"], 3)

    def test_black_model_camera_is_an_intervention_at_query_zero_only(self):
        from evidence.fold_summary import intervention
        from hashlib import sha256

        image = sha256(bytes(2 * 240 * 320 * 3)).hexdigest().encode()
        base = {
            k: np.zeros((2, 5, 1))
            for k in ("tokens", "sample", "state", "command", "mesh", "noise", "observed", "assist_input")
        }
        base["provided"] = np.full((2, 2), b"x" * 64)
        black = {**base, "provided": np.full((2, 2), image), "command": base["command"].copy()}
        black["command"][:, 1] = 1
        report = intervention(base, black, 2, "black")
        self.assertEqual(report["query"], 0)
        self.assertEqual(report["changed_provided"], 2)
        self.assertEqual(report["changed_command"], 2)
        for key in ("tokens", "assist_input", "provided"):
            broken = {**black, key: black[key].copy()}
            broken[key][0, 0] = 1
            with self.assertRaises(ValueError):
                intervention(base, broken, 2, "black")

    def test_pair_requires_same_friction_state_pixels_and_first_proposal(self):
        from evidence.fold_transfer import first_observation, check_match

        a = dict(
            state=np.zeros((2, 3, 16)),
            mesh=np.zeros((2, 3, 5, 5, 3)),
            observed=np.full((2, 3), b"obs"),
            noise=np.arange(6).reshape(2, 3),
            provided=np.full((2, 3), b"obs"),
            friction=np.array([0.1, 0.2]),
            tokens=np.zeros((2, 3, 7)),
            sample=np.zeros((2, 3, 50, 16)),
        )
        ref = first_observation(a)
        a["mesh"][:, 1:] += 1
        check_match(ref, first_observation(a), True)
        for key in a:
            fake = {k: x.copy() for k, x in a.items()}
            fake[key][0] = b"new" if fake[key].dtype.kind == "S" else 5
            if key in ("provided", "tokens", "sample"):
                check_match(ref, first_observation(fake), False)
            else:
                with self.assertRaises(ValueError):
                    check_match(ref, first_observation(fake), False)
            with self.assertRaises(ValueError):
                check_match(ref, first_observation(fake), True)

    def test_shifted_scene_names_do_not_collapse_with_no_disturbance(self):
        from evidence.fold_transfer import normalized

        g = dict(shift=-30)
        self.assertEqual(
            normalized("large.servo.branch.live.live.-30", g), "large.servo.branch.live.live.shift"
        )
        self.assertEqual(normalized("large.servo.branch.live.live.0", g), "large.servo.branch.live.live.0")
        with self.assertRaises(ValueError):
            normalized("large.servo.branch.live.live.30", g)
        with self.assertRaises(ValueError):
            normalized("large.servo.branch.live.live.0.0", g)

    def test_signed_trajectory_changes_remain_separate_from_solver_error(self):
        from evidence.fold_transfer import augment_rows

        t = {
            "ik_original_error": np.array([[[0.043, 0.006]], [[0.0001, 0.001]]]),
            "height_adjustment": np.array([[[0.043, 0.005]], [[0.0, 0.0]]]),
            "anticipated_close": np.array([[[1, 1]], [[1, 0]]], bool),
        }
        rows = [dict(peak_ik_mm=0.20), dict(peak_ik_mm=1.0)]
        augment_rows(t, rows)
        self.assertEqual(rows[0]["peak_ik_mm"], 0.20)
        self.assertAlmostEqual(rows[0]["original_target_error_mm"], 43)
        self.assertEqual(rows[1]["forecast_hand_blocks"], 1)
        self.assertEqual(rows[1]["height_adjustment_mm"], 0)

    def test_reject_missing_coverage_and_unverified_reinference(self):
        from evidence.fold_transfer import match_proof

        item = dict(sha256="a", n=16, model=True, helper=True, cycles=26)
        audit = dict(sha256="a", n=16, cameras=True, resimulated=True, controller=True)
        repeat = dict(
            sha256="a", queries=416, exact_queries=416, max_difference=0.0, original="h", recomputed="h"
        )
        match_proof(item, audit, repeat)
        for name, value in [
            ("queries", 415),
            ("sha256", "b"),
            ("exact_queries", 412),
            ("max_difference", 0.01),
            ("recomputed", "j"),
        ]:
            with self.assertRaises(ValueError):
                match_proof(item, audit, {**repeat, name: value})
        with self.assertRaises(ValueError):
            match_proof(item, {**audit, "controller": False}, repeat)
        with self.assertRaises(ValueError):
            match_proof(item, {**audit, "resimulated": False}, repeat)
        with self.assertRaises(ValueError):
            match_proof(item, audit, None)
        match_proof({**item, "model": False}, audit, None)

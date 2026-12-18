"""Small CPU regressions. Synthetic cloth only; no simulator plugins or devices."""

import unittest

import torch

from pi1.cloth4090 import metrics, simulate


class TestCloth(unittest.TestCase):
    def test_grasp_then_release_closes_gap_compared_with_same_motion_open(self):
        spec = dict(batch=2, seed=17, n=9, steps=60)
        run = simulate(**spec)
        idle = simulate(**spec, grasp=False, replay=run)
        self.assertEqual(tuple(run["positions"].shape), (2, 60, 9, 9, 3))
        self.assertTrue(run["attached"].any(dim=1).all())
        self.assertFalse(run["attached"][:, -1].any())
        self.assertFalse(idle["attached"].any())
        self.assertTrue((run["positions"][:, :, 1:-1, 1:-1, 2].amax((1, 2, 3)) > 0).all())
        actual, baseline = metrics(run), metrics(idle)
        self.assertTrue((actual["pair_gap_m"] < baseline["pair_gap_m"]).all())
        self.assertTrue((actual["corner_gap_m"] < baseline["corner_gap_m"]).all())
        self.assertTrue((actual["max_stretch"] > 0).all())
        self.assertTrue((actual["table_penetration_m"] == 0).all())

    def test_settled_fold_has_distinct_layers_and_undisturbed_table(self):
        run = simulate(1, seed=17)
        p = run["positions"][0, -1]
        # Top corners are over originally distant material. They must not
        # be projected to the identical plane as the bottom corners.
        self.assertTrue((p[0, [0, -1], 2] > p[-1, [0, -1], 2]).all())
        self.assertTrue((p[..., 2] == 0).any())

    def test_bad_replay_fails_before_solving(self):
        args = dict(batch=1, n=5, steps=3)
        p = torch.zeros(1, 3, 2, 3)
        c = torch.zeros(1, 3, 2, dtype=torch.bool)
        for jaw, closed in [
            (p, c.float()),
            (p[:, :2], c),
            (p, c[:, :2]),
            (p + float("nan"), c),
            (p - 1, c),
        ]:
            with self.subTest(shape=jaw.shape, dtype=closed.dtype):
                with self.assertRaises(ValueError):
                    simulate(**args, replay={"grippers": jaw, "closed": closed})
        with self.assertRaises(ValueError):
            simulate(batch=0)

    def test_replay_is_exact_and_rng_is_local(self):
        spec = dict(batch=2, seed=905, n=7, steps=39)
        saved = torch.random.get_rng_state()
        first = simulate(**spec)
        second = simulate(**spec, replay=first)
        self.assertTrue(torch.equal(saved, torch.random.get_rng_state()))
        self.assertFalse(torch.equal(first["positions"][0, 0], first["positions"][1, 0]))
        self.assertTrue(torch.equal(first["positions"], second["positions"]))
        self.assertTrue(torch.equal(first["attached"], second["attached"]))
        for key, value in metrics(first).items():
            self.assertEqual(value.shape, (2,), key)
            self.assertTrue(torch.isfinite(value).all(), key)

    def test_missed_contact_and_late_closed_approach_do_not_capture(self):
        spec = dict(batch=2, seed=7, n=7, steps=40)
        ref = simulate(**spec)
        jaw = ref["grippers"].clone()
        # One arm misses on trial 0. Both already closed in the air on trial 1.
        jaw[0, :, 1, 0] += 0.05
        closed = ref["closed"].clone()
        closed[1] = True
        run = simulate(**spec, replay={"grippers": jaw, "closed": closed})
        self.assertTrue(torch.equal(run["attached"][0, :, 0], closed[0, :, 0]))
        self.assertFalse(run["attached"][0, :, 1].any())
        self.assertFalse(run["attached"][1].any())
        self.assertFalse(run["positions"][1, :, ..., 2].any())

    def test_release_in_midair_drops_both_corners(self):
        spec = dict(batch=1, seed=71, n=7, steps=36)
        ref = simulate(**spec)
        closed = ref["closed"].clone()
        closed[:, 15:] = False
        drop = simulate(**spec, replay={"grippers": ref["grippers"], "closed": closed})
        self.assertTrue(torch.equal(drop["positions"][:, :15], ref["positions"][:, :15]))
        self.assertFalse(drop["attached"][:, 15:].any())
        heights = drop["positions"][0, :, 0, [0, -1], 2]
        self.assertTrue((heights[-1] < heights[14]).all())

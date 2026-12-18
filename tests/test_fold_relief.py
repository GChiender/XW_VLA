import unittest

import numpy as np
import torch

from evidence import fold_relief as relief
from pi1.cloth4090 import LiveCloth


class Relief(unittest.TestCase):
    def test_profile_only_uses_the_final_frame_and_retains_the_failed_flat_case(self):
        p = np.zeros((3, 2, 3, 3, 3), np.float32)
        p[:, 0, ..., 2] = 1.0
        p[0, -1, :, :, 2] = [[0, 0, 0], [0.01, 0.02, 0.03], [0.004, 0.004, 0.004]]
        p[1, -1, ..., 2] = 0.01
        p[2, 0, ..., 0] = 0.56
        rows = [dict(strict=ok) for ok in (True, True, False)]
        relief.annotate({"mesh": p, "tip": np.zeros((3, 2, 2, 3))}, rows)
        self.assertAlmostEqual(rows[0].get("peak_mm", 0), 30.0, places=4)
        self.assertEqual(rows[0]["peak_mm"], float(p[0, -1, ..., 2].max()) * 1000.0)
        self.assertAlmostEqual(rows[0]["above_10_fraction"], 2 / 9)
        np.testing.assert_allclose(rows[0]["profile_mm"], [0, 20, 4], atol=1e-5)
        self.assertEqual([r["strict_and_below_or_at_10"] for r in rows], [False, True, False])
        self.assertAlmostEqual(rows[2]["outside_peak_mm"], 10.0, places=4)
        self.assertEqual([r["strict"] for r in rows], [True, True, False])

    def test_reject_nonfinite_or_even_mesh(self):
        for n, z in ((3, np.nan), (4, 0.0)):
            with self.assertRaises(ValueError):
                relief.annotate(
                    {"mesh": np.full((1, 3, n, n, 3), z), "tip": np.zeros((1, 3, 2, 3))}, [dict(strict=False)]
                )

    def test_only_the_two_step_links_can_change(self):
        original = LiveCloth(1, n=5)
        modified = LiveCloth(1, n=5)
        relief.bending(modified, 0.02)
        for i in (0, 1):
            self.assertTrue(torch.equal(original.links[i], modified.links[i]))
        a, b = original.links[2], modified.links[2]
        self.assertTrue(torch.equal(a[:, :8], b[:, :8]))
        self.assertTrue(torch.equal(a[:, 8:] / 4, b[:, 8:]))
        with self.assertRaises(ValueError):
            relief.bending(modified, -1.0)

    def test_control_requires_exact_mesh_and_finer_replay_requires_same_setup(self):
        def sample(n):
            return dict(
                mesh=np.zeros((1, 3, n, n, 3), np.float32),
                held=np.zeros((1, 3, 2), bool),
                suppressed=np.ones((1, 2), bool),
                friction=np.ones(1, np.float32),
            )

        truth, trial = sample(13), sample(13)
        relief.check_replay(truth, trial, True)
        trial["mesh"][0, 1, 4, 4, 0] = 1e-7
        with self.assertRaises(ValueError):
            relief.check_replay(truth, trial, True)
        trial = sample(19)
        relief.check_replay(truth, trial, False)
        for name in ("mesh", "suppressed", "friction"):
            with self.subTest(name=name):
                altered = sample(19)
                altered[name].flat[0] = 0 if name != "mesh" else 0.01
                with self.assertRaises(ValueError):
                    relief.check_replay(truth, altered, False)

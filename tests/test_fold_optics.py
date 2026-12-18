"""A camera modification may use current poses but has no contact input."""

import unittest
import torch
from pi1.fold_optics import expose


class Appearance(unittest.TestCase):
    def setUp(self):
        self.frame = torch.full((2, 2, 240, 320, 3), 200, dtype=torch.uint8)
        self.tip = torch.zeros((2, 2, 3))
        self.gap = torch.full((2, 2), 0.025)

    def test_unchanged_baseline_current_geometry_and_hand_independence(self):
        rgb = self.frame
        self.assertTrue(torch.equal(expose(rgb, self.tip, self.gap, "base"), rgb))
        self.gap[1, 0] = 0.06
        current = expose(rgb, self.tip, self.gap, "fingers")
        self.assertTrue(torch.equal(current[0, 1], current[1, 1]))
        self.assertEqual(current.dtype, torch.uint8)
        self.assertTrue((self.frame == 200).all())
        dark = current[:, 0, 125, :, 0] < 60
        self.assertGreater(int(dark[0].sum()), 21)
        self.assertLess(int(dark[0].sum()), 40)
        self.assertGreater(
            (dark[1].nonzero() - 160).abs().float().mean(), (dark[0].nonzero() - 160).abs().float().mean()
        )
        self.assertTrue((current[:, :, 15, 15] == 200).all())

    def test_shadow_decays_continuously_with_height_without_changing_opposite_arm(self):
        self.tip[1, 0, 2] = 0.15
        t = expose(self.frame, self.tip, self.gap, "shade")
        self.assertGreater(int(t[1, 0, 125, 160, 0]), int(t[0, 0, 125, 160, 0]) + 35)
        self.assertTrue(torch.equal(t[1, 1], t[0, 1]))
        self.assertTrue((t[:, :, 15, 15] == 200).all())
        both = expose(self.frame, self.tip, self.gap, "both")
        self.assertTrue((both != t).any())
        self.assertLess(int(both[0, 0, 125, 160, 0]), 180)
        self.assertTrue((self.frame == 200).all())

    def test_rejects_unmatched_pose_nan_extra_view_and_unknown_sensors(self):
        bad = self.tip.clone()
        bad[0, 0, 2] = float("nan")
        for im, tip, gap, mode in [
            (self.frame, bad, self.gap, "both"),
            (self.frame, self.tip[:1], self.gap, "shade"),
            (self.frame, self.tip, self.gap - 0.1, "base"),
            (self.frame[:, :1], self.tip, self.gap, "fingers"),
            (self.frame.float(), self.tip, self.gap, "shade"),
            (self.frame, self.tip, self.gap, "mask"),
        ]:
            with self.assertRaises(ValueError):
                expose(im, tip, gap, mode)


class IndependentReplay(unittest.TestCase):
    def test_only_runtime_statistics_are_allowed_to_change(self):
        from evidence.fold_optics import compare_trace
        import numpy as np

        first = dict(
            sample=np.ones((3, 2, 4), np.float32),
            ms=np.ones((3, 2)),
            peak_bytes=np.ones((3, 2)),
            state=np.ones((3, 2, 4)),
            provided=np.full((3, 2), b"abc"),
        )
        next_run = dict(first, ms=first["ms"] * 3, peak_bytes=first["peak_bytes"] * 2)
        compare_trace(first, next_run)
        for key in ("sample", "state", "provided"):
            trial = {**next_run, key: next_run[key].copy()}
            trial[key][1, 1] = 0
            with self.assertRaises(ValueError):
                compare_trace(first, trial)
        with self.assertRaises(ValueError):
            compare_trace(first, {**next_run, "sample": next_run["sample"].astype("d")})

    def test_dark_row_is_fixed_and_colour_uses_all_three_channels(self):
        from evidence.fold_optics import features

        img = torch.full((3, 240, 320, 3), 160, dtype=torch.uint8)
        img[0, 125, 116:150, :] = 15
        img[0, 125, 128, 2] = 70
        img[1, 124, 130:140, :] = 0
        img[1, 100:120, 155:157] = torch.tensor([190, 220, 40])
        out = features(img, img.clone())
        self.assertEqual(out["dark_line"], [33, 0, 0])
        self.assertEqual(out["yellow"], [0, 40, 0])
        self.assertEqual(out["centre_mae"], [0.0, 0.0, 0.0])

"""A bad camera cannot be taken as positive evidence of an empty jaw."""

import unittest
import torch


class ViewTests(unittest.TestCase):
    def test_same_image_twice_or_swapped_views_are_not_two_independent_checks(self):
        from pi1.fold_guard import authorize

        old, new = frames()
        usable = torch.ones((2, 2), dtype=torch.bool)
        new[0, 0] = new[0, 1].clone()
        new[1] = new[1].flip(0)
        ans = authorize(old, new, usable, usable)
        self.assertTrue(ans["pause"].all())
        self.assertFalse(ans["retry"].any())
        self.assertTrue(ans["duplicate"][0])
        self.assertTrue(ans["crossed"][1])

    def test_plain_grey_spoofs_frozen_gate_and_the_check_must_withhold_both_hands(self):
        from pi1.fold_probe import evidence, decisions

        q = torch.zeros(2, 16)
        corners = torch.tensor([[[[-0.18, -0.24], [0.18, -0.24]], [[-0.18, 0.24], [0.18, 0.24]]]]).expand(
            2, -1, -1, -1
        )
        grey = torch.full((2, 2, 240, 320, 3), 128, dtype=torch.uint8)
        count, valid = evidence(q, grey, corners)
        self.assertTrue(valid.all() and decisions(count, valid, valid[:, 0], "select").all())
        from pi1.fold_guard import authorize

        before, now = frames()
        now[0, 0] = grey[0, 0]
        result = authorize(before, now, torch.ones((2, 2), dtype=torch.bool), valid)
        self.assertEqual(result["pause"].tolist(), [True, False])
        self.assertEqual(result["retry"].tolist(), [[False, False], [True, True]])

    def test_detects_stuck_previous_image_with_tiny_noise_during_active_motion(self):
        from pi1.fold_guard import authorize

        before, now = frames()
        ok = torch.ones((2, 2), dtype=torch.bool)
        now[0, 0] = before[0, 0] + 1
        now[1, 1] = before[1, 1]
        result = authorize(before, now, ok, ok)
        self.assertTrue(result["pause"].all())
        self.assertFalse(result["retry"].any())
        with self.assertRaises(ValueError):
            authorize(before, now.float(), ok, ok)
        with self.assertRaises(ValueError):
            authorize(before, now, ok[:1], ok)
        with self.assertRaises(ValueError):
            authorize(before[:1], now, ok, ok)

    def test_if_one_camera_loses_colour_the_other_must_not_be_opened(self):
        from pi1.fold_guard import authorize

        before, now = frames()
        valid = torch.ones((2, 2), dtype=torch.bool)
        original = torch.tensor([[True, False], [False, True]])
        result = authorize(before, now, original, valid)
        torch.testing.assert_close(result["retry"], original)
        now[1, 0] = now[1, 0, :, :, :1].clone()
        valid[0, 1] = False
        out = authorize(before, now, original, valid)
        self.assertTrue(out["pause"].all())
        self.assertFalse(out["retry"].any())


def frames():
    rgb = torch.full((2, 2, 240, 320, 3), 145, dtype=torch.uint8)
    rgb[:, :, 85:125, 120:160] = torch.tensor([215, 241, 20], dtype=torch.uint8)
    rgb[:, 1] = torch.roll(rgb[:, 1], 31, dims=2)
    return rgb, torch.roll(rgb, 4, dims=3)

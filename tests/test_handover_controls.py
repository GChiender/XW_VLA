import unittest
import torch


class MatchedControlsTests(unittest.TestCase):
    def test_motion_is_causal_does_not_use_last_demo_and_shares_the_control_pool(self):
        from evidence.handover_controls import motion_pairs, select

        states = torch.arange(0, 180).float()[:, None].repeat(1, 16)
        rows = [(k, k * 60 + t, t) for k in range(3) for t in (0, 30)]
        pos, delta, valid = motion_pairs(states, rows)
        self.assertEqual(valid.tolist(), [False, True] * 3)
        self.assertTrue((delta[1::2] == 15).all())
        self.assertFalse(delta[::2].any())
        keys = torch.randn(6, 3, 10, generator=torch.Generator().manual_seed(42))
        matches = select(pos, delta, valid, keys, 4)
        self.assertTrue(all((v < 4).all() and len(v) == 2 for v in matches.values()))
        for controlled, baseline in (("state_motion", "state"), ("state_images_motion", "state_images")):
            self.assertEqual(matches[controlled][0], matches[baseline][0])
            self.assertIn(matches[controlled][1].item(), (1, 3))
            self.assertIn(matches[controlled + "_pool"][1].item(), (1, 3))
        states[151:] += 99
        states[119] += 99
        again = motion_pairs(states, rows)
        for old, new in zip((pos, delta, valid), again, strict=True):
            self.assertTrue(torch.equal(old, new))

    def test_two_opposite_motion_directions_have_distinct_neighbors(self):
        from evidence.handover_controls import select

        x = torch.tensor([0, 0.01, 1, 0]).float()[:, None].repeat(1, 16)
        v = torch.tensor([-1, 1, 1, 1]).float()[:, None].repeat(1, 16)
        valid = torch.ones(4, dtype=torch.bool)
        features = torch.zeros(4, 3, 12)
        selected = select(x, v, valid, features, 3)
        self.assertEqual(selected["state_motion_pool"].item(), 0)
        self.assertEqual(selected["state_motion"].item(), 1)
        with self.assertRaises(ValueError):
            select(x, v, valid, features[:3], 3)
        with self.assertRaises(ValueError):
            select(x, v, valid, features, 4)

    def test_scoring_flags_both_grippers_and_mid_window_reversal(self):
        from evidence.handover_controls import switch_labels

        a = torch.zeros(64, 16)
        a[2, -2:] = torch.tensor([-2.0, 4.0])
        a[35, -2] = -1.1  # Same start/end, two changes inside the window
        a[49:56, -1] = 2.5
        a[63, -1] = 400  # Must not enter reference thresholds
        labels = switch_labels(a[:32], a, [32, 48])
        self.assertEqual(labels, [[True, False], [False, True]])
        a[48:64, 5] = 300
        self.assertEqual(labels, switch_labels(a[:32], a, [32, 48]))
        with self.assertRaises(ValueError):
            switch_labels(a[:32], a, [49])
        with self.assertRaises(ValueError):
            switch_labels(a[:1], a, [32])

    def test_alignment_keeps_only_same_episode_pixels_and_excludes_bars(self):
        from evidence.handover_controls import alignment

        a = torch.zeros(12, 3, 3, 16, 16, dtype=torch.uint8)
        for i in range(12):
            a[i, :, :, 2:-2] = torch.tensor([i, i + 20, i + 40])[:, None, None, None]
        b = a.clone()
        b[:, :, :, :2] = 199
        episodes = [{"dataset_from_index": i, "dataset_to_index": i + 6} for i in (0, 6)]
        result = alignment(a, b, episodes)
        self.assertEqual(result["rows"], 4)
        self.assertEqual(result["mae_by_lag"]["0"], [0] * 3)
        self.assertEqual(result["mae_by_lag"]["-1"], [1] * 3)
        self.assertEqual(result["cross_camera_mae"][0][1], 20)
        self.assertEqual(alignment(a, b.flip(1), episodes)["cross_camera_mae"][0][0], 40)

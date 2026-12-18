"""Counterfactual input ordering, time alignment and prefix-only decisions."""

import unittest

import torch
from evidence.fold_wrists import windows, pairs, measure


class WristInterventions(unittest.TestCase):
    def sequence(self):
        q = torch.zeros(140, 16)
        q[:, [7, 15]] = 0.032
        q[95:, 7] = 0.007
        q[53:77, 15] = 0.001
        q[120:, 15] = 0
        return q

    def test_first_edge_inputs_and_target_have_distinct_frame_indices(self):
        self.assertEqual(windows(self.sequence()), [(0, 82, 13), (0, 63, 32), (1, 40, 13), (1, 21, 32)])
        for key, val in [
            ((slice(0, 25), 15), 0),
            ((slice(None), 7), 0.028),
            ((21, 7), 0),
            ((1, 2), float("nan")),
        ]:
            q = self.sequence()
            q[key] = val
            with self.assertRaises(ValueError):
                windows(q)
        with self.assertRaises(ValueError):
            windows(self.sequence()[:102])

    def test_starting_closed_is_not_an_attempt_before_the_hand_reopens(self):
        q = self.sequence()
        q[:15, [7, 15]] = 0
        try:
            got = windows(q)
        except ValueError:
            got = []
        self.assertEqual(got, windows(self.sequence()))

    def test_pairing_only_replaces_named_side_and_never_mutates_input(self):
        a = torch.tensor([2, 3], dtype=torch.uint8)[:, None, None, None].expand(2, 8, 8, 3)
        b = a + 10
        result = pairs(a, b)
        self.assertEqual(result.shape, (4, 2, 8, 8, 3))
        self.assertEqual(result[:, :, 2, 3, 0].tolist(), [[2, 3], [12, 3], [2, 13], [12, 13]])
        result.zero_()
        self.assertEqual(a[:, 0, 0, 0].tolist(), [2, 3])
        with self.assertRaises(ValueError):
            pairs(a, b.float())
        with self.assertRaises(ValueError):
            pairs(a, b[0:1])

    def test_missing_late_and_early_closures_keep_the_full_denominator(self):
        q = self.sequence()
        target = q[83:108]
        pred = q[83:133].repeat(5, 1, 1)
        pred[:, :, 7] = 0.030
        for j, i in enumerate([12, 7, 18, 25]):
            pred[j, i:, 7] = 0.007
        pred[:, :, 15] = 0
        score = measure(pred, target, 0, 13)
        self.assertEqual(score["first"], [13, 8, 19, None, None])
        self.assertEqual(score["offset"], [0, -5, 6, None, None])
        self.assertEqual(score["within"], [True, True, False, False, False])
        self.assertAlmostEqual(score["gap_mm"][2], 23.0, 4)
        self.assertAlmostEqual(score["tip_mm"][0], 0, 4)
        pred[0, 12, 1] = 0.3
        with_move = measure(pred, target, 0, 13)
        self.assertGreater(with_move["tip_mm"][0], 1)
        self.assertEqual(with_move["tip_mm"][1], 0)
        early = measure(pred, q[64:89], 0, 32)
        self.assertEqual(early["first"], [13, 8, 19, None, None])
        self.assertIsNone(early["within"])
        self.assertIsNone(early["tip_mm"])
        with self.assertRaises(ValueError):
            measure(pred, q[82:107], 0, 13)
        with self.assertRaises(ValueError):
            measure(pred[:, :-1], target, 0, 13)
        pred[1, 49, 13] = float("nan")
        with self.assertRaises(ValueError):
            measure(pred, target, 0, 13)

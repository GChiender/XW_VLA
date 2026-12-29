"""The handoff experiment crosses two sources at the first submitted chunk only."""

import unittest

import numpy as np

from evidence.appearance_block import block


class FirstBlockTest(unittest.TestCase):
    def test_arm_and_opening_sources_are_independent_at_both_ends(self):
        left = np.tile(np.arange(16, dtype=np.float32), (1, 29, 1))
        right = left.copy()
        right[:, 3:, 7] = 70
        right[:, 3:, 15] = 150
        right[:, 3:, 8] = 80
        right[:, 27, 7] = 73
        right[:, 28] = 999
        x = block(left, right, at=2)
        self.assertEqual(x.shape, (1, 25, 16))
        self.assertEqual(x[0, 0].tolist(), [0, 1, 2, 3, 4, 5, 6, 70, 8, 9, 10, 11, 12, 13, 14, 150])
        self.assertEqual(x[0, 24, 7], 73)
        y = block(right, left, at=2)
        self.assertEqual(y[0, 24].tolist(), [0, 1, 2, 3, 4, 5, 6, 7, 80, 9, 10, 11, 12, 13, 14, 15])
        self.assertEqual(left[0, 3, 7], 7)
        self.assertEqual(right[0, 27, 7], 73)

    def test_rejects_unpaired_or_incomplete_prefix_and_truncated_first_chunk(self):
        a = np.zeros((2, 30, 16), np.float32)
        b = a.copy()
        b[1, 4, 9] = 0.125
        mismatch = a.copy()
        mismatch[0, 2, 15] = 0.012
        self.assertEqual(block(a, a, 4).shape, (2, 25, 16))
        for kind, x, y in (
            ("cut", a, b),
            ("history", a, mismatch),
            ("truncated", a[:, :-1], a[:, :-1]),
            ("broadcast", a, a[:1]),
        ):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                block(x, y, 4)

    def test_hold_cannot_create_a_new_pair_or_credit_a_prior_release(self):
        from evidence.appearance_block import submitted_events

        x = np.zeros((56, 2), bool)
        x[0, :] = True
        x[1:26, 1] = True
        x[4:26, 0] = True
        y = submitted_events(x, x, 0)
        self.assertIsNone(y["first_new_pair"])
        self.assertIsNone(y["first_free"])
        self.assertEqual(y["new_pins"], [4, None])
        self.assertEqual(y["first_loss"], [1, None])
        self.assertEqual(y["end_held"], [True, True])
        x[:26] = False
        x[26] = True
        self.assertIsNone(submitted_events(x, x, 0)["first_new_pair"])

    def test_four_way_contrast_keeps_the_same_row_and_source_order(self):
        from evidence.appearance_block import contrast

        def sample(i, value):
            return dict(
                group="O",
                index=i,
                at=275,
                end_both=False,
                end_open=True,
                strict=False,
                first_step_stretch=0,
                block_stretch=0,
                at_end_mm=value,
                pair_mm=value,
            )

        groups = [[sample(0, x), sample(1, 0)] for x in (1, 5, 2, 11)]
        stats = contrast(groups)["pair_mm"]
        self.assertEqual(stats["grip_given_G"], 2)
        self.assertEqual(stats["arm_given_G"], 0.5)
        self.assertEqual(stats["grip_given_P"], 4.5)
        self.assertEqual(stats["arm_given_P"], 3)
        self.assertEqual(stats["interaction"], 2.5)
        groups[3].reverse()
        with self.assertRaises(ValueError):
            contrast(groups)
        with self.assertRaises(ValueError):
            contrast([[], [], [], []])

    def test_only_release_can_report_a_terminal_fold_result(self):
        from evidence.appearance_block import describe, contrast

        row = dict(
            group="O",
            index=0,
            gained_pair=False,
            retained=False,
            end_both=False,
            end_free=True,
            end_open=True,
            free_by_two=True,
            screen=True,
            strict=False,
            first_step_stretch=0,
            block_stretch=0,
            held_stretch=None,
            below_mm=0,
            at_end_mm=5,
            pair_mm=5,
            both_steps=1,
        )
        for at in (100, 150, 275):
            with self.subTest(at=at):
                samples = [dict(row, at=at)]
                summary = describe(samples)
                delta = contrast([samples] * 4)
                self.assertEqual(summary["end_free"], 1)
                if at == 275:
                    self.assertEqual((summary["screen"], summary["strict"]), (1, 0))
                    self.assertEqual(delta["strict"]["interaction"], 0)
                else:
                    self.assertNotIn("screen", summary)
                    self.assertNotIn("strict", summary)
                    self.assertNotIn("strict", delta)

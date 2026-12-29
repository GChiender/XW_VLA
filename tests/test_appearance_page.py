import unittest
import numpy as np
from evidence.appearance_page import frames


class FrameSamples(unittest.TestCase):
    def test_preserve_short_touch_and_last_frame(self):
        closed = np.zeros((17, 2), bool)
        held = closed.copy()
        closed[2:7, 0] = True
        held[2:7, 0] = True
        closed[3:4, 1] = True
        closed[14:, 0] = True
        self.assertEqual(frames(closed, held).tolist(), [0, 2, 3, 4, 5, 7, 10, 14, 15, 16])

    def test_honest_pairs_and_scales(self):
        from evidence.appearance_page import paired_time, trace

        a = dict(
            closed=np.zeros((1, 8, 2), bool),
            held=np.zeros((1, 8, 2), bool),
            mesh=np.zeros((1, 8, 13, 13, 3)),
            tip=np.zeros((1, 8, 2, 3)),
            state=np.zeros((1, 8, 16)),
        )
        b = {k: v.copy() for k, v in a.items()}
        a["closed"][0, 2:, 0] = True
        b["closed"][0, 3:, 1] = True
        b["held"][0, 3:6, 1] = True
        b["state"][0, 3, [7, 15]] = [0.0132, 0.0051]
        b["tip"][0, 3, 0] = [-0.345, 0.061, 0.123]
        b["mesh"][0, 3, -1, -1] = [0.168, 0.048, 0.0001]
        row = dict(group="M", index=0)
        steps = paired_time([(a, row), (b, row)])
        self.assertEqual(steps.tolist(), [0, 2, 3, 5, 6, 7])
        x = trace(b, 0, steps)
        self.assertEqual(x[2][:10], [2, 2, 132, 51, -3450, 610, 1230, 0, 0, 0])
        self.assertEqual(x[2][-3:], [1680, 480, 1])
        self.assertEqual(x[4][1], 0)
        with self.assertRaisesRegex(ValueError, "unpaired"):
            paired_time([(a, row), (b, dict(group="N", index=0))])

    def test_markers_use_full_precision_before_formatting(self):
        from evidence.appearance_page import curve

        width = np.full(50, 0.011999, np.float32)
        width[25] = 0.012
        a = curve(width, True)
        self.assertEqual(a[:3], [26, 120, 120])
        self.assertEqual(curve(width, False)[0], 0)
        width[4] = 0.007001
        width[7] = 0.007
        self.assertEqual(curve(width, False)[0], 8)

    def test_no_credit_for_opening_or_grasp_in_supplied_prefix(self):
        from evidence.appearance_page import assisted

        first = dict(
            at=150,
            both_at=123,
            left_open=1,
            right_close=123,
            screen=True,
            strict=False,
            released=True,
            delta=dict(carried=[True, True], opened=[277, 277], closed=[None, None], first_new_pair=None),
        )
        other = dict(
            first,
            both_at=201,
            screen=False,
            released=False,
            delta=dict(carried=[False, True], opened=[190, None], closed=[201, None], first_new_pair=201),
        )
        shown, counts = assisted([first, other])
        self.assertEqual(counts, [1, 1, 1, 1, 1, 0])
        self.assertEqual(shown[0]["left_open"], 277)
        self.assertIsNone(shown[0]["right_close"])
        self.assertEqual(shown[0]["at"], 150)
        self.assertEqual(shown[1]["left_open"], 190)
        self.assertEqual(first["left_open"], 1)

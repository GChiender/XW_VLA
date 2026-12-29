import unittest

import numpy as np
from evidence.appearance_reach import opportunity


class ReachTest(unittest.TestCase):
    def test_stop_at_first_pin_and_use_preceding_mesh(self):
        y, x = np.mgrid[0:3, 0:3] * 0.1
        mesh = np.tile(np.stack([x, y, 0 * x], -1), (1, 6, 1, 1, 1))
        mesh[0, 3:, 0, 0, 2] = 0.1
        tip = np.full((1, 6, 2, 3), 0.7)
        tip[0, 1, 1] = [0.1, 0.1, 0.002]
        tip[0, 3, 0] = [0, 0, 0.004]
        tip[0, 4, 1] = [0.2, 0, 0.002]
        held = np.zeros((1, 6, 2), bool)
        held[0, 3:, 0] = True
        closed = held.copy()
        closed[0, 0] = True
        closed[0, 4:, 1] = True
        state = np.zeros((1, 6, 16))
        state[0, :, [7, 15]] = (~closed[0]).T * 0.02
        r = opportunity(dict(state=state, mesh=mesh, tip=tip, jaw=tip, held=held, closed=closed), 0)
        self.assertEqual(r.get("end"), 3)
        self.assertEqual(r["ever_sheet"], [True, True])
        self.assertEqual(r["closing_sheet"], [True, False])
        self.assertEqual(r["closing_corner"], [True, False])
        self.assertEqual(r["ever_corner"], [True, False])
        self.assertEqual(r["closing_at"], [[3], []])
        self.assertEqual(r["best_corner_mm"][0], 4.0)
        self.assertEqual(r["best_sheet_at"], [3, 1])

    def test_closed_pass_is_not_an_open_or_closing_opportunity(self):
        y, x = np.mgrid[0:3, 0:3] * 0.1
        mesh = np.tile(np.stack([x, y, 0 * x], -1), (1, 3, 1, 1, 1))
        tip = np.ones((1, 3, 2, 3))
        tip[0, 2] = [[0, 0, 0.002], [0.2, 0, 0.002]]
        state = np.zeros((1, 3, 16))
        state[0, :, 15] = [0.02, 0.017, 0.009]
        closed = np.zeros((1, 3, 2), bool)
        closed[:, :, 0] = True
        r = opportunity(
            dict(state=state, mesh=mesh, tip=tip, jaw=tip, held=np.zeros_like(closed), closed=closed), 0
        )
        self.assertEqual(r["ever_corner"], [True, True])
        self.assertEqual(r.get("open_corner"), [False, True])
        self.assertEqual(r["wide_corner"], [False, False])
        self.assertEqual(r["closed_corner"], [True, False])
        self.assertEqual(r["closing_corner"], [False, False])

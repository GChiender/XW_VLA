import unittest
import numpy as np
from evidence.appearance_witness import contact


class WitnessTest(unittest.TestCase):
    def test_contact_requires_transition_and_clear_corner(self):
        # Both edges at x=0, 40 mm. Right corner is obstructed only on the first attempt.
        y, x = np.mgrid[:3, :3] * 0.020
        cloth = np.stack((x, y, np.zeros_like(y)), -1)
        mesh = np.tile(cloth, (1, 7, 1, 1, 1))
        mesh[0, 0, 2, 2] = [0.04, 0, 0.002]
        state = np.zeros((1, 7, 16))
        state[0, [0, 3, 6], 7] = 0.014
        state[0, [0, 3, 6], 15] = 0.014
        tip = np.zeros((1, 7, 2, 3))
        tip[0, :, 1, 0] = 0.040
        tip[0, 1, 0, 0] = 0.0091
        tip[0, 4, 0] = [0.0089, 0, -0.004]
        tip[0, 5, 0, 0] = 0.03
        self.assertEqual(
            contact(state, tip, mesh)[0].astype(int).tolist(),
            [[0, 0], [0, 0], [0, 0], [0, 0], [1, 1], [1, 1], [0, 0]],
        )

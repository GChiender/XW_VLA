"""Geometry oracle for a looser, planar first contact eligibility test."""

import unittest
import numpy as np


def square():
    x, y = np.meshgrid(np.linspace(-0.2, 0.2, 5), np.linspace(0.0, 0.3, 5))
    return np.stack([x, y, x * 0], -1)


class ContactTests(unittest.TestCase):
    def test_distances_to_interior_edge_and_designated_corner_under_rigid_motion(self):
        from evidence.fold_contact import distances

        m = square()
        p = np.array([[0.02, 0.15, 0.004], [0.203, -0.004, 0.0]])
        d = distances(p, m)
        np.testing.assert_allclose(d["sheet"], [0.004, 0.005])
        np.testing.assert_allclose(d["near"], [np.hypot(0.15, 0.004), 0.005])
        self.assertGreater(d["assigned"][0], 0.24)
        self.assertAlmostEqual(d["assigned"][1], 0.005)
        rot = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        off = np.array([0.1, -0.02, 0])
        other = distances(p @ rot + off, m @ rot + off)
        for k in d:
            np.testing.assert_allclose(d[k], other[k], atol=1e-10)

    def test_initial_closure_and_later_true_edges_count_not_closed_dwell(self):
        from evidence.fold_contact import inspect

        geom = np.tile(square(), (1, 4, 1, 1, 1))
        jaw = np.zeros((1, 4, 2, 3))
        jaw[:, :, :, 2] = 0.025
        jaw[0, 0, 0, 2] = 0.008
        jaw[0, 1, 1, 2] = 0.002
        t = dict(
            mesh=geom,
            held=np.zeros((1, 4, 2), bool),
            jaw=jaw,
            tip=jaw.copy(),
            closed=np.array([[[1, 1], [1, 1], [1, 0], [1, 1]]], bool),
        )
        row = inspect(t)[0]
        self.assertEqual(row["edges"], [[], [3]])
        self.assertEqual(row["ever_9mm"], [True, True])
        self.assertEqual(row["eligible_9mm"], [True, False])
        self.assertEqual(row["closing_9mm"], [False, False])
        t["held"][0, 1, 0] = True
        with self.assertRaises(ValueError):
            inspect(t)
        t["held"][:] = False
        geom[0, 2, 2, 3, 2] = 0.001
        with self.assertRaises(ValueError):
            inspect(t)

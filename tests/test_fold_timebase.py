import unittest
from unittest.mock import patch

import torch
from pi1.fold_arm import FoldArm
from evidence.fold_timebase import UniformArm


class GeometryBatch(unittest.TestCase):
    def test_shorter_prefix_has_identical_geometry_shape_without_extra_actions(self):
        q = torch.arange(2 * 25 * 16).reshape(2, 25, 16).float() / 1000
        forward = FoldArm.forward
        calls = []

        def capture(arm, state):
            calls.append(state.clone())
            return forward(arm, state)

        model = UniformArm()
        with patch.object(FoldArm, "forward", capture):
            short = model.forward(q[:, :10])
            long = model.forward(q)
        self.assertEqual([tuple(v.shape) for v in calls], [(2, 25, 16), (2, 25, 16)])
        self.assertTrue(torch.equal(calls[0][:, 10:], q[:, 9:10].expand(-1, 15, -1)))
        for a, b in zip(short, long, strict=True):
            self.assertEqual(a.shape[1], 10)
            self.assertTrue(torch.equal(a, b[:, :10]))

    def test_never_changes_single_observations_or_the_final_hold(self):
        for q in (torch.arange(32).reshape(2, 16).float() / 1000, torch.zeros(2, 30, 16)):
            for a, b in zip(UniformArm().forward(q), FoldArm().forward(q), strict=True):
                self.assertTrue(torch.equal(a, b))

"""Kinematics checks do not require a GPU, the dataset or attached hardware."""

import unittest
import math

import torch

from pi1 import openarm


class KinematicsTests(unittest.TestCase):
    def test_elbows_forward_in_the_published_table_frame(self):
        # At q4=pi/2 the elbow is 220 mm below the shoulder. Forearm + TCP are
        # 402 mm forward. 153.5 mm from centre column per side. World to table
        # maps (x,y,z) to (-y,x-.306,z-.400).
        self.assertTrue(hasattr(openarm, "FoldArm"), "no table-frame FK for 16-channel OpenArm states")
        arm = openarm.FoldArm()
        q = torch.zeros(1, 16, dtype=torch.float64)
        q[:, [3, 11]] = math.pi / 2
        q[:, 7] = 0.044
        tcp, rot = arm.forward(q)
        expected = q.new_tensor([[[-0.1535, 0.096, 0.078], [0.1535, 0.096, 0.078]]])
        torch.testing.assert_close(tcp, expected, atol=2e-6, rtol=0)
        torch.testing.assert_close(rot[..., 2], q.new_tensor([[[0, 1, 0], [0, 1, 0]]]), atol=1e-5, rtol=0)
        q[:, 3] = 0
        changed, _ = arm.forward(q)
        torch.testing.assert_close(changed[:, 1], tcp[:, 1])
        self.assertLess(changed[0, 0, 2], -0.32)

    def test_execution_clamps_speed_range_and_rejects_bad_rows(self):
        arm = openarm.FoldArm()
        q = torch.zeros(2, 16)
        q[:, [3, 11]] = math.pi / 2
        command = q.clone()
        command[0, [0, 7, 15]] = torch.tensor([8.0, 0.09, -0.02])
        command[1, 7] = float("nan")
        self.assertTrue(hasattr(arm, "execute"), "missing per-scene limits and hold on invalid")
        out, flags = arm.execute(q, command)
        self.assertEqual(flags["invalid"].tolist(), [False, True])
        self.assertTrue(flags["range"][0] and flags["slew"][0])
        torch.testing.assert_close(out[1], q[1])
        self.assertEqual(float(out[0, 15]), 0)
        self.assertGreater(float(out[0, 0]), 0)
        self.assertLessEqual(float(out[0, 0]), 0.35001)

    def test_next_state_target_is_checked(self):
        from importlib.util import find_spec

        self.assertIsNotNone(find_spec("evidence.fold_data"), "source clock check missing")
        from evidence.fold_data import validate

        s = torch.arange(4 * 16).float().reshape(4, 16) / 100
        a = s.roll(-1, 0)
        validate(s, a, torch.arange(4), torch.arange(4) / 30)
        with self.assertRaises(ValueError):
            validate(s, a.roll(1, 0), torch.arange(4), torch.arange(4) / 30)
        with self.assertRaises(ValueError):
            validate(s, a, torch.arange(4), torch.tensor([0.0, 0.036, 0.070, 0.1]))

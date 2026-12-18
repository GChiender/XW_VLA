"""The numeric fixture is from the first frozen transfer test, group A/0."""

from importlib.util import find_spec
import unittest

import torch
from pi1.fold_arm import FoldArm


class JointLimitTests(unittest.TestCase):
    def test_active_limit_at_first_lift_has_submillimetre_solution(self):
        q = torch.tensor(
            [
                [
                    1.049686,
                    -0.301946,
                    -0.662171,
                    2.057694,
                    -0.896626,
                    -0.776649,
                    0.671468,
                    0.0,
                    -1.247973,
                    0.265374,
                    0.431322,
                    2.232627,
                    0.685515,
                    0.779166,
                    -0.574405,
                    0.0,
                ]
            ]
        )
        p = torch.tensor([[[-0.215710, -0.157219, 0.088593], [0.140601, -0.208458, 0.088593]]])
        arm = FoldArm()
        old = arm.inverse(q, p, iterations=10, damping=0.036)
        self.assertGreater((arm.forward(old)[0] - p).norm(dim=-1)[0, 1], 0.009)
        self.assertIsNotNone(find_spec("pi1.fold_reach"), "cannot use other joints when a wrist saturates")
        from pi1.fold_reach import ProjectedArm

        fixed = ProjectedArm().inverse(q, p, iterations=10, damping=0.036)
        self.assertLess((arm.forward(fixed)[0] - p).norm(dim=-1).max(), 0.001)
        lo, hi = arm.bounds(fixed)
        self.assertTrue(((fixed >= lo) & (fixed <= hi)).all())
        torch.testing.assert_close(q[:, [7, 15]], fixed[:, [7, 15]])

    def test_moving_the_goal_close_to_the_elbow_does_not_force_divergence(self):
        from pi1.fold_reach import ProjectedArm

        arm = ProjectedArm()
        q = torch.zeros(2, 16)
        q[:, [3, 11]] = 1.6
        q[:, [7, 15]] = 0.03
        start = arm.forward(q)[0]
        goal = start.clone()
        goal[0, 1, 1] = 3.0
        goal[1, 0, 1] = -0.273
        out = arm.inverse(q, goal)
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(
            ((arm.forward(out)[0] - goal).norm(dim=-1) <= (start - goal).norm(dim=-1) + 0.00001).all()
        )
        torch.testing.assert_close(out[0, :8], q[0, :8])
        goal[1, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            arm.inverse(q, goal)


class TimingTests(unittest.TestCase):
    def test_same_shoulder_branch_keeps_real_actuator_and_proposal_bounds(self):
        from evidence.fold_extension import controller

        # Keep the 2nd shoulder axis away from simultaneous 1st/3rd alignment
        # in the solve only, with equal margins on both arms.
        q = torch.zeros(1, 16)
        for kind in ("clock", "servo", "hold"):
            arm = controller(kind, "branch", "live").control.arm
            a, b = arm.solver_bounds(q)
            lo, hi = FoldArm().bounds(q)
            self.assertGreater(a[1], -1.56)
            self.assertAlmostEqual(a[1].item(), -b[9].item())
            self.assertTrue((a >= lo).all() and (b <= hi).all())
            torch.testing.assert_close(arm.bounds(q), (lo, hi))
            self.assertEqual((lo != a).sum(), 1)
            self.assertEqual((hi != b).sum(), 1)
        self.assertIsNone(controller("pi05", "base", "live"))

    def test_forecast_uses_only_the_same_model_call_and_preserves_motion(self):
        import pi1.fold_reach as module

        self.assertTrue(
            hasattr(module, "anticipate_close"), "a closing prediction in the second half is lost"
        )
        x = torch.full((3, 50, 16), 0.035)
        x[0, 34:44, 7] = 0.003
        x[1, 34:36, 15] = 0.001
        x[2, :, 15] = 0.001
        saved = x.clone()
        out, event = module.anticipate_close(x, 25)
        self.assertEqual(event.tolist(), [[True, False], [False, False], [False, False]])
        self.assertLess(out[0, 19:25, 7].mean(), 0.009)
        saved[0, 19:25, 7] = 0.003
        torch.testing.assert_close(out, saved)
        self.assertTrue((x[0, 19:25, 7] == 0.035).all())
        with self.assertRaises(ValueError):
            module.anticipate_close(x[:, :25], 25)

    def test_height_limit_only_affects_early_carry_and_keeps_targets_visible(self):
        import pi1.fold_reach as module

        self.assertTrue(hasattr(module, "lift_target"))
        raw = torch.tensor([[[[-0.154, -0.22, 0.122], [0.174, 0.13, 0.142]]]]).repeat(2, 1, 1, 1)
        adjusted = module.lift_target(raw, torch.tensor([True, False]))
        self.assertLess(adjusted[0, 0, 0, 2], 0.105)
        torch.testing.assert_close(adjusted[1], raw[1])
        torch.testing.assert_close(adjusted[..., :2], raw[..., :2])
        torch.testing.assert_close(adjusted[0, 0, 1], raw[0, 0, 1])
        self.assertAlmostEqual(float(raw[0, 0, 0, 2]), 0.122, places=6)
        self.assertEqual(adjusted.shape, raw.shape)

    def test_refined_controllers_reject_unknown_kind_or_forecasting_for_clock(self):
        from evidence.fold_extension import controller

        with self.assertRaises(ValueError):
            controller("clock", "forecast", "live")
        with self.assertRaises(ValueError):
            controller("future", "base", "live")
        with self.assertRaises(ValueError):
            controller("servo", "base", "not-a-mode")

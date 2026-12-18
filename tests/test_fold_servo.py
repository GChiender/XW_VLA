import math
from importlib.util import find_spec
import unittest

import torch
from pi1.fold_arm import FoldArm


def elbow(n=1):
    q = torch.zeros(n, 16)
    q[:, [3, 11]] = math.pi / 2
    return q


class InverseTests(unittest.TestCase):
    def test_ik_tracks_small_offsets_and_preserves_independent_widths(self):
        arm = FoldArm()
        self.assertTrue(hasattr(arm, "inverse"), "no Cartesian projection into original joint channels")
        q = elbow(3)
        q[:, [7, 15]] = torch.tensor([[0.004, 0.025]])
        p, _ = arm.forward(q)
        goal = p.clone()
        goal[:, 0] += torch.tensor([[0.051, 0.007, -0.056], [0.0, 0.0, 0.0], [-0.023, -0.02, 0.04]])
        result = arm.inverse(q, goal)
        torch.testing.assert_close(result[:, [7, 15]], q[:, [7, 15]])
        torch.testing.assert_close(result[:, 8:], q[:, 8:], atol=2.0e-6, rtol=0.0)
        torch.testing.assert_close(arm.forward(result)[0], goal, atol=0.0001, rtol=0.0)
        goal[:, 0, 2] = 20.0
        out = arm.inverse(q, goal)
        lo, hi = arm.bounds(q)
        self.assertTrue(((out >= lo) & (out <= hi)).all())
        goal[1, 1, 0] = float("inf")
        with self.assertRaises(ValueError):
            arm.inverse(q, goal)


class LocateTests(unittest.TestCase):
    def test_rgb_vertices_without_grid_or_pose_access(self):
        if not (find_spec("warp") and find_spec("cv2")):
            self.skipTest("optional vision")
        self.assertIsNotNone(find_spec("pi1.fold_servo"))
        from pi1.fold_servo import locate
        from pi1.cloth4090 import LiveCloth
        from pi1.fold_camera import overhead

        for width, length in [(0.34, 0.22), (0.36, 0.48)]:
            scene = LiveCloth(
                3, n=5, width=width, length=length, seed=220, center=(0.008, 0.072), angle=0.065
            )
            rgb = overhead(scene.mesh)
            rgb[2] = 0
            corners, ok = locate(rgb)
            self.assertEqual(ok.tolist(), [True, True, False])
            expected = scene.mesh[:2, [0, -1]][:, :, [0, -1], :2]
            torch.testing.assert_close(corners[:2], expected, atol=0.002, rtol=0.0)
            self.assertTrue(torch.isfinite(corners).all())


class ServoTests(unittest.TestCase):
    def test_hold_never_moves_black_does_not_fabricate_and_no_auto_advance(self):
        if not (find_spec("warp") and find_spec("cv2")):
            self.skipTest("optional vision")
        from pi1 import fold_servo

        self.assertTrue(hasattr(fold_servo, "Assist"))
        from pi1.fold_camera import overhead
        from pi1.cloth4090 import LiveCloth

        image = overhead(LiveCloth(2, n=5, width=0.34, length=0.22, center=(0, 0.11), spread=0.0).mesh)
        image[1] = 0
        q = elbow(2)
        hold = q[:, None].repeat(1, 50, 1)
        ctrl = fold_servo.Assist()
        a, aux = ctrl(q, image, hold, 25)
        self.assertTrue(torch.equal(a, hold[:, :25]))
        self.assertFalse(aux["seek"].any())
        right = hold.clone()
        right[:, :, 15] = 0.035
        b, aux = ctrl(q, image, right, 25)
        self.assertEqual(aux["seek"].tolist(), [[False, True], [False, False]])
        self.assertTrue(torch.equal(b[1], hold[1, :25]))
        self.assertTrue(torch.equal(b[0, :, :8], hold[0, :25, :8]))
        self.assertFalse(torch.equal(b, a))
        self.assertFalse(aux["grasp"].any())
        with self.assertRaises(ValueError):
            ctrl(q, image, right.fill_(float("nan")), 25)

    def test_after_release_never_recloses_on_opposite_edge(self):
        if not find_spec("cv2"):
            self.skipTest("optional vision")
        from pi1.fold_servo import Assist

        ctrl = Assist()
        q = elbow(1)
        q[:, [7, 15]] = 0.03
        image = torch.zeros(1, 100, 100, 3, dtype=torch.uint8)
        sample = q[:, None].repeat(1, 50, 1)
        ctrl(q, image, sample, 25)
        ctrl.grasp[:] = True
        ctrl.seek[:] = True
        ctrl.angle[:] = math.pi
        ctrl.placed[:] = True
        command, _ = ctrl(q, image, sample, 25)
        self.assertTrue(torch.equal(command, sample[:, :25]))


class ReachTests(unittest.TestCase):
    def test_unreachable_placement_is_bounded_continuously(self):
        from pi1 import fold_servo

        self.assertTrue(hasattr(fold_servo, "reachable"))
        # From the diagnostic failure at x=.120, y=.298 and low z.
        arc = torch.tensor(
            [
                [
                    [[-0.187, 0.205, 0.005], [0.120, 0.298, 0.005]],
                    [[-0.187, 0.205, 0.005], [0.120, 0.297, 0.005]],
                ]
            ]
        )
        safe = fold_servo.reachable(arc)
        shoulder = arc.new_tensor([[-0.1535, -0.306, 0.298], [0.1535, -0.306, 0.298]])
        self.assertLess((safe - shoulder).norm(dim=-1).max(), 0.62)
        self.assertLessEqual(float(safe[..., 2].max()), 0.04501)
        self.assertLess((safe[:, 1] - safe[:, 0]).norm(dim=-1).max(), 0.00101)
        self.assertTrue(torch.equal(arc[:, :, 0], safe[:, :, 0]))


class DiagnosticControls(unittest.TestCase):
    def test_predict_hold_and_clocked_plan_are_independent_of_model(self):
        if not find_spec("cv2"):
            self.skipTest("optional vision")
        from pi1 import fold_servo

        self.assertTrue(hasattr(fold_servo, "Clocked"))
        from evidence.fold_loop import Hold
        import numpy as np

        q = elbow()
        packet = Hold().predict(q.numpy(), None, None, None)
        np.testing.assert_array_equal(packet["actions"], q[:, None].repeat(1, 50, 1))
        self.assertEqual(packet["peak_bytes"], 0)
        rgb = torch.zeros(1, 128, 128, 3, dtype=torch.uint8)
        rgb[:, 35:61, 42:86, :2] = 250
        a, b = fold_servo.Clocked(), fold_servo.Clocked()
        first, _ = a(q, rgb, None, 25)
        second, _ = b(q, rgb, torch.randn(1, 50, 16), 25)
        self.assertTrue(torch.equal(first, second))
        self.assertFalse(torch.equal(first, q[:, None].expand_as(first)))
        parked, _ = fold_servo.Clocked()(q, torch.zeros_like(rgb), None, 25)
        self.assertTrue(torch.equal(parked, q[:, None].expand_as(parked)))


class WristRecovery(unittest.TestCase):
    def test_synthetic_wrist_pair_alone_recovers_both_near_and_far_corners(self):
        if not (find_spec("warp") and find_spec("cv2")):
            self.skipTest("optional vision")
        from pi1 import fold_servo

        self.assertTrue(hasattr(fold_servo, "locate_wrist"))
        from pi1.fold_camera import wrist
        from pi1.cloth4090 import LiveCloth

        q = torch.tensor(
            [
                [
                    0.264,
                    -0.865,
                    -0.862,
                    1.825,
                    -0.840,
                    -0.605,
                    0.450,
                    0.0,
                    -0.311,
                    0.725,
                    0.679,
                    1.982,
                    0.650,
                    0.452,
                    -0.353,
                    0.0,
                ]
            ]
        ).repeat(4, 1)
        p, r = FoldArm().forward(q)
        scene = LiveCloth(4, n=5, seed=77, width=0.34, length=0.22, center=(-0.006, 0.112), angle=0.066)
        rgb = wrist(scene.mesh, p, r, q[:, [7, 15]], side=240)
        rgb[3] = 0
        recovered, ok = fold_servo.locate_wrist(q, rgb)
        expected = scene.mesh[:3, [0, -1]][:, :, [0, -1], :2]
        self.assertEqual(ok.tolist(), [True, True, True, False])
        torch.testing.assert_close(recovered[:3], expected, atol=0.004, rtol=0.0)
        self.assertTrue(torch.isfinite(recovered).all())

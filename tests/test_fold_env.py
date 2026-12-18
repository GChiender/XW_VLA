import unittest
import torch
from pi1 import cloth4090 as cloth


class FeedbackTests(unittest.TestCase):
    def test_live_steps_match_original_including_delayed_second_grasp(self):
        self.assertTrue(
            hasattr(cloth, "LiveCloth"), "existing solver cannot receive post-observation actions"
        )
        ref = cloth.simulate(2, seed=18, n=5, steps=20)
        closed, jaw = ref["closed"].clone(), ref["grippers"].clone()
        closed[1, :, 1] = False
        replay = cloth.simulate(2, seed=18, n=5, steps=20, replay=dict(closed=closed, grippers=jaw))
        live = cloth.LiveCloth(2, seed=18, n=5, device="cpu")
        live.start(jaw[:, 0], closed[:, 0])
        for k in range(1, 20):
            live.step(jaw[:, k], closed[:, k])
            self.assertTrue(torch.equal(live.held, replay["attached"][:, k]))
            self.assertTrue(torch.equal(live.mesh, replay["positions"][:, k]))
        self.assertTrue(replay["attached"][0].all(-1).any())
        self.assertFalse(replay["attached"][1].all(-1).any())

    def test_displacement_is_causal_and_forbidden_after_pin(self):
        self.assertTrue(hasattr(cloth, "LiveCloth"), "no independent displacement")
        scene = cloth.LiveCloth(1, seed=20, n=5, device="cpu")
        p = scene.mesh[:, 0, [0, -1]].clone()
        scene.start(p, torch.zeros(1, 2, dtype=torch.bool))
        delta = torch.tensor([[0.020, 0.0]])
        original = scene.mesh.clone()
        scene.shift(delta)
        torch.testing.assert_close(scene.mesh - original, torch.tensor([0.02, 0.0, 0.0]).expand_as(original))
        scene.step(p, torch.ones(1, 2, dtype=torch.bool))
        self.assertFalse(scene.held.any())
        p[..., 0] += 0.02
        scene.step(p, torch.zeros_like(scene.held))
        scene.step(p, torch.ones_like(scene.held))
        self.assertTrue(scene.held.all())
        with self.assertRaises(ValueError):
            scene.shift(delta)


class WristTests(unittest.TestCase):
    def test_two_independent_wrist_images_track_the_executed_pose(self):
        from importlib.util import find_spec

        if not find_spec("warp"):
            self.skipTest("optional Warp rendering")
        self.assertIsNotNone(find_spec("pi1.fold_camera"), "need pose-aware synthetic wrist views")
        from pi1.fold_camera import wrist

        scene = cloth.LiveCloth(1, width=0.34, length=0.22, center=(0, 0.11), spread=0)
        p = torch.tensor([[[-0.17, 0.0, 0.05], [0.17, 0.0, 0.05]]])
        r = torch.tensor([[[[0.0, 1, 0], [1.0, 0, 0], [0.0, 0, -1.0]]]]).expand(1, 2, 3, 3)
        w = torch.full((1, 2), 0.030)
        im = wrist(scene.mesh, p, r, w, side=96)
        self.assertEqual(im.shape, (1, 2, 96, 128, 3))
        self.assertEqual(im.dtype, torch.uint8)
        self.assertFalse(torch.equal(im[:, 0], im[:, 1]))
        p[:, 1, 1] -= 0.075
        other = wrist(scene.mesh, p, r, w, side=96)
        self.assertTrue(torch.equal(im[:, 0], other[:, 0]))
        self.assertFalse(torch.equal(im[:, 1], other[:, 1]))


class FrameTests(unittest.TestCase):
    def test_mounted_yaw_and_pre_grasp_shift_use_table_axes(self):
        import math

        env = cloth.LiveCloth(
            1, n=5, seed=3, width=0.34, length=0.22, center=(0.011, 0.105), spread=0, angle=math.pi / 2
        )
        torch.testing.assert_close(env.mesh[0, 0, 0], torch.tensor([0.121, -0.065, 0.0]))
        torch.testing.assert_close(env.mesh[0, -1, -1], torch.tensor([-0.099, 0.275, 0.0]))
        bad = env.mesh[:, 0, [0, -1]].clone()
        bad[0, 1, 0] = float("nan")
        with self.assertRaises(ValueError):
            env.start(bad, torch.zeros(1, 2, dtype=torch.bool))
        env.start(torch.zeros_like(bad), torch.zeros(1, 2, dtype=torch.bool))
        with self.assertRaises(ValueError):
            env.step(bad, torch.zeros(1, 2, dtype=torch.bool))


class CameraCalibrationTests(unittest.TestCase):
    def test_mask_requires_red_green_and_blue_exclusion_and_scores_per_arm(self):
        from importlib.util import find_spec

        self.assertIsNotNone(find_spec("evidence.fold_lens"))
        from evidence.fold_lens import yellow, overlap

        rgb = torch.tensor(
            [[235, 249, 11], [220, 20, 9], [0, 255, 0], [241, 255, 215], [191, 185, 84]], dtype=torch.uint8
        )
        self.assertEqual(yellow(rgb).tolist(), [True, False, False, False, True])
        a = torch.tensor([[[[0, 1, 1]], [[1, 1, 0]]]], dtype=torch.bool)
        b = torch.tensor([[[[1, 1, 1]], [[1, 0, 0]]]], dtype=torch.bool)
        torch.testing.assert_close(overlap(a, b), torch.tensor([[2.0 / 3, 0.5]]))
        with self.assertRaises(ValueError):
            overlap(torch.zeros_like(a), b)

import unittest
import importlib.util
import torch
from pi1 import sim4090


class ExportTests(unittest.TestCase):
    def test_targets_do_not_cross_boundary(self):
        g = torch.arange(2 * 4 * 2 * 3).reshape(2, 4, 2, 3).float()
        c = torch.zeros(2, 4, 2, dtype=torch.bool)
        c[:, 1, 0] = True
        state, targets, valid = sim4090.commands(dict(grippers=g, closed=c))
        self.assertEqual(tuple(state.shape), (2, 4, 8))
        self.assertEqual(state[0, 1].tolist(), [6, 7, 8, 1, 9, 10, 11, 0])
        self.assertTrue(torch.equal(targets[:, :-1], state[:, 1:]))
        self.assertFalse(valid[:, -1].any())
        self.assertTrue(valid[:, :-1].all())
        self.assertFalse(targets[:, -1].any())

    def test_invalid_trajectory_rejected(self):
        for bad in [float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                sim4090.commands(
                    dict(
                        grippers=torch.full((1, 2, 2, 3), bad), closed=torch.zeros(1, 2, 2, dtype=torch.bool)
                    )
                )

    def test_miss_changes_one_side_only(self):
        src = {"grippers": torch.zeros(2, 10, 2, 3), "closed": torch.ones(2, 10, 2, dtype=torch.bool)}
        fault = sim4090.miss(src)
        self.assertTrue(src["closed"].all())
        self.assertTrue(fault["closed"][..., 0].all())
        self.assertFalse(fault["closed"][..., 1].any())
        self.assertTrue(torch.equal(fault["grippers"], src["grippers"]))

    @unittest.skipUnless(importlib.util.find_spec("warp"), "optional warp-lang renderer")
    def test_rgb_variation_preserves_geometry(self):
        from pi1.cloth_view import render

        xy = torch.linspace(-0.19, 0.19, 5)
        y, x = torch.meshgrid(xy, xy, indexing="ij")
        p = torch.stack([x, y, torch.zeros_like(x)], -1)[None, None]
        g = p[:, :, 0, [0, -1], :].clone()
        c = torch.ones(1, 1, 2, dtype=torch.bool)
        scene = dict(positions=p, grippers=g, closed=c)
        original = {k: v.clone() for k, v in scene.items()}
        a = render(scene, side=96, seed=4)
        self.assertEqual(tuple(a.shape), (1, 1, 3, 96, 96, 3))
        self.assertEqual(a.dtype, torch.uint8)
        self.assertTrue(torch.equal(a, render(scene, side=96, seed=4)))
        self.assertFalse(torch.equal(a, render(scene, side=96, seed=8)))
        self.assertFalse(torch.equal(a[:, :, 1], a[:, :, 2]))
        for key in scene:
            self.assertTrue(torch.equal(scene[key], original[key]))
        for now, past in zip(
            sim4090.commands({k: v.expand(-1, 2, *v.shape[2:]) for k, v in scene.items()}),
            sim4090.commands({k: v.expand(-1, 2, *v.shape[2:]) for k, v in original.items()}),
            strict=True,
        ):
            self.assertTrue(torch.equal(now, past))

    @unittest.skipUnless(importlib.util.find_spec("warp"), "optional warp-lang renderer")
    def test_no_silent_time_batch_mix(self):
        from pi1.cloth_view import render

        with self.assertRaises(ValueError):
            render(
                dict(
                    positions=torch.zeros((1, 2, 5, 5, 3)),
                    grippers=torch.zeros((2, 1, 2, 3)),
                    closed=torch.ones(1, 2, 2, dtype=torch.bool),
                ),
                side=32,
            )

    @unittest.skipUnless(importlib.util.find_spec("warp"), "optional warp-lang renderer")
    def test_negative_palette_index(self):
        from pi1.cloth_view import render

        with self.assertRaises(ValueError):
            render(
                dict(
                    positions=torch.zeros((1, 2, 5, 5, 3)),
                    grippers=torch.zeros((1, 2, 2, 3)),
                    closed=torch.ones(1, 2, 2, dtype=torch.bool),
                ),
                side=32,
                style_index=-1,
            )

    def test_parked_camera_has_no_label_pose(self):
        scene = {"positions": torch.zeros(2, 2, 5, 5, 3), "grippers": torch.randn(2, 2, 2, 3)}
        first = sim4090.initial_camera(scene)
        scene["grippers"].zero_()
        other = sim4090.initial_camera(scene)
        self.assertTrue(torch.equal(first["grippers"], other["grippers"]))
        self.assertFalse(first["closed"].any())

    @unittest.skipUnless(importlib.util.find_spec("warp") and importlib.util.find_spec("cv2"), "render + cv2")
    def test_grayscale_from_independent_parked_camera(self):
        from pi1.cloth_view import render
        import cv2

        grid = torch.linspace(-0.5, 0.5, 13)
        y, x = torch.meshgrid(grid * 0.48, grid * 0.36, indexing="ij")
        p = torch.stack([x + 0.02, y - 0.01, torch.zeros_like(x)], -1)[None, None]
        image = render(sim4090.initial_camera({"positions": p}), side=192, seed=991)[0, 0, 0].numpy()
        gray = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        self.assertIsNone(sim4090.sightline(gray))
        self.assertIsNone(sim4090.sightline(gray * 0, luminance=True))
        pose = sim4090.sightline(gray, luminance=True)
        self.assertIsNotNone(pose)
        self.assertAlmostEqual(pose[0], 0.02, places=2)
        self.assertAlmostEqual(pose[1], -0.01, places=2)

    @unittest.skipUnless(importlib.util.find_spec("warp") and importlib.util.find_spec("cv2"), "render + cv2")
    def test_half_hidden_rectangle_must_not_issue_grasp(self):
        from pi1.cloth_view import render
        import cv2
        from pi1.cloth4090 import _scene

        verts = _scene(1, 409017, "cpu", 13)[0].view(1, 1, 13, 13, 3)
        image = render(sim4090.initial_camera({"positions": verts}), side=192, seed=409100)[0, 0, 0].numpy()
        mono = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        mono[:, :96] = 0
        self.assertIsNotNone(sim4090.sightline(mono, luminance=True))
        self.assertIsNone(sim4090.sightline(mono, luminance=True, check_support=True))


@unittest.skipUnless(
    importlib.util.find_spec("warp") and importlib.util.find_spec("safetensors"), "optional renderer/export"
)
class ArtifactTests(unittest.TestCase):
    def test_reject_corrupted_images_and_scene_order(self):
        import hashlib
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from safetensors.torch import save_file
        from evidence.simweaver4090 import load_demos, DT, SEEDS, TASK, VIEWS

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "index.json"
            tensor = root / "demos.safetensors"
            spec = dict(
                complete=True,
                task=TASK,
                dt=DT,
                views=VIEWS,
                batch_per_seed=1,
                seeds=SEEDS,
                side=96,
                episodes=[dict(index=i, seed=s, scene=0, frames=80) for i, s in enumerate(SEEDS)],
            )
            rgb = torch.zeros(2, 96, 96, 3, dtype=torch.uint8)
            for image in (rgb.float(), rgb[:, :-1].contiguous(), rgb):
                save_file({"initial_rgb": image}, str(tensor))
                spec["sha256"] = hashlib.sha256(tensor.read_bytes()).hexdigest()
                manifest.write_text(json.dumps(spec))
                if image is not rgb:
                    with self.assertRaises(ValueError):
                        load_demos(root)
            self.assertTrue(torch.equal(load_demos(root)[1]["initial_rgb"], rgb))
            for key, value in (("seed", 42), ("scene", 1), ("frames", 79)):
                old = spec["episodes"][1][key]
                spec["episodes"][1][key] = value
                manifest.write_text(json.dumps(spec))
                with self.assertRaises(ValueError):
                    load_demos(root)
                spec["episodes"][1][key] = old
            for key, value in (("complete", False), ("sha256", "bad"), ("batch_per_seed", 0)):
                old = spec[key]
                spec[key] = value
                manifest.write_text(json.dumps(spec))
                with self.assertRaises(ValueError):
                    load_demos(root)
                spec[key] = old

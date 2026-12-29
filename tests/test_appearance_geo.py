import unittest


class GeometryTest(unittest.TestCase):
    def test_fisheye_inverse(self):
        import numpy as np
        from evidence.appearance_geo import rays

        # Equidistant angle of 0.5 rad at 50 pixels from the optical centre.
        c = dict(
            matrix=[[400, 0, 641.5], [0, 400, 481.5], [0, 0, 1]],
            distortion=[0, 0, 0, 0],
            resolution=[1280, 960],
        )
        rr = rays(c, 240)
        self.assertEqual(rr.shape, (240, 320, 3))
        self.assertTrue(np.allclose(rr[120, 160], [0, 0, 1], atol=1e-7))
        self.assertTrue(np.allclose(rr[120, 210], [np.sin(0.5), 0, np.cos(0.5)], atol=1e-7))
        self.assertTrue(np.allclose(rr[70, 160], [0, -np.sin(0.5), np.cos(0.5)], atol=1e-7))
        self.assertTrue(np.allclose(np.linalg.norm(rr, axis=-1), 1))

    def test_off_lens_pixels_are_masked(self):
        from evidence.appearance_geo import rays

        c = dict(
            matrix=[[374.0, 0, 627.0], [0, 372.0, 496.7], [0, 0, 1]],
            distortion=[0.007338035, -0.007099649, 0.0, 0.0],
            resolution=[1280, 960],
        )
        rr = rays(c, 240)
        self.assertEqual(rr[0, 0].tolist(), [0, 0, -1])
        self.assertGreater(rr[124, 157, 2], 0.999)

    def test_cloth_material_barycentric(self):
        try:
            import warp
        except ImportError:
            self.skipTest("Warp is required for the ray caster")
        from evidence.appearance_camera import texture_cell

        self.assertIsNotNone(warp)
        for face, vertices in enumerate([[(0, 0), (1, 0), (0, 1)], [(0, 1), (1, 0), (1, 1)]]):
            for uv, xy in zip([(1.0, 0.0), (0.0, 1.0), (0.0, 0.0)], vertices, strict=True):
                self.assertEqual(tuple(texture_cell(face, *uv)), xy)

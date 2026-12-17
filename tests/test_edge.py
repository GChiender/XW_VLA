import unittest

import torch

from pi1 import data
from pi1.action_check import check_path, detour


class EdgeCases(unittest.TestCase):
    def test_truncated_marker_exposes_existing_false_pass(self):
        state = torch.tensor([[-0.5, 0.92]])
        command = torch.tensor([[0.65, 0.14]])
        target = torch.tensor([1])
        objects = torch.tensor([[[0.0, 0.949], [0.0, -0.8]]])
        rgb = data.render(objects, state[:, None])[:, 0]
        for legacy in (check_path, detour):
            self.assertTrue(torch.equal(legacy(rgb, state, command, target), command))
        self.assertLess(float((state + command * 0.5 - objects[:, 0]).norm()), 0.18)
        from pi1.action_check import peak_detour, peak_spots

        points, valid = peak_spots(rgb)
        self.assertTrue(valid.all())
        self.assertTrue(torch.allclose(points, objects, atol=1e-6))
        new = peak_detour(rgb, state, command, target)
        self.assertFalse(torch.equal(new, command))
        self.assertGreater(float((state + new * 0.5 - objects[:, 0]).norm()), 0.18)

    def test_bad_peaks_hold_and_normal_motion_is_unchanged(self):
        from pi1.action_check import peak_detour

        state = torch.tensor([[-0.5, 0.0]] * 6)
        command = torch.tensor([[0.5, 0.0]] * 6)
        target = torch.ones(6, dtype=torch.long)
        rgb = data.render(torch.tensor([[[0.0, 0.9], [0.7, 0.0]]] * 6), state[:, None])[:, 0]
        rgb[1] = 0.0
        rgb[2, 0] = float("nan")
        rgb[3, 2, 0, 0] = 1.0
        rgb[4, 2] *= 0.01
        rgb[5, 2] = 1.0
        out = peak_detour(rgb, state, command, target)
        self.assertTrue(torch.equal(out[:1], command[:1]))
        self.assertFalse(out[1:].any())

    def test_boundary_probes_have_both_physical_classes(self):
        from pi1.edge_eval import boundary

        stats = boundary(seed=26121973, samples=512)
        self.assertEqual(stats["unsafe"] + stats["safe"], 512)
        self.assertGreater(stats["unsafe"], 0)
        self.assertGreater(stats["safe"], 0)
        self.assertGreater(stats["float"]["centroid"]["missed"], 0)
        self.assertEqual(stats["float"]["peak"]["missed"], 0)
        self.assertEqual(stats["float"]["peak"]["wrong_after"], 0)
        self.assertLessEqual(stats["8bit"]["buffer"]["missed"], stats["8bit"]["peak"]["missed"])
        self.assertGreaterEqual(stats["8bit"]["buffer"]["unnecessary"], stats["8bit"]["peak"]["unnecessary"])

        interval = stats["8bit"]["interval"]
        self.assertEqual(interval["missed"], 0)
        self.assertEqual(interval["wrong_after"], 0)
        self.assertLess(interval["unnecessary"], stats["8bit"]["buffer"]["unnecessary"])

    def test_quantized_coordinate_intervals_cover_unseen_points(self):
        from pi1.action_check import quantized_spots, quantized_detour

        rng = torch.Generator().manual_seed(26121973)
        markers = torch.rand(512, 2, 2, generator=rng) * 1.9 - 0.95
        rgb = data.render(markers, torch.zeros(512, 1, 2))[:, 0]
        rgb = (rgb * 255).round() / 255
        xy, valid, error = quantized_spots(rgb)
        self.assertTrue(valid.all())
        self.assertTrue(((xy - markers).norm(dim=2) <= error).all())
        self.assertGreater(int((error < 0.001).sum()), 512)
        rgb[0, 0, 0, 0] = 1.0
        rgb[1] = 0
        rgb[2, 2, 4, 4] = torch.nan
        self.assertFalse(quantized_spots(rgb[:3])[1].any())
        self.assertFalse(
            quantized_detour(
                rgb[:3], torch.zeros(3, 2), torch.ones(3, 2), torch.ones(3, dtype=torch.long)
            ).any()
        )

    def test_flat_or_disconnected_peaks_do_not_look_like_a_single_marker(self):
        from pi1.action_check import peak_detour, peak_spots

        state = torch.tensor([[-0.5, 0.0]] * 5)
        proposal = torch.tensor([[1.0, 0.0]] * 5)
        objects = torch.tensor([[[0.0, 0.0], [0.7, 0.0]]] * 5)
        rgb = data.render(objects, state[:, None])[:, 0]
        # A single marker centred on half pixels legitimately has two adjacent maxima per axis.
        rgb[1, 0, 5:11, 5:11] = 1
        rgb[2, 0, 6, [3, 10]] = 1
        rgb[3, 0, 6, [14, 15]] = 1
        rgb[4, 0, [6, 7], [6, 7]] = 1
        _, valid = peak_spots(rgb)
        self.assertEqual(valid.tolist(), [True, False, False, False, False])
        approved = peak_detour(rgb, state, proposal, torch.ones(5, dtype=torch.long))
        self.assertFalse(approved[1:].any())

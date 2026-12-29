import unittest

import torch

from evidence.appearance_regions import factorial


class AppearanceTests(unittest.TestCase):
    def test_all_right_wrist_subsets(self):
        sim = torch.full((2, 240, 320, 3), 155, dtype=torch.uint8)
        real = torch.full_like(sim, 195)
        real[1, 72:168, 112:160] = torch.tensor([224, 240, 20])
        real[1, 116:130, 157:167] = 8
        frames, labels = factorial(real, sim, 0.0)
        self.assertEqual(frames.shape, (16, 2, 240, 320, 3))
        self.assertEqual(labels.shape, (96, 96))
        self.assertEqual(
            [int(labels[y, x]) for y, x in [(48, 48), (13, 48), (30, 10), (10, 82)]], [1, 2, 4, 8]
        )
        self.assertEqual(torch.unique(labels).tolist(), [1, 2, 4, 8])
        for j, image in enumerate(frames):
            expected = sim.clone()
            region = (labels & j) != 0
            expected[1, 72:168, 112:208][region] = real[1, 72:168, 112:208][region]
            self.assertTrue(torch.equal(image, expected), j)

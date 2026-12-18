import unittest
import torch
from evidence.fold_regions import regions


class Patches(unittest.TestCase):
    def test_exact_partition_and_untouched_opposite_wrist(self):
        source = torch.empty(2, 240, 320, 3, dtype=torch.uint8)
        source[0] = 17
        source[1] = 41
        other = source + 83
        for side in (0, 1):
            images = regions(source, other, side)
            self.assertEqual(images.shape, (4, 2, 240, 320, 3))
            self.assertTrue(torch.equal(images[0], source))
            self.assertTrue(torch.equal(images[3, side], other[side]))
            self.assertTrue((images[:, 1 - side] == source[1 - side]).all())
            inside = images[1, side] != source[side]
            outside = images[2, side] != source[side]
            self.assertEqual(inside.sum(), 96**2 * 3)
            self.assertTrue(inside[72:168, 112:208].all())
            self.assertTrue((inside ^ outside).all())
            self.assertTrue((images[1, side][inside] == other[side][inside]).all())
            self.assertTrue((images[2, side][outside] == other[side][outside]).all())
            images.zero_()
            self.assertEqual(source[1, 0, 0, 0], 41)
        for a, b, s in ((source[:1], other, 1), (source, other.float(), 0), (source, other, -1)):
            with self.assertRaises(ValueError):
                regions(a, b, s)

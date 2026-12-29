import unittest
import torch
from evidence import appearance_contact as study


class ContactStudy(unittest.TestCase):
    def test_accept_short_unambiguous_closure(self):
        q = torch.zeros(128, 16)
        q[65:91, 7] = 0.016
        q[44:75, 15] = 0.026
        try:
            got = study.windows([(q, None, None)])
        except ValueError as exc:
            self.fail(f"26 clear frames suffice for a 13-step query: {exc}")
        self.assertEqual(
            got.tolist(), [[0, 0, 52, 13, -10], [0, 0, 33, 32, -10], [0, 1, 78, 13, -10], [0, 2, 62, 13, -10]]
        )
        q[75:80, 15] = 0.015
        q[53:58, 15] = 0.0
        with self.assertRaises(ValueError):
            study.windows([(q, None, None)])

    def test_only_target_high_resolution_centre(self):
        dark = torch.zeros((2, 480, 640, 3), dtype=torch.uint8)
        bright = torch.full_like(dark, 255)
        for hand in [0, 1]:
            image = study.swap_center(dark, bright, hand)
            self.assertFalse(image[1 - hand].any())
            self.assertEqual(int((image == 255).sum()), 192 * 192 * 3)
            self.assertTrue((image[hand, 144:336, 224:416] == 255).all())
            self.assertFalse(dark.any())
        with self.assertRaises(ValueError):
            study.swap_center(dark, bright, -1)

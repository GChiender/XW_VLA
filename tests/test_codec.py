import unittest

import torch

from pi1.codec import FrameVAE


class FrameVAETests(unittest.TestCase):
    def test_patch_order_and_reconstruction_shape(self):
        codec = FrameVAE(latent_dim=5)
        frames = torch.zeros(2, 3, 3, 16, 16)
        before = codec.encode(frames)
        frames[1, 1, :, 8:, :8] = 1
        after = codec.encode(frames)
        self.assertEqual(after.shape, (2, 12, 5))
        changed = (after != before).any(dim=-1)
        self.assertEqual(changed.nonzero().tolist(), [[1, 6]])
        restored = codec.decode(after)
        self.assertEqual(restored.shape, frames.shape)
        self.assertTrue(((restored >= 0) & (restored <= 1)).all())
        changed_pixels = restored != codec.decode(before)
        self.assertTrue(changed_pixels.any())
        self.assertFalse(changed_pixels[frames == 0].any())

    def test_pretraining_and_freeze(self):
        codec = FrameVAE()
        images = torch.rand(3, 2, 3, 16, 16)
        loss = codec.loss(images)
        self.assertEqual(loss.ndim, 0)
        loss.backward()
        for parameter in codec.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertIs(codec.freeze(), codec)
        self.assertFalse(codec.training)
        self.assertFalse(any(p.requires_grad for p in codec.parameters()))
        self.assertFalse(codec.encode(images).requires_grad)

    def test_incomplete_grid_raises(self):
        with self.assertRaises(ValueError):
            FrameVAE().decode(torch.randn(1, 5, 8))


if __name__ == "__main__":
    unittest.main()

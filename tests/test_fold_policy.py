"""Contract checks for a frozen policy without any model weights."""

import unittest
from importlib.util import find_spec
import numpy as np


class PolicyIOTests(unittest.TestCase):
    def test_sequence_and_shape(self):
        self.assertIsNotNone(find_spec("evidence.fold_policy"), "no contract for a live wrist query")
        from evidence.fold_policy import request

        x = np.zeros((2, 2, 96, 128, 3), np.uint8)
        x[:, 1] = 255
        q = np.zeros((2, 16), np.float32)
        packet = request(q, x, ["fold", "hold"], [3, 3])
        self.assertEqual(packet["rgb"].shape, (2, 2, 96, 128, 3))
        self.assertEqual(int(packet["rgb"][1, 1].min()), 255)
        np.testing.assert_equal(packet["noise"][0], packet["noise"][1])
        with self.assertRaises(ValueError):
            request(q, x[:, 0], ["fold", "hold"], [3, 3])
        with self.assertRaises(ValueError):
            request(q, x, ["fold"], [3, 3])
        q[0, 1] = np.nan
        with self.assertRaises(ValueError):
            request(q, x, ["fold", "hold"], [3, 3])

    def test_siglip_legacy_name_is_one_to_one_and_checks_contents(self):
        from evidence import fold_policy
        import torch

        self.assertTrue(
            hasattr(fold_policy, "verify_import"), "no cross-check of flattened vision tensor names"
        )
        name = "model.vision_tower.vision_model.embeddings.patch_embedding.bias"
        new = "model.vision_tower.embeddings.patch_embedding.bias"
        a = torch.zeros(2)
        fold_policy.verify_import({name: a}, {new: a.clone()})
        with self.assertRaises(ValueError):
            fold_policy.verify_import({name: a}, {new: a + 1})
        with self.assertRaises(ValueError):
            fold_policy.verify_import({name: a, new: a}, {new: a})

    def test_angular_error_excludes_gripper_channels_and_endpoint_is_measured(self):
        from importlib.util import find_spec

        self.assertIsNotNone(find_spec("evidence.fold_replay"), "unseparated error units")
        import torch
        from evidence.fold_replay import score

        q = torch.zeros(2, 16)
        pred = q.clone()
        pred[:, [7, 15]] = 0.02
        score1 = score(pred, q)
        self.assertEqual(score1["joint_rad"].tolist(), [0, 0])
        self.assertEqual(score1["tip_mm"].tolist(), [0, 0])
        torch.testing.assert_close(score1["width_mm"], torch.tensor([20.0, 20.0]))
        pred[:, 3] = 0.7
        self.assertGreater(score(pred, q)["tip_mm"][0], 135.0)


class RepeatChecks(unittest.TestCase):
    def test_reinference_picks_only_allowed_pixel_source(self):
        self.assertIsNotNone(find_spec("evidence.fold_repeat"))
        from evidence.fold_repeat import inputs

        first = np.zeros((2, 2, 3, 4, 3), np.uint8)
        live = first + 22
        live[:, 1] = 170
        for mode in ("live", "blank"):
            np.testing.assert_array_equal(inputs(mode, live, first), live)
        np.testing.assert_array_equal(inputs("frozen", live, first), first)
        np.testing.assert_array_equal(inputs("black", live, first), first)
        np.testing.assert_array_equal(inputs("swap", live, first), live[:, ::-1])
        with self.assertRaises(ValueError):
            inputs("other", live, first)

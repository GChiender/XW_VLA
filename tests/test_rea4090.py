"""Small negative fixtures for the independent payload checks, no REA dependencies."""

import unittest

import torch

from evidence.rea4090 import check_rows


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        state = torch.zeros(2, 3, 8)
        state[1, :, 0] = torch.arange(3.0)
        target = torch.zeros_like(state)
        target[:, :-1] = state[:, 1:]
        self.scene = dict(
            state=state,
            target=target,
            attached=torch.zeros(2, 3, 2, dtype=torch.bool),
            valid=torch.tensor([[True, True, False], [True, True, False]]),
            positions=torch.zeros(2, 3, 3, 3, 3),
        )

    def test_small(self):
        self.assertEqual(check_rows(self.scene), 4)

    def test_misaligned_action(self):
        self.scene["target"][1, 0, 0] = 0
        with self.assertRaisesRegex(ValueError, "target"):
            check_rows(self.scene)

    def test_reject_cross_episode_mask_even_if_same_total(self):
        self.scene["valid"][0] = torch.tensor([True, False, True])
        with self.assertRaisesRegex(ValueError, "mask"):
            check_rows(self.scene)

    def test_reject_open_grip_claiming_contact(self):
        self.scene["attached"][0, 0, 0] = True
        with self.assertRaisesRegex(ValueError, "grip"):
            check_rows(self.scene)

    def test_reject_nonfinite_geometry(self):
        self.scene["positions"][1, -1, 0, 0, 0] = torch.nan
        with self.assertRaisesRegex(ValueError, "geometry"):
            check_rows(self.scene)


class OutputTests(unittest.TestCase):
    def test_report_cannot_truncate_existing_data(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from evidence.rea4090 import write_report

        with TemporaryDirectory() as directory:
            dst = Path(directory) / "weights.pt"
            dst.write_bytes(b"original")
            with self.assertRaises(FileExistsError):
                write_report(dst, {})
            self.assertEqual(dst.read_bytes(), b"original")

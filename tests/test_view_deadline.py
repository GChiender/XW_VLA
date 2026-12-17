from pathlib import Path
import unittest

import torch
from torch.nn.functional import one_hot

from pi1.multiview import StereoInventory
from pi1.recall_eval import paired_cases, read_model
from pi1.view_rig import render_exit


class DeadlineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.memory, _ = read_model(Path(__file__).resolve().parents[1] / "runs/recall_wide/31_motion.pt")
        cls.scene, cls.colour, _, cls.opening, _ = paired_cases(8, 26121973, 0)

    def see(self, delay, grace="decision", guard=False, fall=True):
        active = torch.ones_like(self.colour, dtype=torch.bool)
        view = render_exit(self.scene, self.colour, active & fall, active, 0, condition="front_hidden")
        view.arrival[:, :, 1] += torch.as_tensor(delay)
        reader = StereoInventory(self.memory, 16, grace=grace, guard_missing=guard)
        reader.read(self.opening)
        out = reader.read_views(view)
        return reader, out

    def test_use_static_wait_but_never_read_after_next_decision(self):
        for lag, credited in [(2, True), (3, True), (6, True), (8, True), (9, False)]:
            reader, out = self.see(lag)
            self.assertEqual(bool(out["on_time"][:, 3, 1].all()), credited)
            self.assertEqual(int(out["delta"].sum()), -16 if credited else 0)
            self.assertFalse(reader.blocked.any())
        _, old = self.see(3, grace=2)
        self.assertFalse(old["delta"].any())

    def test_reordering_within_the_deadline_keeps_one_capture_identity(self):
        _, clean = self.see(0)
        reader, late = self.see([0, 7, 9, 0, 1, 0])
        self.assertTrue(torch.equal(clean["delta"], late["delta"]))
        self.assertFalse(reader.counts.any())

    def test_guard_preserves_evidence_but_can_false_pause(self):
        for fall in (True, False):
            reader, _ = self.see(9, guard=True, fall=fall)
            self.assertTrue(reader.blocked.all())
            self.assertTrue(torch.equal(reader.counts, one_hot(self.colour, 2)))
        reader, _ = self.see(8, guard=True)
        self.assertFalse(reader.counts.any())
        self.assertFalse(reader.blocked.any())

    def test_stopped_rows_cannot_be_reopened_by_other_rows_missing_data(self):
        from pi1.deadline_eval import delayed

        active = torch.arange(16) % 2 == 1
        view = delayed(self.scene, self.colour, active, active, 1, delay=10)
        self.assertTrue(torch.equal(view.arrival[~active, :, 1], torch.arange(6).expand(8, -1)))
        self.assertTrue(torch.equal(view.arrival[active, :, 1], torch.arange(6).expand(8, -1) + 10))

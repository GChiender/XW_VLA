import json
from pathlib import Path
import unittest

import torch

from pi1.inventory import Inventory
from pi1.recall_eval import paired_cases, read_model

ROOT = Path(__file__).resolve().parents[1]


class InventoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _ = read_model(ROOT / "runs/recall_wide/31_motion.pt")

    def test_row12_two_blues_minus_one_leaves_blue(self):
        scene, colour, priority, initial, tail = paired_cases(256, 26121973, 0)
        old = json.loads((ROOT / "runs/recall_wide/loop.json").read_text())
        trace = old["first_touch"]["slip"]["examples"]["12"]
        self.assertEqual(
            (int(colour[12]), int(priority[12]), trace[0]["drawn"], trace[0]["fallen"]), (1, 0, 1, True)
        )
        self.assertEqual(trace[0]["bits"], [False, False])
        frames = torch.cat(
            [initial[12:13], tail[12:13, 1:], initial[12:13, 1:], initial[12:13].flip(1)[:, 1:]], 1
        )
        states = Inventory(self.model, 1).read(frames)
        self.assertEqual(states[0, [5, 10, 15, 20]].tolist(), [[0, 1], [0, 1], [0, 2], [0, 1]])

    def test_unseen_red_must_not_disappear_when_blue_enters(self):
        from pi1.recall import centre_on_rim

        _, colour, _, frames, _ = paired_cases(256, 26121973, 3.5)
        self.assertEqual(int(colour[5]), 1)
        # A red item is already inside. Projecting the clipped blue path alone
        # into the raw gates makes the frozen encoder predict an extra red exit.
        _, _, _, initial, _ = paired_cases(256, 26121973, 0)
        red = initial[5 + 256 : 5 + 257]
        aligned = centre_on_rim(frames[5:6])
        for mode, expected in [("raw", [0, 1]), ("confirmed", [1, 1])]:
            state = Inventory(self.model, 1, mode)
            state.read(red)
            self.assertEqual(state.read(aligned)[0, -1].tolist(), expected)

    def test_null_events_and_chunk_boundaries(self):
        _, _, _, entry, side = paired_cases(6, 26121973, 0)
        active = entry[:4]
        wait = active[:, 2:3].expand(-1, 17, -1, -1, -1)
        frames = torch.cat([active[:, :3], wait, active[:, 3:], side[:4], active, active.flip(1)], 1)
        one = Inventory(self.model, 4)
        steps = one.read(frames)
        other = Inventory(self.model, 4)
        chunks = torch.cat([other.read(block) for block in frames.split([3, 7, 10, 9, 12], dim=1)], dim=1)
        self.assertTrue(torch.equal(steps, chunks))
        self.assertEqual(steps[:, :20].count_nonzero().item(), 0)
        self.assertTrue(
            torch.equal(steps.sum(-1), torch.tensor([[0] * 20 + [1] * 12 + [2] * 6 + [1] * 3] * 4))
        )
        self.assertFalse(one.conflict.any())

    def test_reversing_an_absent_item_sets_an_inconsistency(self):
        _, _, _, frames, _ = paired_cases(6, 26121973, 0)
        counter = Inventory(self.model, 12)
        self.assertFalse(counter.read(frames.flip(1)).any())
        self.assertTrue(counter.conflict.all())
        with self.assertRaises(ValueError):
            counter.read(frames[:, :0])

    def test_excess_is_retrieved_before_filling_then_stop_only_at_exact_count(self):
        from pi1.inventory import choose

        counts = torch.tensor([[0, 2], [0, 1], [1, 1], [2, 1], [1, 1], [0, 0], [1, 2]])
        quota = torch.tensor([[1, 1], [1, 1], [1, 1], [1, 1], [2, 1], [1, 1], [0, 0]])
        priority = torch.tensor([0, 1, 0, 1, 0, 1, 1])
        op, colour = choose(counts, quota, priority)
        self.assertEqual(op.tolist(), [-1, 1, 0, -1, 1, 1, -1])
        self.assertEqual(colour.tolist(), [1, 0, -1, 0, 0, 1, 1])
        self.assertEqual(choose(counts, quota, priority, repair=False)[0].tolist(), [1, 1, 0, 0, 1, 1, 0])

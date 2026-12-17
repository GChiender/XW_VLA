import unittest

import torch

from pi1.recall_loop import deposit


class RecallLoopTests(unittest.TestCase):
    def test_first_contact_changes_the_next_observation(self):
        # Target blue, but touched red, missed, or actually got blue.
        counts = torch.tensor([[1, 0], [1, 0], [1, 0]])
        touch = torch.tensor([0, -1, 1])
        updated, drawn = deposit(counts, touch, failed=torch.zeros(3, dtype=torch.bool))
        self.assertEqual(updated.tolist(), [[2, 0], [1, 0], [1, 1]])
        self.assertEqual(drawn.tolist(), [0, -1, 1])
        self.assertEqual(counts.tolist(), [[1, 0]] * 3)

    def test_failed_grasp_does_not_add_a_piece(self):
        counts = torch.tensor([[1, 0]])
        updated, drawn = deposit(counts, torch.tensor([1]), failed=torch.tensor([True]))
        self.assertTrue(torch.equal(updated, counts))
        self.assertEqual(drawn.item(), -1)

    def test_loop_waits_six_more_frames_and_stops_on_first_contact(self):
        from pathlib import Path
        from unittest.mock import patch
        from pi1.recall_eval import read_model
        from pi1.recall_loop import simulate

        root = Path(__file__).resolve().parents[1]
        memory, _ = read_model(root / "runs/recall_wide/31_motion.pt")
        with patch.object(memory, "read", wraps=memory.read) as record:
            for event, expected_attempts in (("ordinary", 1), ("slip", 2), ("miss_grasp", 2)):
                result = simulate(memory, None, pairs=16, seed=26121973, scenario=event, ideal=True)
                self.assertEqual(result["success"], 32)
                self.assertEqual(len(result["attempts"]), expected_attempts)
                self.assertEqual(record.call_args_list[2].args[0].shape[1], 7)
                record.reset_mock()

    def test_wrong_colour_is_visible_and_duplicate_never_scores(self):
        from pathlib import Path
        from unittest.mock import patch
        from pi1.recall_eval import read_model, paired_cases
        from pi1.recall_loop import simulate

        root = Path(__file__).resolve().parents[1]
        memory, _ = read_model(root / "runs/recall_wide/31_motion.pt")
        _, first, _, _, _ = paired_cases(16, 26121973, 0)
        with patch(
            "pi1.recall_loop.reach", side_effect=[{"first_touch": first}, {"first_touch": 1 - first}]
        ) as move:
            result = simulate(memory, None, pairs=16, seed=26121973, scenario="ordinary")
        self.assertEqual(move.call_count, 2)
        self.assertTrue(move.call_args.kwargs["first_contact_only"])
        self.assertEqual(result["duplicate"], 32)
        self.assertEqual(result["success"], 0)
        self.assertEqual(result["not_stopped"], 0)

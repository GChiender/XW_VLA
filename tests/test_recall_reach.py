import unittest
from unittest.mock import patch

import torch

from pi1 import data
from pi1.model import Policy
from pi1.recall_reach import next_target, reach


class RecallReachTests(unittest.TestCase):
    def test_empty_uses_priority_singleton_selects_missing_full_stops(self):
        # Four possible occupancy states, each with both priorities.
        bits = torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=torch.bool).repeat_interleave(2, 0)
        priority = torch.tensor([0, 1] * 4)
        self.assertEqual(next_target(bits, priority).tolist(), [0, 1, 1, 1, 0, 0, -1, -1])

    def test_equal_pairs_reuse_rgb_state_noise_and_outputs(self):
        model = Policy().eval()
        bits = torch.tensor([[1, 0], [0, 1]], dtype=torch.bool).repeat(2, 1)
        goal = torch.tensor([0, 1, 0, 1])
        # Isolate the simulator from tiny row-dependent FP32 differences
        # in batched neural inference. Same commands must yield bitwise
        # identical observations and noise on every subsequent tick.
        stationary = {"actions": torch.zeros(4, 4, 2), "task": goal}
        rng = torch.random.get_rng_state()
        with patch.object(model, "predict", return_value=stationary) as predict:
            row = reach(model, bits, goal, max_ticks=3)
        self.assertEqual(predict.call_count, 3)
        self.assertEqual(row["reached"].tolist(), [-1] * 4)
        self.assertEqual(row["ticks"].tolist(), [3] * 4)
        for args, kwargs in predict.call_args_list:
            self.assertEqual(set(kwargs), {"noise"})
            for value in [*args[0].values(), kwargs["noise"]]:
                a, b = value.chunk(2)
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        for value in row.values():
            self.assertEqual(*[half.tolist() for half in value.chunk(2)])
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))

    def test_only_active_rows_move_and_first_touch_does_not_complete_the_wrong_goal(self):
        # Walk from x=-0.5 via red (0) to blue (0.75). The first model
        # task deliberately disagrees with the adapter's target.
        model = Policy().eval()
        scene = torch.tensor([[[0.0, 0.0], [0.75, 0.0]]]), torch.tensor([[-0.5, 0.0]]), torch.tensor([1])
        states = []

        def predict(obs, *, noise):
            states.append(obs["state"][:, 0].tolist())
            task = torch.zeros(len(noise), dtype=torch.long)
            action = torch.zeros(len(noise), 4, 2)
            action[:, 0, 0] = 0.5 if len(states) == 3 else 1
            return {"task": task, "actions": action}

        bits = torch.tensor([[1, 0], [1, 1]], dtype=torch.bool)
        with patch.object(data, "scene", return_value=scene), patch.object(model, "predict", predict):
            row = reach(model, bits, torch.tensor([0, 0]), max_ticks=5)
        self.assertEqual(states, [[-0.5], [0.0], [0.5]])
        self.assertEqual(row["target"].tolist(), [1, -1])
        self.assertEqual(row["first_task"].tolist(), [0, -1])
        self.assertEqual(row["first_touch"].tolist(), [0, -1])
        self.assertEqual(row["reached"].tolist(), [1, -1])
        self.assertEqual(row["ticks"].tolist(), [3, 0])

    def test_memory_swap_only_changes_the_phase_at_first_prediction(self):
        model = Policy().eval()
        bits = torch.tensor([[1, 0], [0, 1], [0, 1], [1, 0]], dtype=torch.bool)
        priority = torch.tensor([0, 1, 0, 1])
        with patch.object(model, "predict", wraps=model.predict) as predict:
            row = reach(model, bits, priority, max_ticks=1)
        obs = predict.call_args.args[0]
        self.assertEqual(obs["memory"].tolist(), [1, 1, 0, 0])
        self.assertEqual(row["target"].tolist(), [1, 0, 0, 1])
        for key in ("images", "state", "goal", "metadata"):
            self.assertTrue(torch.equal(*obs[key].chunk(2)))
        self.assertTrue(torch.equal(*predict.call_args.kwargs["noise"].chunk(2)))

    def test_full_stops_without_a_policy_call_and_invalid_pairs_fail(self):
        model = Policy().eval()
        full = torch.ones(2, 2, dtype=torch.bool)
        with patch.object(model, "predict") as predict:
            row = reach(model, full, torch.tensor([0, 0]))
            predict.assert_not_called()
        self.assertEqual(row["ticks"].tolist(), [0, 0])
        for key in ("target", "first_task", "first_touch", "reached"):
            self.assertEqual(row[key].tolist(), [-1, -1])
        with self.assertRaises(ValueError):
            reach(model, full, torch.tensor([0, 1]))

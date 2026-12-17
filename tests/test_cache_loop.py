import unittest
import torch


class CacheLoopTests(unittest.TestCase):
    def test_each_row_resets_its_own_history_without_crossing_the_boundary(self):
        from pi1.cache_loop import Delay

        delayed = Delay(2, True)

        def step(t, change=(False, False)):
            row = torch.tensor([t, t + 100.0]).reshape(2, 1, 1, 1)
            cache = [(row, row * 2), (row + 1, row * 2 + 1)]
            selected = delayed.choose(cache, torch.tensor(change))
            self.assertTrue(torch.equal(selected[0][1], selected[0][0] * 2))
            self.assertTrue(torch.equal(selected[1][0], selected[0][0] + 1))
            return selected[0][0].flatten().tolist()

        self.assertEqual(step(0), [0, 100])
        self.assertEqual(step(1), [1, 101])
        self.assertEqual(step(2, (True, False)), [2, 100])
        self.assertEqual(step(3), [3, 101])
        self.assertEqual(step(4), [2, 102])
        with self.assertRaises(ValueError):
            Delay(-1, False)

    def test_unmodified_predictions_and_hook_lifetime(self):
        from pi1.cache_loop import Scheduled
        from pi1.model import Policy
        from pi1 import data

        model = Policy().eval()
        objects, state, goal = data.scene(4, "cpu")
        images = data.render(objects, state[:, None])
        obs = data.observe(images[:, :, None], state, goal, torch.zeros_like(goal))
        change = torch.zeros_like(goal, dtype=torch.bool)
        x = torch.randn(4, 4, 2)
        reference = model.predict(obs, noise=x, steps=4)
        wrapper = Scheduled(model, 4, 0, False)
        actual = wrapper.predict(obs, noise=x, refresh=change)
        self.assertTrue(torch.equal(actual["actions"], reference["actions"]))
        self.assertEqual(wrapper.evaluations, 4)
        self.assertFalse(model.generator._forward_pre_hooks)
        with self.assertRaises(ValueError):
            wrapper.predict(obs, noise=x, q=2, refresh=change)
        self.assertFalse(model.generator._forward_pre_hooks)

    def test_rollout_summary_only_adds_row_outcomes_when_requested(self):
        from pi1.evaluate import rollout
        from pi1.model import Policy

        model = Policy().eval()
        torch.manual_seed(0)
        a, first = rollout(model, 4, 0.5, max_ticks=3)
        torch.manual_seed(0)
        b, other = rollout(model, 4, 0.5, max_ticks=3, include_outcomes=True)
        self.assertEqual(first, other)
        self.assertEqual(len(b.pop("failures")), 4 - a["successes"])
        self.assertEqual(a, b)

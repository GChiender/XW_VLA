import unittest
import torch


class StepBudgetTests(unittest.TestCase):
    def test_adapter_calls_original_policy_without_changing_noise_or_state(self):
        from evidence.step_budget import Budget
        from pi1 import data
        from pi1.model import Policy

        model = Policy().eval()
        objects, state, goal = data.scene(4, "cpu")
        obs = data.observe(
            data.render(objects, state[:, None])[:, :, None], state, goal, torch.zeros_like(goal)
        )
        start = torch.randn(4, 4, 2)
        snapshot = start.clone()
        wrapped = Budget(model, 2)
        self.assertIs(wrapped, wrapped.eval())
        self.assertIs(wrapped.cfg, model.cfg)
        actual = wrapped.predict(obs, noise=start)
        expected = model.predict(obs, noise=start, steps=2)
        self.assertTrue(torch.equal(actual["actions"], expected["actions"]))
        self.assertTrue(torch.equal(snapshot, start))
        with self.assertRaises(ValueError):
            Budget(model, 0)
        with self.assertRaises(ValueError):
            wrapped.predict(obs, steps=4)

    def test_paired_comparison_preserves_lost_and_fixed_cases(self):
        from evidence.step_budget import compare

        result = compare(dict(failures=[2, 5, 8], episodes=10), dict(failures=[1, 2], episodes=10))
        self.assertEqual(result, dict(fixed=[5, 8], lost=[1], both_failed=[2], both_succeeded=6))
        with self.assertRaises(ValueError):
            compare(dict(failures=[3], episodes=4), dict(failures=[1], episodes=10))
        with self.assertRaises(ValueError):
            compare(dict(failures=[3], episodes=4), dict(failures=[4], episodes=4))

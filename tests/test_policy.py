import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from pi1 import data
from pi1.experts import project_td, rank_proxy
from pi1.model import Policy
from pi1.train import load, save


class PolicyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(22)
        self.model = Policy()
        self.batch = data.batch(3)
        self.obs = self.batch["obs"]
        self.actions = self.batch["actions"]
        self.backbone = self.model.backbone
        _, self.cache, _ = self.backbone.observe(self.obs)

    def test_action_cannot_use_future_video_but_video_sees_action(self):
        expert = self.model.generator
        t = torch.rand(3)
        a = torch.randn_like(self.actions)
        v = torch.randn(3, 8, 8)
        standalone, _ = expert(self.cache, a, t)
        joint, video = expert(self.cache, a, t, v, t)
        changed, _ = expert(self.cache, a, t, -v, 1 - t)
        _, changed_video = expert(self.cache, -a, t, v, t)
        torch.testing.assert_close(standalone, joint, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(joint, changed)
        self.assertGreater((video - changed_video).abs().max().item(), 1e-5)

    def test_no_target_tokens_in_generation_cache_and_no_future_teacher_access(self):
        _, plan = self.backbone.plan(self.cache, self.batch["task"])
        q = torch.ones(3)
        ids = torch.randint(17, (3, 8))
        altered = ids.clone()
        altered[:, 3:] = (altered[:, 3:] + 1) % 17
        args = (plan, self.batch["motion"], q)
        a, logits, _ = self.backbone.condition(*args, ids)
        b, other, _ = self.backbone.condition(*args, altered)
        c, _, _ = self.backbone.condition(*args)
        for layer_a, layer_b, layer_c in zip(a, b, c):
            torch.testing.assert_close(layer_a, layer_b)
            torch.testing.assert_close(layer_a, layer_c)
        torch.testing.assert_close(logits[:, :4], other[:, :4])
        self.assertFalse(torch.allclose(logits[:, 4:], other[:, 4:]))

    def test_gradient_isolation_and_joint_training(self):
        terms = self.model.losses(self.batch)
        (terms["action"] + terms["video"] + terms["td"]).backward()
        self.assertTrue(all(p.grad is None for p in self.backbone.parameters()))
        for expert in (self.model.critic, self.model.generator):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() for p in expert.parameters()))
        (terms["task"] + terms["motion"] + terms["discrete"]).backward()
        self.assertGreater(self.backbone.vision.patch.weight.grad.norm().item(), 0)
        self.assertTrue(all(p.grad is None for p in self.model.codec.parameters()))

    def test_value_is_blind_to_action_and_q_is_sensitive(self):
        v1, q1 = self.model.critic(self.cache, self.actions)
        v2, q2 = self.model.critic(self.cache, torch.randn_like(self.actions))
        v_only, _ = self.model.critic(self.cache)
        torch.testing.assert_close(v1, v2)
        torch.testing.assert_close(v1, v_only)
        self.assertFalse(torch.allclose(q1, q2))

    def test_window_evicts_history_and_accepts_multiple_views(self):
        images = self.obs["images"]
        older = torch.randn_like(images[:, :1])
        extended = {**self.obs, "images": torch.cat([older, images], dim=1)}
        _, keys, _ = self.backbone.observe(extended)
        torch.testing.assert_close(keys, self.cache)
        multi = {
            **self.obs,
            "images": images.expand(-1, -1, 2, -1, -1, -1),
            "camera_ids": torch.tensor([0, 3]),
        }
        _, keys, _ = self.backbone.observe(multi)
        self.assertEqual(tuple(keys[0][0].shape), (3, 1, 6 * 2 * 4 + 5, 16))

    def test_noise_replay_through_checkpoint_and_video_omission(self):
        noise = torch.randn_like(self.actions)
        sample = self.model.predict(self.obs, noise=noise)
        self.assertIsNone(sample["video"])
        with TemporaryDirectory() as d:
            save(Path(d), self.model, 7)
            policy, step = load(Path(d) / "model.pt")
        self.assertEqual(step, 7)
        replay = policy.predict(self.obs, noise=noise, video_frames=2)
        self.assertEqual(tuple(replay["video"].shape), (3, 2, 3, 16, 16))
        torch.testing.assert_close(sample["actions"], replay["actions"], atol=2e-6, rtol=1e-5)

    def test_invalid_inference_inputs(self):
        for kwargs in (dict(steps=0), dict(q=-0.1), dict(q=2)):
            with self.assertRaises(ValueError):
                self.model.predict(self.obs, **kwargs)


class CriticMathTests(unittest.TestCase):
    def test_projection_preserves_mass_and_respects_terminals(self):
        atoms = torch.tensor([-1.0, 0.0, 1.0])
        prob = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        target = project_td(
            prob, torch.tensor([0.0, -0.5, 0.6]), torch.tensor([True, False, False]), atoms, 0.9
        )
        torch.testing.assert_close(target, torch.tensor([[0.0, 1.0, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]))

    def test_rank_for_ties_and_extremes(self):
        v = torch.tensor([[0.0, 1.0, 0.0]]).expand(3, -1)
        torch.testing.assert_close(rank_proxy(v, torch.eye(3)), torch.tensor([0.0, 0.5, 1.0]))

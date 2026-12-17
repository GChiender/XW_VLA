"""Independent, small-scale reconstruction of mechanisms described in π1 §3."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .codec import FrameVAE
from .experts import Critic, Generation
from .layers import Stack, Vision, positions, trim


@dataclass(frozen=True)
class Config:
    width: int = 64
    heads: int = 4
    kv_heads: int = 1
    depth: int = 2
    latent_dim: int = 8
    state_dim: int = 2
    action_dim: int = 2
    horizon: int = 4
    views: int = 4
    bins: int = 17
    goals: int = 2
    phases: int = 2
    tasks: int = 2
    motions: int = 4


class Backbone(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        self.vision = Vision(d, cfg.heads)
        self.camera = nn.Embedding(cfg.views, d)
        self.goal = nn.Embedding(cfg.goals, d)
        self.memory = nn.Embedding(cfg.phases, d)
        self.metadata = nn.Linear(2, d)
        self.state = nn.Linear(cfg.state_dim, d)
        self.query = nn.Parameter(torch.randn(1, 1, d) * 0.25)
        self.task = nn.Embedding(cfg.tasks, d)
        self.motion = nn.Embedding(cfg.motions, d)
        self.advantage = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.action = nn.Embedding(cfg.bins, d)
        self.net = Stack(d, cfg.heads, cfg.depth, kv_heads=cfg.kv_heads)
        self.task_out = nn.Linear(d, cfg.tasks)
        self.motion_out = nn.Linear(d, cfg.motions)
        self.discrete_out = nn.Linear(d, cfg.bins)
        self.delta_out = nn.Linear(d, cfg.action_dim)

    def observe(self, obs):
        images = obs["images"][:, -6:]
        b, t, v = images.shape[:3]
        features, points = self.vision(images)
        camera_ids = obs.get("camera_ids", torch.arange(v, device=images.device))
        visual = (features + self.camera(camera_ids)[None, None, :, None, :]).flatten(1, 3)
        current = torch.stack(
            [
                self.goal(obs["goal"]),
                self.memory(obs["memory"]),
                self.metadata(obs["metadata"]),
                self.state(obs["state"]),
            ],
            1,
        )
        x = torch.cat([visual, current, self.query.expand(b, -1, -1)], dim=1)
        times = torch.arange(1 - t, 1, device=x.device).repeat_interleave(4 * v)
        pos = positions(torch.cat([times, times.new_zeros(5)]))
        out, cache = self.net(x, pos)
        return self.task_out(out[:, -1]), cache, points[:, -1, 0]

    def plan(self, cache, task):
        x = self.task(task)[:, None]
        out, cache = self.net(x, positions(task.new_zeros(1)), cache)
        return self.motion_out(out[:, 0]), cache

    def condition(self, cache, motion, q, actions=None):
        x = (self.motion(motion) + self.advantage(q[:, None]))[:, None]
        n = cache[0][0].size(2)
        mask = None
        if actions is not None:
            # Autoregressive auxiliary supervision. Never expose action targets to experts.
            x = torch.cat([x, self.action(actions[:, :-1])], dim=1)
            length = x.size(1)
            mask = torch.ones(length, n + length, dtype=torch.bool, device=x.device).tril(n)
        pos = positions(torch.arange(x.size(1), device=x.device))
        out, full = self.net(x, pos, cache, mask)
        return trim(full, n + 1), self.discrete_out(out), self.delta_out(out[:, 0])


class Policy(nn.Module):
    def __init__(self, config=Config()):
        super().__init__()
        self.cfg = config
        self.backbone = Backbone(config)
        self.generator = Generation(config)
        self.critic = Critic(config)
        self.codec = FrameVAE(config.latent_dim).freeze()

    def losses(self, batch):
        task_logits, obs_cache, points = self.backbone.observe(batch["obs"])
        with torch.no_grad():
            _, next_cache, _ = self.backbone.observe(batch["next_obs"])
        td, rank = self.critic.loss(obs_cache, next_cache, batch)
        # q is a lower threshold. q=0 is sampled on all kinds of examples.
        q = rank * torch.rand_like(rank) * (torch.rand_like(rank) > 0.2)
        motion_logits, plan_cache = self.backbone.plan(obs_cache, batch["task"])
        actions = batch["actions"]
        scaled = (actions.flatten(1).clamp(-1, 1) + 1) * ((self.cfg.bins - 1) / 2)
        target = scaled.round().long()
        cache, logits, delta = self.backbone.condition(plan_cache, batch["motion"], q, target)
        video = self.codec.encode(batch["future"])
        act_loss, video_loss = self.generator.loss(cache, actions, video)
        losses = dict(
            task=F.cross_entropy(task_logits, batch["task"]),
            motion=F.cross_entropy(motion_logits, batch["motion"]),
            discrete=F.cross_entropy(logits.transpose(1, 2), target),
            delta=F.l1_loss(delta, actions.mean(1)),
            action=act_loss,
            video=video_loss,
            td=td,
        )
        if "points" in batch:
            losses["ground"] = F.mse_loss(points, batch["points"])
        return losses

    @torch.no_grad()
    def predict(self, obs, q=0.5, steps=8, noise=None, task=None, motion=None, video_frames=0, refresh=None):
        """Reuse earlier decisions except on rows flagged in the boolean refresh mask."""
        if not 0 <= q <= 1:
            raise ValueError("q must be in [0,1]")
        state = obs["state"]
        b = len(state)
        task_logits, cache, points = self.backbone.observe(obs)
        if task is None:
            task = task_logits.argmax(-1)
        elif refresh is not None:
            task = torch.where(refresh, task_logits.argmax(-1), task)
        motion_logits, cache = self.backbone.plan(cache, task)
        if motion is None:
            motion = motion_logits.argmax(-1)
        elif refresh is not None:
            motion = torch.where(refresh, motion_logits.argmax(-1), motion)
        cache, _, _ = self.backbone.condition(cache, motion, state.new_full((b,), q))
        if noise is None:
            noise = torch.randn(b, self.cfg.horizon, self.cfg.action_dim, device=state.device)
        video = None
        if video_frames:
            video = torch.randn(b, 4 * video_frames, self.cfg.latent_dim, device=state.device)
        actions, latents = self.generator.sample(cache, noise, steps, video)
        return dict(
            actions=actions,
            task=task,
            motion=motion,
            points=points,
            video=None if latents is None else self.codec.decode(latents),
        )

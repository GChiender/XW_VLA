"""Generation and value streams. Each sees detached backbone keys and values."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .layers import Stack, positions, trim


def flow_pair(target, time):
    """OpenPI convention: time 0 is data, 1 is Gaussian noise."""
    velocity = torch.randn_like(target) - target
    return target + time[:, None, None] * velocity, velocity


class Generation(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        self.act_in = nn.Linear(cfg.action_dim, d)
        self.act_out = nn.Linear(d, cfg.action_dim)
        self.video_in = nn.Linear(cfg.latent_dim, d)
        self.video_out = nn.Linear(d, cfg.latent_dim)
        self.register_buffer("frequency", 2 * math.pi * torch.logspace(-1, 1, d // 2))
        self.time = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.net = Stack(d, cfg.heads, cfg.depth, timed=True, kv_heads=cfg.kv_heads)

    def forward(self, cache, actions, ta, video=None, tv=None):
        b, horizon, _ = actions.shape
        x = self.act_in(actions)
        times = ta[:, None].expand(b, horizon)
        ticks = torch.arange(1, horizon + 1, device=x.device)
        pos = positions(ticks)
        mask = None
        if video is not None:
            n = video.size(1)
            if tv is None or n % 4:
                raise ValueError("video requires its own time and 4 tokens per frame")
            x = torch.cat((x, self.video_in(video)), dim=1)
            times = torch.cat((times, tv[:, None].expand(b, n)), dim=1)
            j = torch.arange(n, device=x.device)
            vpos = positions(2 * (j // 4 + 1), j // 2 % 2, j % 2)
            pos = torch.cat([pos, vpos])
            length = cache[0][0].size(2) + horizon + n
            mask = torch.ones(horizon + n, length, dtype=torch.bool, device=x.device)
            mask[:horizon, -n:] = False  # SDPA: True permits attention.
        phase = times[..., None] * self.frequency
        time = self.time(torch.cat([phase.sin(), phase.cos()], dim=-1))
        z, _ = self.net(x, pos, trim(cache, detach=True), mask, time)
        return self.act_out(z[:, :horizon]), self.video_out(z[:, horizon:]) if video is not None else None

    def loss(self, cache, actions, video):
        b = len(actions)
        # Inverse CDF for Beta(1.5, 1); the video exponent is a local choice.
        ta = 0.001 + 0.999 * torch.rand(b, device=actions.device).pow(2 / 3)
        tv = torch.rand_like(ta).pow(1 / 5)
        xa, va = flow_pair(actions, ta)
        xv, vv = flow_pair(video, tv)
        pred_a, pred_v = self(cache, xa, ta, xv, tv)
        return F.mse_loss(pred_a, va), F.mse_loss(pred_v, vv)

    @torch.no_grad()
    def sample(self, cache, noise, steps=8, video_noise=None):
        if steps < 1:
            raise ValueError("steps must be positive")
        actions, video = noise, video_noise
        for step in range(steps, 0, -1):
            t = noise.new_full((len(noise),), step / steps)
            va, vv = self(cache, actions, t, video, t)
            actions = actions - va / steps
            if video is not None:
                video = video - vv / steps
        return actions, video


def project_td(prob, reward, done, atoms, gamma):
    """Linear interpolation onto evenly spaced categorical returns (C51)."""
    target = reward[:, None] + gamma * (~done)[:, None] * atoms
    index = (target - atoms[0]) * ((len(atoms) - 1) / (atoms[-1] - atoms[0]))
    index = index.clamp(0, len(atoms) - 1)
    lo = index.long()
    frac = index - lo
    out = torch.zeros_like(prob)
    out.scatter_add_(1, lo, (1 - frac) * prob)
    out.scatter_add_(1, (lo + 1).clamp_max(len(atoms) - 1), frac * prob)
    return out


def rank_proxy(v, q):
    """P(return_Q > return_V) + 0.5 P(tie); independent draws, not PI's formula."""
    return ((v.cumsum(-1) - 0.5 * v) * q).sum(-1).clamp(0, 1)


class Critic(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.reads = nn.Parameter(torch.randn(2, cfg.width) * 0.3)
        self.action = nn.Linear(cfg.action_dim, cfg.width)
        self.net = Stack(cfg.width, cfg.heads, cfg.depth, kv_heads=cfg.kv_heads)
        self.register_buffer("atoms", torch.linspace(-1, 1, 21))
        self.value = nn.Linear(cfg.width, len(self.atoms))
        self.quality = nn.Linear(cfg.width, len(self.atoms))

    def forward(self, cache, actions=None):
        b, _, prefix_len, _ = cache[0][0].shape
        tokens = self.reads[:1].expand(b, -1, -1)
        mask = None
        if actions is not None:
            tokens = torch.cat([tokens, self.action(actions), self.reads[1:].expand(b, -1, -1)], 1)
            n = tokens.shape[1]
            mask = torch.ones(n, prefix_len + n, dtype=torch.bool, device=tokens.device)
            mask[0, prefix_len + 1 :] = False  # V(s) cannot look at candidate actions.
        pos = positions(torch.arange(tokens.size(1), device=tokens.device))
        x, _ = self.net(tokens, pos, trim(cache, detach=True), mask)
        v = self.value(x[:, 0])
        q = self.quality(x[:, -1]) if actions is not None else None
        return v, q

    def loss(self, cache, next_cache, batch):
        v, q = self(cache, batch["actions"])
        with torch.no_grad():
            future, _ = self(next_cache)
            target = project_td(future.softmax(-1), batch["reward"], batch["done"], self.atoms, 0.9)
            rank = rank_proxy(v.softmax(-1), q.softmax(-1))
        # On-policy samples update V and Q with the same observed transition.
        return F.cross_entropy(v, target) + F.cross_entropy(q, target), rank

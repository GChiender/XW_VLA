"""Small transformer components shared in design only. Experts own their weights."""

import torch
from torch import nn
from torch.nn import functional as F


def positions(t, y=0, x=0):
    y = torch.as_tensor(y, device=t.device)
    x = torch.as_tensor(x, device=t.device)
    return torch.stack(torch.broadcast_tensors(t, y, x), dim=-1)


def rotary(pos, head_dim):
    """Time, row and column use independent frequency bands, never flat indices."""
    if head_dim % 2 or head_dim < 6:
        raise ValueError("rotary head dimension must be even and >=6")
    i = torch.arange(head_dim // 2, device=pos.device)
    phase = pos[:, i % 3] * (10000.0 ** (-(i // 3) / ((head_dim // 2 + 2) // 3)))
    return phase.cos(), phase.sin()


def rotate(x, angles):
    cos, sin = angles
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1).to(x.dtype)


def trim(cache, length=None, detach=False):
    def cut(x):
        x = x[:, :, :length]
        return x.detach() if detach else x

    return [(cut(k), cut(v)) for k, v in cache]


class Block(nn.Module):
    def __init__(self, width, heads, timed=False, kv_heads=None):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads or heads
        if heads % self.kv_heads:
            raise ValueError("query heads must be divisible by KV heads")
        self.head_dim = width // heads
        self.pre = nn.RMSNorm(width, eps=1e-6)
        self.post = nn.RMSNorm(width, eps=1e-6)
        self.qkv = nn.Linear(width, width + 2 * self.head_dim * self.kv_heads, bias=False)
        if self.kv_heads != self.heads:
            self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
            self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.out = nn.Linear(width, width, bias=False)
        self.ffn = nn.Sequential(nn.Linear(width, 3 * width), nn.SiLU(), nn.Linear(3 * width, width))
        self.offset = nn.Parameter(torch.zeros(2, width)) if timed else None

    def forward(self, x, angles, prefix, mask, time):
        b, n, d = x.shape
        z = self.pre(x)
        if time is not None:
            z = z * (1 + time + self.offset[0])
        qkv = self.qkv(z).view(b, n, -1, self.head_dim).transpose(1, 2)
        q, k, v = qkv.split([self.heads, self.kv_heads, self.kv_heads], dim=1)
        if self.kv_heads != self.heads:
            q, k = self.q_norm(q), self.k_norm(k)
        if angles is not None:
            q, k = rotate(q, angles), rotate(k, angles)
        if prefix is not None:
            k = torch.cat((prefix[0], k), dim=2)
            v = torch.cat((prefix[1], v), dim=2)
        # Preserve compact KV storage even on CPUs without a fused GQA kernel.
        repeat = self.heads // self.kv_heads
        keys, values = k, v
        if repeat > 1:
            keys = k.repeat_interleave(repeat, dim=1)
            values = v.repeat_interleave(repeat, dim=1)
        z = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
        x = x + self.out(z.transpose(1, 2).reshape(b, n, d))
        z = self.post(x)
        if time is not None:
            z = z * (1 + time + self.offset[1])
        return x + self.ffn(z), (k, v)


class Stack(nn.Module):
    def __init__(self, width, heads, depth, timed=False, kv_heads=None):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.head_dim = width // heads
        self.layers = nn.ModuleList(Block(width, heads, timed, kv_heads) for _ in range(depth))
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.offset = nn.Parameter(torch.zeros(width)) if timed else None

    def forward(self, x, pos=None, prefix=None, mask=None, time=None):
        angles = rotary(pos, self.head_dim) if pos is not None else None
        cache = []
        for i, layer in enumerate(self.layers):
            x, kv = layer(x, angles, None if prefix is None else prefix[i], mask, time)
            cache.append(kv)
        x = self.norm(x)
        if time is not None:
            x = x * (1 + time + self.offset)
        return x, cache


class Vision(nn.Module):
    """Per-frame miniature ViT with a learned spatial keypoint readout."""

    def __init__(self, width, heads):
        super().__init__()
        self.patch = nn.Conv2d(3, width, 4, 4)
        self.location = nn.Parameter(torch.randn(16, width) * 0.15)
        self.vit = Stack(width, heads, 1)
        self.heat = nn.Linear(width, 3 * 16)
        self.project = nn.Linear(2, width)
        self.kind = nn.Parameter(torch.randn(3, width) * 0.25)
        xy = (torch.arange(16) - 7.5) / 6
        self.register_buffer("xy", torch.cartesian_prod(xy, xy).flip(1))

    def forward(self, images):
        b, t, v, c, h, w = images.shape
        if (c, h, w) != (3, 16, 16):
            raise ValueError("input must be RGB 16x16")
        x = self.patch(images.flatten(0, 2)).flatten(2).transpose(1, 2)
        x, _ = self.vit(x + self.location)
        maps = self.heat(x).view(-1, 4, 4, 3, 4, 4).permute(0, 3, 1, 4, 2, 5)
        points = maps.reshape(-1, 3, 256).softmax(-1) @ self.xy
        features = torch.cat([x.mean(1, keepdim=True), self.kind + self.project(points)], dim=1)
        return features.view(b, t, v, 4, -1), points.view(b, t, v, 3, 2)

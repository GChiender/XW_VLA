"""Inference-only tensor implementation for the pinned OpenArm SmolVLA checkpoint.

Architecture references (Apache-2.0):
  https://github.com/huggingface/lerobot/tree/059f344f98de95cbe221819b7d62683f9a4a43c6/src/lerobot/policies/smolvla
  https://github.com/huggingface/transformers/tree/v5.22.2/src/transformers/models/smolvlm

Uses the published layer names and shapes. No tokenizer, model downloads, training
code or device interfaces here. The caller checks the exact checkpoint digest.
"""

import math

import torch
from torch.nn import functional as F


def resize_rgb(images):
    """Keep the bottom right corner fixed (the public checkpoint's padding convention)."""
    h, w = images.shape[-2:]
    ratio = max(h, w) / 512
    nh, nw = int(h / ratio), int(w / ratio)
    rgb = F.interpolate(images, size=(nh, nw), mode="bilinear", align_corners=False)
    return F.pad(rgb, (512 - nw, 0, 512 - nh, 0)) * 2 - 1


def group_patches(x):
    """Turn a 32x32 feature grid into 8x8 local groups of 4x4 patches."""
    return x.reshape(len(x), 8, 4, 8, 4, -1).transpose(2, 3).reshape(len(x), 64, -1)


def masks(valid, horizon):
    """Bidirectional image/text prefix, one state token, causal action suffix."""
    prefix = valid[:, :, None] & valid[:, None, :]
    prefix[:, :-1, -1] = False
    causal = torch.ones((horizon, horizon), dtype=torch.bool, device=valid.device).tril()
    suffix = torch.cat((valid[:, None].expand(-1, horizon, -1), causal.expand(len(valid), -1, -1)), -1)
    return prefix, suffix


def rotation(position):
    exponent = torch.arange(32, device=position.device, dtype=torch.float32) / 32
    angle = position[:, :, None, None] / (10000.0**exponent)
    return angle.cos(), angle.sin()


def rotate(vectors, pair):
    cos, sin = pair
    u, v = vectors.chunk(2, -1)
    return torch.cat((u * cos - v * sin, v * cos + u * sin), -1)


def attend(q, k, v, visible):
    """15 query heads share 5 key/value heads, with an explicit boolean mask."""
    keys, values = (a.transpose(1, 2).repeat_interleave(3, dim=1) for a in (k, v))
    scores = (q.transpose(1, 2) @ keys.transpose(2, 3)) * 0.125
    scores.masked_fill_(~visible[:, None], torch.finfo(scores.dtype).min)
    return (scores.softmax(-1) @ values).transpose(1, 2).flatten(2)


class Smol4090:
    """One frozen FP32 policy. State, text, and camera masks can differ across interventions."""

    def __init__(self, weights, device):
        if len(weights) != 500 or sum(t.numel() for t in weights.values()) != 450_046_176:
            raise ValueError("expected the pinned 450M OpenArm policy")
        self.device = torch.device(device)
        self.weights = {
            key.removeprefix("model."): t.to(device=device, dtype=torch.float32) for key, t in weights.items()
        }
        self.vlm = "vlm_with_expert.vlm.model."
        self.expert = "vlm_with_expert.lm_expert."
        # Ten steps, noise at t=1. Compute once in the reference timestep precision.
        fraction = torch.linspace(0, 1, 360, dtype=torch.float64)
        freq = (0.004 * 1000**fraction).reciprocal() * (2 * math.pi)
        time = torch.tensor([1 - i * 0.1 for i in range(10)], dtype=torch.float32)
        phase = time[:, None] * freq
        self.time = torch.cat((phase.sin(), phase.cos()), -1).float().to(device)

    def linear(self, name, x):
        return F.linear(x, self.weights[name + ".weight"], self.weights.get(name + ".bias"))

    def vision(self, rgb):
        """Evaluate each camera once, even if several masks share the same image."""
        root = self.vlm + "vision_model."

        def norm(name, v):
            return F.layer_norm(v, (768,), self.weights[name + ".weight"], self.weights[name + ".bias"], 1e-6)

        patch = root + "embeddings.patch_embedding."
        x = F.conv2d(rgb, self.weights[patch + "weight"], self.weights[patch + "bias"], stride=16)
        x = x.flatten(2).transpose(1, 2) + self.weights[root + "embeddings.position_embedding.weight"]
        for i in range(12):
            block = root + f"encoder.layers.{i}."
            z = norm(block + "layer_norm1", x)
            q, k, v = (
                self.linear(block + "self_attn." + key + "_proj", z).unflatten(-1, (12, 64)).transpose(1, 2)
                for key in "qkv"
            )
            context = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
            x = x + self.linear(block + "self_attn.out_proj", context)
            hidden = self.linear(block + "mlp.fc1", norm(block + "layer_norm2", x))
            x = x + self.linear(block + "mlp.fc2", F.gelu(hidden, approximate="tanh"))
        groups = group_patches(norm(root + "post_layernorm", x))
        return self.linear(self.vlm + "connector.modality_projection.proj", groups)

    def rms(self, name, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * self.weights[name + ".weight"]

    def project(self, block, key, x):
        return self.linear(block + "self_attn." + key + "_proj", x).unflatten(-1, (-1, 64))

    def residual(self, block, x, context):
        h = x + self.linear(block + "self_attn.o_proj", context)
        u = self.rms(block + "post_attention_layernorm", h)
        gate = F.silu(self.linear(block + "mlp.gate_proj", u))
        return h + self.linear(block + "mlp.down_proj", gate * self.linear(block + "mlp.up_proj", u))

    def prefill(self, x, visible, angles):
        """Freeze prefix K/V; odd expert blocks project that prefix exactly once."""
        cache = []
        for i in range(16):
            block = self.vlm + f"text_model.layers.{i}."
            z = self.rms(block + "input_layernorm", x)
            k = rotate(self.project(block, "k", z), angles)
            v = self.project(block, "v", z)
            # The unused output of the final text layer never enters the action expert.
            if i < 15:
                q = rotate(self.project(block, "q", z), angles)
                x = self.residual(block, x, attend(q, k, v, visible))
            if i % 2:
                cross = self.expert + f"layers.{i}."
                k = self.project(cross, "k", k.flatten(2))
                v = self.project(cross, "v", v.flatten(2))
            cache.append((k, v))
        return cache

    @torch.inference_mode()
    def __call__(self, rgb, camera_mask, tokens, text_mask, state, noise):
        """Convert one three-camera observation into a batch of [50, 32] normalized chunks."""
        vision = self.vision(rgb).flatten(0, 1).expand(len(state), -1, -1)
        text = F.embedding(tokens, self.weights[self.vlm + "text_model.embed_tokens.weight"])
        prefix = torch.cat((vision, text), 1) * math.sqrt(960)
        x = torch.cat((prefix, self.linear("state_proj", state)[:, None]), 1)
        valid = torch.cat(
            (camera_mask.repeat_interleave(64, 1), text_mask, torch.ones_like(text_mask[:, :1])), 1
        )
        pre_mask, step_mask = masks(valid, noise.shape[1])
        cache = self.prefill(x, pre_mask, rotation(valid.cumsum(1) - 1))
        relative = torch.arange(noise.shape[1], device=noise.device)[None]
        local, absolute = rotation(relative), rotation(relative + valid.sum(1, keepdim=True))
        actions = noise
        for time in self.time:
            action_embed = self.linear("action_in_proj", actions)
            condition = torch.cat((action_embed, time.expand_as(action_embed)), -1)
            h = self.linear("action_time_mlp_out", F.silu(self.linear("action_time_mlp_in", condition)))
            for i, (k, v) in enumerate(cache):
                block = self.expert + f"layers.{i}."
                z = self.rms(block + "input_layernorm", h)
                q = rotate(self.project(block, "q", z), local if i % 2 else absolute)
                if i % 2:
                    context = attend(q, k, v, step_mask[:, :, : k.size(1)])
                else:
                    keys = torch.cat((k, rotate(self.project(block, "k", z), absolute)), 1)
                    values = torch.cat((v, self.project(block, "v", z)), 1)
                    context = attend(q, keys, values, step_mask)
                h = self.residual(block, h, context)
            velocity = self.linear("action_out_proj", self.rms(self.expert + "norm", h))
            actions = actions - 0.1 * velocity
        return actions

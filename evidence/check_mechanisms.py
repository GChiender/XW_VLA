"""Inspect the *local synthetic* policy, never an official PI checkpoint.

Run from the project root with python -B -m evidence.check_mechanisms.
Reuses the saved evaluation seed, batch size, noise order and checkpoint.
No optimizer, training, file writes, network, or hardware control.
"""

import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from pi1 import data
from pi1.train import load

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/gqa"


def gradients(model, batch):
    # Evaluate the original loss graph on four rows, without updating parameters.
    small = {
        key: ({k: v[:4] for k, v in value.items()} if isinstance(value, dict) else value[:4])
        for key, value in batch.items()
    }
    terms = model.losses(small)
    groups = {
        "backbone": model.backbone.vision.patch.weight,
        "shared_generation": model.generator.net.layers[0].qkv.weight,
        "action_input": model.generator.act_in.weight,
        "video_input": model.generator.video_in.weight,
        "value": model.critic.net.layers[0].qkv.weight,
    }

    def per_term(name):
        grads = torch.autograd.grad(terms[name], tuple(groups.values()), retain_graph=True, allow_unused=True)
        return {key: None if grad is None else grad.norm().item() for key, grad in zip(groups, grads)}

    return {term: per_term(term) for term in ("discrete", "action", "video", "td")}


@torch.no_grad()
def checks(model, batch, q):
    obs, label = batch["obs"], batch["actions"]
    noise = torch.randn_like(label)
    images = obs["images"]
    base = model.predict(obs, noise=noise, q=q)
    joint = model.predict(obs, noise=noise, q=q, video_frames=2)

    def intervention(**patch):
        out = model.predict({**obs, **patch}, noise=noise, q=q)
        return {
            "correct_task": int((out["task"] == batch["task"]).sum()),
            "action_mse": F.mse_loss(out["actions"], label).item(),
        }

    current = images[:, -1, :1].expand_as(batch["future"])
    stationary = current.clone()
    stationary[:, :, 1] = 0  # Keep only the fixed red/blue targets.
    video = {"predicted": joint["video"], "repeat_current": current, "remove_green": stationary}
    task, obs_kv, _ = model.backbone.observe(obs)
    motion, plan_kv = model.backbone.plan(obs_kv, task.argmax(-1))
    cond, _, _ = model.backbone.condition(plan_kv, motion.argmax(-1), noise.new_full((len(noise),), q))
    v, good = model.critic(obs_kv, label)
    v_reversed, wrong = model.critic(obs_kv, -label)
    _, idle = model.critic(obs_kv, torch.zeros_like(label))
    # Four commands scaled by 0.5. Restrict comparison to initially unmet
    # goals and feasible mirror endpoints so no component needs clipping.
    delta = label.sum(dim=1) * 0.5
    outside = delta.norm(dim=1) > 0.18
    bounded = (obs["state"] - delta).abs().amax(dim=1) <= 1
    valid = outside & bounded

    def score(logits):
        return logits.softmax(-1) @ model.critic.atoms

    used = {
        name: list(kv[0][0].shape[1:])
        for name, kv in (("obs", obs_kv), ("task", plan_kv), ("generator", cond))
    }
    return {
        "key_shape_without_batch": used,
        "unchanged": intervention(),
        "repeat_current_as_history": intervention(images=images[:, -1:].expand_as(images)),
        "invert_supplied_stage": intervention(memory=1 - obs["memory"]),
        "max_action_change_when_generating_video": (base["actions"] - joint["actions"]).abs().max().item(),
        "future_rgb_mse": {k: F.mse_loss(x, batch["future"]).item() for k, x in video.items()},
        "critic": {
            "max_V_logit_change_when_reversing_action": (v - v_reversed).abs().max().item(),
            "already_within_goal": int((~outside).sum()),
            "valid_mirrored_pairs": int(valid.sum()),
            "prefer_demo_to_idle_in_pairs": int((score(good)[valid] > score(idle)[valid]).sum()),
            "prefer_demo_to_reverse_in_pairs": int((score(good)[valid] > score(wrong)[valid]).sum()),
        },
    }


def main():
    torch.set_num_threads(4)
    previous = json.loads((RUN / "evaluation.json").read_text())
    model, step = load(RUN / "model.pt")
    seed, q, n = previous["seed"], previous["q"], previous["policy"]["episodes"]
    torch.manual_seed(seed)
    batch = data.batch(n, clean=True)
    result = checks(model, batch, q)
    for observed, expected in [
        (result["unchanged"]["action_mse"], previous["probes"]["action_mse"]),
        (result["future_rgb_mse"]["predicted"], previous["probes"]["future_frame_mse"]),
    ]:
        if abs(observed - expected) > 1e-6:
            raise ValueError("Could not reproduce the archived single-step batch")
    report = {
        "scope": "local 2D synthetic policy only",
        "checkpoint_sha256": hashlib.sha256((RUN / "model.pt").read_bytes()).hexdigest(),
        "step": step,
        "torch": str(torch.__version__),
        "seed": seed,
        "q": q,
        "n": n,
        "checks": result,
        "four_row_gradient_norms": gradients(model, batch),
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

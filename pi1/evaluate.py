"""Fixed-noise counterfactuals and closed-loop control on new synthetic scenes."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from . import data
from .train import load


@torch.no_grad()
def probes(model, n, q):
    batch = data.batch(n, clean=True)
    obs, labels = batch["obs"], batch["actions"]
    noise = torch.randn_like(labels)

    def predict(inputs, threshold=q, **kwargs):
        return model.predict(inputs, noise=noise, q=threshold, **kwargs)

    def mse(out):
        return F.mse_loss(out["actions"], labels).item()

    normal = predict(obs)
    blank = predict({**obs, "images": torch.zeros_like(obs["images"])})
    flipped = predict({**obs, "goal": 1 - obs["goal"]})
    with_video = predict(obs, video_frames=2)
    other_xy = data.goal_xy(batch["points"][:, [0, 2]], 1 - obs["goal"], obs["memory"])
    other_actions = ((other_xy - obs["state"]) / 2)[:, None].expand_as(labels)
    _, cache, _ = model.backbone.observe(obs)
    _, good = model.critic(cache, labels)
    _, idle = model.critic(cache, torch.zeros_like(labels))
    return {
        "action_mse": mse(normal),
        "zero_action_mse": labels.square().mean().item(),
        "q0_action_mse": mse(predict(obs, 0.0)),
        "blank_images_mse": mse(blank),
        "reversed_goal_mse_original_target": mse(flipped),
        "reversed_goal_mse_new_target": F.mse_loss(flipped["actions"], other_actions).item(),
        "keypoint_mse": F.mse_loss(normal["points"], batch["points"]).item(),
        "task_accuracy": (normal["task"] == batch["task"]).float().mean().item(),
        "motion_accuracy": (normal["motion"] == batch["motion"]).float().mean().item(),
        "q_good_above_idle_fraction": (((good.softmax(-1) - idle.softmax(-1)) @ model.critic.atoms) > 0)
        .float()
        .mean()
        .item(),
        "with_video_max_action_difference": (with_video["actions"] - normal["actions"]).abs().max().item(),
        "future_frame_mse": F.mse_loss(with_video["video"], batch["future"]).item(),
        "repeat_current_frame_mse": F.mse_loss(
            obs["images"][:, -1, 0:1].expand_as(batch["future"]), batch["future"]
        ).item(),
    }


@torch.no_grad()
def rollout(model, n, q, max_ticks=32, first=None, blank=False, *, include_outcomes=False):
    """Replan from observation, apply one action, update the environment, repeat.

    Simulation clock: 8 action requests per second. The simulator feeds back a
    stage completion event. The policy only observes goal, progress, XY and RGB.
    """
    objects, state, goal = data.scene(n, "cpu")
    if first is not None:
        goal.fill_(first)
    start = state.clone()
    completed = torch.zeros_like(goal)
    past = []
    prev = None
    trace = []
    elapsed = torch.zeros_like(goal)
    changed = torch.zeros_like(goal, dtype=torch.bool)
    for tick in range(max_ticks):
        frame = data.render(objects, state[:, None])
        # Keep the last five 1 Hz snapshots, always append the live observation.
        frames = torch.cat([*past, frame], 1)
        if tick % 8 == 0:
            past = (past + [frame])[-5:]
        if frames.size(1) < 6:
            frames = torch.cat([frames[:, :1].expand(-1, 6 - frames.size(1), -1, -1, -1), frames], dim=1)
        if blank:
            frames = torch.zeros_like(frames)
        phase = completed.clamp(max=1)
        obs = data.observe(frames[:, :, None], state, goal, phase)
        # Refresh immediately on a completion event. Otherwise hold slower outputs.
        task = None if tick % 8 == 0 else prev["task"]
        motion = None if tick % 2 == 0 else prev["motion"]
        prev = model.predict(obs, q=q, task=task, motion=motion, refresh=changed)
        active = completed < 2
        command = prev["actions"][:, 0].clamp(-1, 1)
        state = (state + active[:, None] * 0.5 * command).clamp(-1, 1)
        reached = (state - data.goal_xy(objects, goal, phase)).norm(dim=1) <= 0.18
        changed = active & reached
        completed += changed.long()
        elapsed += active.long()
        if active[0]:
            trace.append(
                dict(
                    tick=tick + 1,
                    task=prev["task"][0].item(),
                    motion=prev["motion"][0].item(),
                    position=state[0].tolist(),
                    completed=completed[0].item(),
                )
            )
        if (completed == 2).all():
            break
    summary = {
        "successes": int((completed == 2).sum()),
        "episodes": n,
        "success_rate": (completed == 2).float().mean().item(),
        "mean_progress": (completed.float() / 2).mean().item(),
        "mean_ticks_including_failures": elapsed.float().mean().item(),
    }
    if include_outcomes:
        summary["failures"] = torch.where(completed != 2)[0].tolist()
    return summary, dict(goal=goal[0].item(), targets=objects[0].tolist(), start=start[0].tolist(), trace=trace)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="runs/gqa/model.pt")
    p.add_argument("--episodes", type=int, default=256)
    p.add_argument("--seed", type=int, default=261216)
    p.add_argument("--q", type=float, default=0.5)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.episodes < 1:
        p.error("episodes must be positive")
    torch.set_num_threads(4)
    model, step = load(args.checkpoint)
    torch.manual_seed(args.seed)
    metrics = probes(model, args.episodes, args.q)
    results = dict(step=step, seed=args.seed, q=args.q, probes=metrics)
    for name, q, blank in (("policy", args.q, False), ("q0", 0.0, False), ("blind", args.q, True)):
        torch.manual_seed(args.seed + 1)
        summary, example = rollout(model, args.episodes, q, blank=blank)
        results[name] = summary
        if name == "policy":
            results["example"] = example
    print(json.dumps({k: v for k, v in results.items() if k != "example"}, indent=2))
    if args.out:
        args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

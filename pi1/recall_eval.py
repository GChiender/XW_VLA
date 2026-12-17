"""Evaluate causal memory from paired sequences and controlled interventions."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .recall import VisualMemory, centre_on_rim
from .recall_data import Scene
from .recall_reach import next_target, reach
from .train import load


def paired_cases(n, seed, shift):
    rng = torch.Generator().manual_seed(seed)
    base = Scene.sample(n, rng, shift=shift)
    scenes = Scene(base.centre.repeat(2, 1), base.path.repeat(2, 1, 1), base.gain.repeat(2))
    first = torch.randint(2, (n,), generator=rng)
    colour = torch.cat([first, 1 - first])
    goal = torch.randint(2, (n,), generator=rng).repeat(2)
    distractor = torch.randint(2, (n,), generator=rng).repeat(2)
    side = (torch.randint(2, (n,), generator=rng) * 2 - 1).repeat(2)
    opening = scenes.clip(colour)
    tail = scenes.clip(distractor, outside=side)
    return scenes, colour, goal, opening, tail


def all_frames(states, expected):
    return (states == expected).all((1, 2))


def paired_correct(correct):
    a, b = correct.chunk(2)
    return int((a & b).sum())


def decisions(bits, goal, expected):
    choice = next_target(bits, goal)
    hit = choice == expected
    return dict(
        correct=int(hit.sum()),
        pairs=paired_correct(hit),
        duplicate=int((choice == 1 - expected).sum()),
        stopped=int((choice == -1).sum()),
    )


@torch.no_grad()
def evaluate_memory(model, n, seed, shift, *, align=False):
    scene, colour, goal, opening, tail = paired_cases(n, seed, shift)
    # Each adjacent clip shares a blank boundary frame. All calls resume at that frame.
    if not torch.equal(tail[:n], tail[n:]) or not torch.equal(opening[:, -1], tail[:, 0]):
        raise RuntimeError("broken paired observations")
    blank = tail[:, -1:].expand(-1, 7, -1, -1, -1)
    tail = torch.cat((tail, blank[:, 1:]), 1)

    def read(frames, bits=None):
        return model.read(centre_on_rim(frames) if align else frames, bits)

    entered = read(opening)
    first = entered[:, -1]
    truth = F.one_hot(colour, 2).bool()
    expected = 1 - colour
    history = read(tail, first)
    memory = history[:, -1]
    erased = read(tail)[:, -1]
    swapped = read(tail, first.roll(n, 0))[:, -1]
    if not torch.equal(erased[:n], erased[n:]):
        raise RuntimeError("identical post-reset rows differ")
    # Both colours deposited. One backs out through the mouth; same reverse
    # motion off to the side must leave the other item and the full box alone.
    second = read(scene.clip(1 - colour), memory)
    full = second[:, -1]
    slip = scene.clip(colour, reverse=True)
    outside = scene.clip(colour, reverse=True, outside=1)
    slip_trace = read(slip, full)
    slipped = slip_trace[:, -1]
    after = read(blank, slipped)
    kept = read(outside, full)
    control = read(outside, torch.ones_like(full))
    previously_full = full.all(1)
    corrected = (after == ~truth[:, None]).all(2).all(1)
    # Wrongly remove the OTHER bit and retain the slipping one. Visible evidence
    # should correct only the latter. A separate probe starts from all bits set.
    wrong = read(slip, truth)[:, -1]
    injected = read(slip, torch.ones_like(full))[:, -1]
    fair = (first == truth).all(1) & (memory == truth).all(1) & previously_full
    # At frame 3 the visible item crosses the lip. Score transient errors too.
    crossing = (torch.arange(6) >= 3)[None, :, None]
    expected_entry = truth[:, None] & crossing
    strict_entry = all_frames(entered, expected_entry)
    strict_wait = strict_entry & all_frames(history, truth[:, None])
    strict_full = strict_wait & all_frames(second, truth[:, None] | crossing)
    strict_slip = strict_full & all_frames(slip_trace, ~expected_entry) & corrected
    result = dict(
        entry_correct_by_frame=(entered == expected_entry).all(2).sum(0).tolist(),
        strict_entry=int(strict_entry.sum()),
        strict_wait=int(strict_wait.sum()),
        strict_full=int(strict_full.sum()),
        strict_through_slip=int(strict_slip.sum()),
        first_failure_rows=torch.where(~strict_slip)[0][:10].tolist(),
        n=2 * n,
        pairs=n,
        opening_bits=int((first == truth).all(1).sum()),
        after_tail_bits=int((memory == truth).all(1).sum()),
        normal=decisions(memory, goal, expected),
        erased=decisions(erased, goal, expected),
        swapped=decisions(swapped, goal, expected),
        swap_flips=int((next_target(swapped, goal) == 1 - next_target(memory, goal)).sum()),
        full_before_slip=int(previously_full.sum()),
        correct_prefix=int(fair.sum()),
        correct_through_slip=int((fair & corrected).sum()),
        false_clear_outside_end=int((previously_full & ~kept[:, -1].all(1)).sum()),
        false_clear_outside_ever=int((previously_full & ~kept.all((1, 2))).sum()),
        injected_full_outside_ever=int((~control.all((1, 2))).sum()),
        injected_full_correction=int((injected == ~truth).all(1).sum()),
        injected_single_clear=int((~wrong.any(1)).sum()),
    )
    return result, dict(normal=memory, erased=erased, swapped=swapped), goal, expected


def scores(policy, bits, goal, expected, seed):
    out = reach(policy, bits, goal, seed=seed)
    reached = out["reached"] == expected
    first = out["first_touch"]
    return dict(
        episodes=len(goal),
        goal_selected=int((out["first_task"] == expected).sum()),
        correct_reach=int(reached.sum()),
        paired_reach=paired_correct(reached),
        correct_first_touch=int((first == expected).sum()),
        wrong_first_touch=int((first == 1 - expected).sum()),
        no_touch=int((first == -1).sum()),
        mean_ticks=out["ticks"].float().mean().item(),
        wrong_first_rows=torch.where(first == 1 - expected)[0].tolist()[:20],
    )


def read_model(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = VisualMemory()
    model.load_state_dict(saved["state"])
    return model.eval(), saved["config"]


def run(folder, n, seed, policy_path, *, align=False):
    paths = sorted(folder.glob("*.pt"))
    if not paths or n < 1:
        raise ValueError("expected memory checkpoints and a positive pair count")
    policy, _ = load(policy_path)
    report = dict(
        seed=seed,
        pairs=n,
        align=align,
        torch=str(torch.__version__),
        policy_sha256=hashlib.sha256(policy_path.read_bytes()).hexdigest(),
        reach_seed=seed + 1,
        models={},
    )
    models = [read_model(path) for path in paths]
    if any(seed % 2**32 == (cfg["seed"] + 1000) % 2**32 for _, cfg in models):
        raise ValueError("evaluation seed overlaps a training data seed")
    # All models use the same scene and priority arrays. Cache identical requests only.
    cache = {}
    for path, (model, cfg) in zip(paths, models):
        summary = dict(config=cfg, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        report["models"][path.stem] = summary
        for name, shift in (("held_out", 0.0), ("shift_2px", 2.0), ("shift_3p5px", 3.5)):
            metrics, conditions, goal, expected = evaluate_memory(model, n, seed, shift, align=align)
            summary[name] = metrics
            metrics["downstream"] = {}
            for kind, bits in conditions.items():
                if name != "held_out" and kind != "normal":
                    continue
                key = tuple(t.numpy().tobytes() for t in (bits, goal, expected))
                if key not in cache:
                    cache[key] = scores(policy, bits, goal, expected, seed + 1)
                metrics["downstream"][kind] = cache[key]
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("runs/recall_wide"))
    p.add_argument("--policy", type=Path, default=Path("runs/gqa/model.pt"))
    p.add_argument("--pairs", type=int, default=256)
    p.add_argument("--seed", type=int, default=26121973)
    p.add_argument("--align", action="store_true", help="recenter on the grey rim in each RGB frame")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    report = run(args.folder, args.pairs, args.seed, args.policy, align=args.align)
    result = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x") as f:
            print(result, file=f)
    else:
        print(result)


if __name__ == "__main__":
    main()

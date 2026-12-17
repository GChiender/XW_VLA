"""Closed-loop toy packing: the first touched colour determines the next RGB event."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .recall import centre_on_rim
from .recall_eval import paired_cases, read_model, paired_correct
from .recall_reach import next_target, reach
from .train import load


def deposit(counts, touch, *, failed):
    drawn = touch.masked_fill(failed, -1)
    landed = F.one_hot(drawn.clamp_min(0), 2) * (drawn >= 0)[:, None]
    return counts + landed, drawn


@torch.no_grad()
def simulate(memory, policy, *, pairs, seed, scenario, ideal=False, shift=0.0, align=False):
    """Three pickup attempts from fresh tables. Only predicted bits select or stop."""
    if scenario not in ("ordinary", "miss_grasp", "slip"):
        raise ValueError("unknown event")
    scene, first, goal, opening, tail = paired_cases(pairs, seed, shift)
    blank = tail[:, -1:].expand(-1, 6, -1, -1, -1)

    def observe(clip, prior=None):
        frames = centre_on_rim(clip) if align else clip
        return memory.read(frames, prior)[:, -1]

    wait = tail[:, -1:].expand(-1, 7, -1, -1, -1)  # shared boundary followed by six blank frames
    bits = observe(wait, observe(tail, observe(opening)))
    # Simulator-only record. Counts are never passed to observe(), reach() or next_target().
    original = F.one_hot(first, 2)
    counts = original.clone()
    triggered = torch.zeros_like(first, dtype=torch.bool)
    attempts = []
    traces = []
    for step in range(3):
        target = next_target(bits, goal)
        active = target >= 0
        if not active.any():
            break
        if ideal:
            touch = target
        else:
            touch = reach(policy, bits, goal, seed=seed + 1 + step, first_contact_only=True)["first_touch"]
        failed = (touch >= 0) & (scenario == "miss_grasp" and step == 0)
        counts, drawn = deposit(counts, touch, failed=failed)
        moved = scene.clip(drawn.clamp_min(0))
        # With a failed grasp the box camera sees no new object.
        new_bits = observe(torch.where((drawn >= 0)[:, None, None, None, None], moved, blank), bits)
        # One disturbance after the first successful deposit. The original piece falls out.
        fallen = (drawn >= 0) & ~triggered & (scenario == "slip")
        if scenario == "slip":
            counts = counts - original * fallen[:, None]
            reverse = scene.clip(first, reverse=True)
            new_bits = observe(torch.where(fallen[:, None, None, None, None], reverse, blank), new_bits)
        bits = torch.where(active[:, None], observe(wait, new_bits), bits)
        triggered |= fallen | failed
        attempts.append(
            dict(
                active=int(active.sum()),
                wrong_touch=int(((touch >= 0) & (touch != target)).sum()),
                no_touch=int((active & (touch < 0)).sum()),
                failed_grasp=int(failed.sum()),
                fallen=int(fallen.sum()),
                stop_after=int(bits.all(1).sum()),
            )
        )
        traces.append(dict(target=target, touch=touch, drawn=drawn, fallen=fallen, counts=counts, bits=bits))
    stop = bits.all(1)
    exact = (counts == 1).all(1)
    ok = stop & exact
    failed_rows = torch.where(~ok)[0][:4].tolist()
    examples = {
        i: [{k: t[i].tolist() for k, t in row.items()} for row in traces]
        for i in sorted({0, pairs, *failed_rows})
    }
    return dict(
        episodes=len(first),
        success=int(ok.sum()),
        pairs_both=int(paired_correct(ok)),
        triggered=int(triggered.sum()),
        recovered=int((triggered & ok).sum()),
        stopped_incomplete=int((stop & (counts == 0).any(1)).sum()),
        duplicate=int((counts > 1).any(1).sum()),
        not_stopped=int((~stop).sum()),
        attempts=attempts,
        examples=examples,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory", type=Path, default=Path("runs/recall_wide/31_motion.pt"))
    parser.add_argument("--policy", type=Path, default=Path("runs/gqa/model.pt"))
    parser.add_argument("--seed", type=int, default=26121973)
    parser.add_argument("--pairs", type=int, default=256)
    parser.add_argument("--align", action="store_true")
    parser.add_argument("--shift", type=float, default=0.0)
    args = parser.parse_args()
    torch.set_num_threads(2)
    memory, config = read_model(args.memory)
    if args.pairs < 1 or args.seed % 2**32 == (config["seed"] + 1000) % 2**32:
        parser.error("need a positive pair count and a seed independent of training")
    policy, _ = load(args.policy)
    report = dict(
        seed=args.seed,
        pairs=args.pairs,
        align=args.align,
        shift=args.shift,
        memory_sha256=hashlib.sha256(args.memory.read_bytes()).hexdigest(),
        policy_sha256=hashlib.sha256(args.policy.read_bytes()).hexdigest(),
    )
    for mode in ("first_touch", "ideal_touch"):
        report[mode] = {
            event: simulate(
                memory,
                policy,
                pairs=args.pairs,
                seed=args.seed,
                scenario=event,
                ideal=mode == "ideal_touch",
                shift=args.shift,
                align=args.align,
            )
            for event in ("ordinary", "miss_grasp", "slip")
        }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

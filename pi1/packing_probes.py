"""Independent event-stream and held-item interventions for the synthetic task."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .evaluate_packing import summarize
from .inventory import Inventory
from .packing import Method, simulate
from .recall import centre_on_rim
from .recall_eval import paired_cases, read_model
from .train import load


def count_probe(memory, *, pairs, seed, shift=0.0, align=False):
    """Test exactly one pause, two entries, an outside pass and a single exit."""
    _, colour, _, entry, other = paired_cases(pairs, seed, shift)
    unit = F.one_hot(colour, 2)
    waiting = entry[:, 2:3].expand(-1, 17, -1, -1, -1)
    clips = [entry[:, :3], waiting, entry[:, 3:], other, entry, entry.flip(1)]
    if align:
        clips = [centre_on_rim(clip) for clip in clips]
    # Counts are for the instant *after* each frame, including repeated boundary frames.
    expected = unit[:, None] * torch.tensor([0] * 20 + [1] * 12 + [2] * 6 + [1] * 3)[None, :, None]
    report = {}
    for mode in ("binary", "raw", "confirmed"):
        reader = Inventory(memory, pairs * 2, mode)
        history = torch.cat([reader.read(clip) for clip in clips], 1)
        matched = (history == expected).all(-1)
        changed = (history[:, 1:] != history[:, :-1]).any(-1)
        report[mode] = dict(
            first=int(matched[:, 22].sum()),
            second=int(matched[:, 34].sum()),
            after_exit=int(matched[:, -1].sum()),
            every_frame=int(matched.all(1).sum()),
            stationary_changes=int(changed[:, 2:19].any(1).sum()),
            outside_changes=int(changed[:, 22:28].any(1).sum()),
            conflicts=int(reader.conflict.sum()),
            rejected_updates=int(reader.rejected.sum()),
        )
    return report


def hand_probe(memory, policy, *, pairs, seed):
    """Replay the first attempt from the same observation, noise and physical contact."""
    reference = None
    report = {}
    for view in ("normal", "hidden", "swapped"):
        trial = simulate(
            memory, policy, Method(verify=True), pairs=pairs, seed=seed, hand_view=view, budget=1
        )
        row = trial[1][0]
        if reference is None:
            reference = row
        for key in ("target", "touched", "item", "ticks"):
            if not torch.equal(reference[key], row[key]):
                raise RuntimeError(f"pre-verification mismatch: {key}")
        report[view] = summarize(trial)["attempts"][0]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory", type=Path, default=Path("runs/recall_wide/31_motion.pt"))
    parser.add_argument("--policy", type=Path, default=Path("runs/gqa/model.pt"))
    parser.add_argument("--pairs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=872113)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    memory, cfg = read_model(args.memory)
    if args.pairs < 1 or not 0 <= args.seed < 2**32 - 1 or args.seed == (cfg["seed"] + 1000) % 2**32:
        parser.error("need a positive pair count and a fresh CPU seed")
    policy, _ = load(args.policy)
    kw = dict(pairs=args.pairs, seed=args.seed)
    report = dict(
        **kw,
        torch=str(torch.__version__),
        memory_hash=sha256(args.memory.read_bytes()).hexdigest(),
        policy_hash=sha256(args.policy.read_bytes()).hexdigest(),
        episodes=args.pairs * 2,
        ordinary=count_probe(memory, **kw),
        shifted=count_probe(memory, **kw, shift=3.5),
        aligned=count_probe(memory, **kw, shift=3.5, align=True),
        hand_view=hand_probe(memory, policy, **kw),
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

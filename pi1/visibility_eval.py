"""Matched visibility counterfactuals and optional three-attempt closed loops."""

import argparse
from copy import deepcopy
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import torch

from .evaluate_packing import summarize
from .inventory import Inventory, choose
from .packing import Method, simulate
from .recall_eval import paired_cases, read_model
from .train import load
from .visibility import GapInventory, obscure


READERS = {
    "adjacent": Inventory,
    "carry": partial(GapInventory, strategy="carry"),
    "black": GapInventory,
}


def _decision(reader, priority, colour):
    quota = torch.ones_like(reader.counts)
    op, target = choose(reader.counts, quota, priority)
    correct = ((op == 1) & (target == colour)) if colour is not None else op == 0
    actual = quota.clone()
    if colour is not None:
        actual.scatter_(1, colour[:, None], 0)
    exact = (reader.counts == actual).all(1)
    decided = ~reader.blocked
    return dict(
        memory_exact=int(exact.sum()),
        exact_unresolved=int((exact & ~decided).sum()),
        correct=int((correct & decided).sum()),
        wrong=int((~correct & decided).sum()),
        unresolved=int(reader.blocked.sum()),
        stopped=int(((op == 0) & decided).sum()),
        requested=int(((op == 1) & decided).sum()),
        conflict=int(reader.conflict.sum()),
    )


def paired_views(fall, hidden):
    """Return a matching non-crossing clip and the sides still visible."""
    before = bool({1, 2}.difference(hidden))
    after = bool({3, 4}.difference(hidden))
    if before:
        return fall[:, [0, 1, 2, 2, 1, 5]], ("both" if after else "one")
    if after:
        return fall[:, [0, 4, 3, 3, 4, 5]], "one"
    return fall[:, :1].expand_as(fall), "none"


@torch.no_grad()
def probe_matrix(memory, *, pairs, seed):
    """For each mask compare a departure to a same-side retreat or an empty view.

    Reuse exactly the same prefix and controller snapshot. All options see a
    stream of the same duration. No mask or event identity enters the reader.
    """
    scene, colour, goal, opening, _ = paired_cases(pairs, seed, 0)
    prefix = torch.cat((opening, scene.clip(1 - colour)[:, 1:]), 1)
    snapshots = {name: factory(memory, len(prefix)) for name, factory in READERS.items()}
    for reader in snapshots.values():
        reader.read(prefix)
        if reader.blocked.any() or not (reader.counts == 1).all():
            raise RuntimeError("fixed prefix did not establish one item of each colour")

    def read(view, expected):
        stats = {}
        for name, snapshot in snapshots.items():
            reader = deepcopy(snapshot)
            reader.read(view[:, 1:])
            stats[name] = _decision(reader, goal, expected)
        return stats

    def matched(a, b):
        return int((a == b).flatten(1).all(1).sum())

    fall = opening.flip(1)
    cases = {}
    for code in range(16):
        hidden = tuple(i + 1 for i in range(4) if code & (1 << i))
        alternate, group = paired_views(fall, hidden)
        cameras = {}
        for camera in ("black", "object", "hold"):
            a = obscure(fall, camera, hidden)
            b = obscure(alternate, camera, hidden)
            same = matched(a, b)
            if same != (0 if group == "both" else len(a)):
                raise RuntimeError("unmatched observation intervention")
            positive = read(a, colour)
            negative = read(b, None)
            cameras[camera] = dict(
                matched_rgb=same,
                readers={k: dict(slip=positive[k], no_slip=negative[k]) for k in READERS},
            )
        key = "".join(map(str, hidden)) or "clear"
        cases[key] = dict(support=group, camera=cameras)

    # The matching endpoint colours may come from different objects. Neither crosses.
    substitute = fall[:, :1].expand_as(fall).clone()
    substitute[:, 1], substitute[:, 4] = fall[:, 1], fall[:, 4]
    seen = obscure(substitute, "black", (2, 3))
    switch = dict(matched_rgb=matched(seen, obscure(fall, "black", (2, 3))), readers=read(seen, None))
    # Even with no interference a shared blank boundary can join two distinct pieces.
    consecutive = torch.cat((opening, opening[:, 1:]), 1)
    duplicates = {}
    for name, factory in READERS.items():
        reader = factory(memory, len(prefix))
        reader.read(consecutive)
        right = (reader.counts.gather(1, colour[:, None]) == 2).squeeze(1)
        duplicates[name] = int((right & (reader.counts.sum(1) == 2) & ~reader.blocked).sum())
    return dict(masks=cases, switch=switch, double_exact=duplicates)


CONDITIONS = {
    "clear": ("black", (), False),
    "black_23": ("black", (2, 3), False),
    "black_23_repeat": ("black", (2, 3), True),
    "object_23": ("object", (2, 3), False),
    "hold_23": ("hold", (2, 3), False),
    "black_1234": ("black", (1, 2, 3, 4), False),
    "object_1234": ("object", (1, 2, 3, 4), False),
}


def feedback(memory, policy, *, pairs, seed):
    results = {}
    for name, (mode, mask, repeat) in CONDITIONS.items():

        def camera(clip, step):
            return obscure(clip, mode, mask) if step == 0 or repeat else clip

        conditions = {}
        for case in ("ordinary", "slip"):
            readers = {}
            baseline = None
            for key, factory in READERS.items():
                trial = simulate(
                    memory,
                    policy,
                    Method(precheck="detour"),
                    pairs=pairs,
                    seed=seed,
                    scenario=case,
                    inventory=factory,
                    post_camera=camera,
                )
                if baseline is None:
                    baseline = trial[2]["success"]
                readers[key] = summarize(trial, baseline)
            conditions[case] = readers
        results[name] = conditions
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("matrix", "feedback"))
    parser.add_argument("--memory", type=Path, default=Path("runs/recall_wide/31_motion.pt"))
    parser.add_argument("--policy", type=Path, default=Path("runs/gqa/model.pt"))
    parser.add_argument("--pairs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=3347519)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    memory, cfg = read_model(args.memory)
    if args.pairs < 1 or not 0 <= args.seed <= 2**32 - 4 or args.seed == (cfg["seed"] + 1000) % 2**32:
        parser.error("need a positive pair count and a fresh CPU seed")
    kw = dict(pairs=args.pairs, seed=args.seed)
    report = dict(
        **kw,
        torch=str(torch.__version__),
        memory_hash=sha256(args.memory.read_bytes()).hexdigest(),
        episodes=2 * args.pairs,
        experiment=args.experiment,
    )
    if args.experiment == "matrix":
        report.update(probe_matrix(memory, **kw))
    else:
        policy, _ = load(args.policy)
        report.update(
            policy_hash=sha256(args.policy.read_bytes()).hexdigest(),
            reference="adjacent",
            precheck="detour",
            verify=False,
            max_attempts=3,
            max_ticks_per_attempt=24,
            cases=feedback(memory, policy, **kw),
        )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

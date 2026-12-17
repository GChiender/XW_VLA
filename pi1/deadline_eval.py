"""Arrival delay without extending the existing six idle frames before each decision."""

import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import torch

from .multiview import StereoInventory
from .packing import Method, WAIT_TICKS, simulate
from .recall_eval import read_model
from .train import load
from .view_eval import score
from .view_rig import render_exit


def delayed(scene, colour, visible, active, step, *, delay):
    view = render_exit(scene, colour, visible, active, step, condition="front_hidden")
    view.arrival[active, :, 1] += torch.as_tensor(delay)
    return view


def run(seed, pairs, memory_path, policy_path):
    memory, cfg = read_model(memory_path)
    if pairs < 1 or not 0 <= seed <= 2**32 - 4 or seed == (cfg["seed"] + 1000) % 2**32:
        raise ValueError("expected a fresh seed and positive pair count")
    policy, _ = load(policy_path)
    settings = {
        "fixed": dict(grace=2),
        "decision": dict(grace="decision"),
        "guard": dict(grace="decision", guard_missing=True),
    }
    report = dict(
        seed=seed,
        pairs=pairs,
        torch=str(torch.__version__),
        memory_hash=sha256(memory_path.read_bytes()).hexdigest(),
        policy_hash=sha256(policy_path.read_bytes()).hexdigest(),
        settings=settings,
        wait_ticks=WAIT_TICKS,
        decision=5 + WAIT_TICKS,
        precheck="detour",
        cases={},
    )
    for scenario in ("ordinary", "slip"):
        results = report["cases"][scenario] = {}
        for lag in (2, 3, 6, 8, 9, [0, 7, 9, 0, 1, 0]):
            condition = str(lag) if isinstance(lag, int) else "reordered"
            group = results[condition] = dict(delay=lag)
            baseline = None
            for method, options in settings.items():
                result = simulate(
                    memory,
                    policy,
                    Method(precheck="detour"),
                    pairs=pairs,
                    seed=seed,
                    scenario=scenario,
                    inventory=partial(StereoInventory, **options),
                    exit_camera=partial(delayed, delay=lag),
                )
                if baseline is None:
                    baseline = result[2]["success"]
                group[method] = score(result, baseline)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7020319)
    parser.add_argument("--pairs", type=int, default=256)
    parser.add_argument("--memory", type=Path, default=Path("runs/recall_wide/31_motion.pt"))
    parser.add_argument("--policy", type=Path, default=Path("runs/gqa/model.pt"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    print(
        json.dumps(
            run(args.seed, args.pairs, args.memory, args.policy), separators=(",", ":"), allow_nan=False
        )
    )


if __name__ == "__main__":
    main()

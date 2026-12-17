"""Same paired closed loops and reach budget with two post-action exit views."""

import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import torch

from .evaluate_packing import summarize
from .recall_eval import read_model
from .train import load

from .multiview import StereoInventory
from .packing import Method, simulate
from .view_rig import render_exit


def trial(memory, policy, *, scenario, condition, fusion, grace=2, **kwargs):
    return simulate(
        memory,
        policy,
        Method(precheck="detour"),
        scenario=scenario,
        inventory=partial(StereoInventory, fusion=fusion, grace=grace),
        exit_camera=partial(render_exit, condition=condition),
        **kwargs,
    )


def score(result, baseline=None):
    """Audit actual signed votes before the inventory clamp, including attempts after a retry."""
    start, attempts, _ = result
    out = summarize(result, baseline)
    original = start["actual"]
    departures = torch.stack([a["slipped"] for a in attempts])
    exit_updates = torch.stack([a["exit_delta"] for a in attempts])
    debits = -exit_updates.clamp_max(0).sum(2)
    increases = (exit_updates > 0).any((2, 3))
    once = departures & ~increases & (debits == original).all(2)
    twice = departures & ~increases & (debits == 2 * original).all(2)
    missed = departures & ~increases & (debits == 0).all(2)
    false = ~departures & (exit_updates < 0).any((2, 3))
    votes = torch.stack([a["exit_votes"] for a in attempts])
    witnesses = (votes < 0).any((2, 4))
    active = torch.stack([a["operation"] != 0 for a in attempts])
    lost = torch.stack([~a["exit_on_time"] for a in attempts])
    out.update(
        departures=int(departures.sum()),
        once=int(once.sum()),
        twice=int(twice.sum()),
        missed=int(missed.sum()),
        other=int((departures & ~(once | twice | missed)).sum()),
        phantom=int((false & active).sum()),
        votes_per_departure=[int(((witnesses.sum(2) == i) & departures).sum()) for i in range(3)],
        unavailable_packets=int((lost & active[..., None, None]).sum()),
        slip_recovered=int((departures.any(0) & result[2]["success"]).sum()),
    )
    return out


# Names designate which sensor observations reach the counter, never a change to the world.
BASIC = ("front", "side", "fuse")
SINGLE = ("front", "fuse")
FIVE = ("front", "side", "add", "fuse", "agree")
SUITES = {
    "main": {
        "slip": {
            "clear": FIVE,
            "front_hidden": FIVE,
            "side_hidden": BASIC,
            "mixed": FIVE,
            "hidden": BASIC,
            "copy_hidden": SINGLE,
            "copy_clear": ("front", "add", "fuse", "agree"),
        },
        "ordinary": {
            "clear": SINGLE,
            "front_hidden": SINGLE,
            "hidden": SINGLE,
            "outside": SINGLE,
            "retreat": SINGLE,
        },
        "duplicate": {"clear": SINGLE},
        "miss_grasp": {"clear": SINGLE},
        "miss_return": {"clear": SINGLE},
        "quota": {"clear": SINGLE},
    },
    "faults": {
        "slip": {
            "front_offline": SINGLE,
            "front_black": SINGLE,
            "blackout": SINGLE,
            "split": SINGLE,
            "delay1": SINGLE,
            "delay2": SINGLE,
            "delay3": SINGLE,
            "late_clear": ("front", "add", "fuse"),
            "skew": BASIC,
            "frozen": SINGLE,
            "front_turn": BASIC,
            "side_turn": BASIC,
            "wrong_colour": BASIC,
        },
        "ordinary": {
            "front_turn": BASIC,
            "side_turn": BASIC,
            "false_side": ("front", "side", "fuse", "agree"),
            "false_front": ("front", "side", "fuse", "agree"),
            "blackout": SINGLE,
            "split": SINGLE,
        },
    },
    "retry": {"slip": {"front_hidden": SINGLE, "hidden": SINGLE}},
    "repeat": {"slip": {"clear": SINGLE, "mixed": BASIC, "hidden": SINGLE}, "ordinary": {"clear": SINGLE}},
}


def run(args):
    if args.pairs < 1 or not 0 <= args.seed <= 2**32 - 4:
        raise ValueError("positive pairs and valid CPU seed required")
    memory, config = read_model(args.memory)
    if args.seed == (config["seed"] + 1000) % 2**32:
        raise ValueError("evaluation would reuse training generator")
    policy, _ = load(args.policy)
    output = dict(
        seed=args.seed,
        pairs=args.pairs,
        suite=args.suite,
        memory_hash=sha256(args.memory.read_bytes()).hexdigest(),
        policy_hash=sha256(args.policy.read_bytes()).hexdigest(),
        torch=str(torch.__version__),
        max_attempts=3,
        max_ticks_per_attempt=24,
        grace=2,
        precheck="detour",
        cases={},
        traces={},
    )
    for scenario, conditions in SUITES[args.suite].items():
        cases = output["cases"][scenario] = {}
        for condition, modes in conditions.items():
            records = cases[condition] = {}
            baseline = None
            for fusion in modes:
                result = trial(
                    memory,
                    policy,
                    pairs=args.pairs,
                    seed=args.seed,
                    scenario=scenario,
                    condition=condition,
                    fusion=fusion,
                )
                if fusion == "front":
                    baseline = result[-1]["success"]
                records[fusion] = score(result, baseline)
                if args.suite == "retry" or (
                    scenario in ("ordinary", "slip") and fusion in ("fuse", "add", "agree")
                ):
                    key = f"{scenario}/{condition}/{fusion}"
                    initial, attempts, _ = result
                    indices = [0, args.pairs]
                    if args.suite == "retry" and args.pairs * 2 > 405:
                        indices.append(405)
                    output["traces"][key] = {
                        i: [
                            {k: v[i].tolist() for k, v in row.items()}
                            for row in [initial, *attempts]
                            if "operation" not in row or row["operation"][i] != 0
                        ]
                        for i in indices
                    }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES, default="main")
    parser.add_argument("--seed", type=int, default=7020319)
    parser.add_argument("--pairs", type=int, default=256)
    parser.add_argument("--memory", type=Path, default=Path("runs/recall_wide/31_motion.pt"))
    parser.add_argument("--policy", type=Path, default=Path("runs/gqa/model.pt"))
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(run(parser.parse_args()), separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()

"""Paired offline ablations. No training or robot control."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import torch

from .packing import SCENARIOS, Method, simulate
from .recall_eval import paired_correct, read_model
from .train import load


METHODS = {
    "binary": Method("binary", False),
    "count_only": Method(repair=False),
    "raw_return": Method("raw"),
    "return": Method(),
    "wait": Method(precheck="wait"),
    "verify": Method(verify=True),
    "detour": Method(precheck="detour"),
    "combined": Method(precheck="detour", verify=True),
    "peak": Method(precheck="peak"),
}


def summarize(trial, reference=None):
    start, trace, score = trial
    win = score["success"]
    n = len(win)
    detail = {k: int(v.sum()) for k, v in score.items()}
    detail.update(pairs_both=paired_correct(win), episodes=n)
    if reference is not None:
        detail.update(fixed=int((win & ~reference).sum()), lost=int((~win & reference).sum()))
    steps = []
    for row in trace:
        attempted = row["operation"] != 0
        item = row["item"] >= 0
        wrong = item & (row["item"] != row["target"])
        returns = row["operation"] == -1
        steps.append(
            dict(
                active=int(attempted.sum()),
                ticks=int(row["ticks"].sum()),
                held_ticks=int(row["held_ticks"].sum()),
                rerouted_ticks=int(row["rerouted_ticks"].sum()),
                no_touch=int((attempted & (row["touched"] < 0)).sum()),
                wrong_touch=int(((row["touched"] >= 0) & (row["touched"] != row["target"])).sum()),
                return_commands=int(returns.sum()),
                returns_executed=int((returns & (row["drawn"] >= 0)).sum()),
                wrong_item=int(wrong.sum()),
                wrong_passed=int((wrong & row["approved"]).sum()),
                right_item=int((item & ~wrong).sum()),
                right_refused=int((item & ~wrong & ~row["approved"]).sum()),
                failed=int(row["failed"].sum()),
                slipped=int(row["slipped"].sum()),
            )
        )
    detail["attempts"] = steps
    for key in (
        "active",
        "ticks",
        "held_ticks",
        "rerouted_ticks",
        "no_touch",
        "wrong_touch",
        "return_commands",
        "returns_executed",
        "wrong_item",
        "wrong_passed",
        "right_item",
        "right_refused",
    ):
        detail[key] = sum(s[key] for s in steps)
    # Keep all failure indices, irrespective of whether we display an example.
    detail["failures"] = torch.where(~win)[0].tolist()
    return detail


def examples(trial, indices):
    start, trace, _ = trial

    def row(data, i):
        return {k: t[i].tolist() for k, t in data.items()}

    return {
        str(i): dict(initial=row(start, i), trace=[row(t, i) for t in trace if t["operation"][i] != 0])
        for i in indices
        if i < len(start["priority"])
    }


def run(args):
    if args.pairs < 1 or not 0 <= args.seed <= 2**32 - 4:
        raise ValueError("positive pair count and a valid CPU seed required")
    memory, config = read_model(args.memory)
    policy, _ = load(args.policy)
    if args.seed % 2**32 == (config["seed"] + 1000) % 2**32:
        raise ValueError("evaluation would reuse training generator")
    report = dict(
        seed=args.seed,
        pairs=args.pairs,
        shift=args.shift,
        align=args.align,
        max_attempts=3,
        max_ticks_per_attempt=24,
        memory_hash=sha256(args.memory.read_bytes()).hexdigest(),
        policy_hash=sha256(args.policy.read_bytes()).hexdigest(),
        torch=str(torch.__version__),
        methods={k: asdict(METHODS[k]) for k in args.methods},
        cases={},
        examples={},
    )
    for scenario in args.scenarios:
        results = {}
        baseline = None
        for name in args.methods:
            trial = simulate(
                memory,
                policy,
                METHODS[name],
                pairs=args.pairs,
                seed=args.seed,
                scenario=scenario,
                shift=args.shift,
                align=args.align,
            )
            if baseline is None:
                baseline = trial[-1]["success"]
            summary = summarize(trial, baseline)
            results[name] = summary
            if name in ("binary", "count_only", "return", "combined") and scenario in (
                "ordinary",
                "slip",
                "miss_return",
            ):
                idx = sorted(set([12, *summary["failures"][:1]]))
                report["examples"][scenario + "_" + name] = examples(trial, idx)
        report["cases"][scenario] = results
    report["reference"] = args.methods[0]
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--memory", type=Path, default=Path("runs/recall_wide/31_motion.pt"))
    p.add_argument("--policy", type=Path, default=Path("runs/gqa/model.pt"))
    p.add_argument("--seed", type=int, default=26121973)
    p.add_argument("--pairs", type=int, default=256)
    p.add_argument("--shift", type=float, default=0.0)
    p.add_argument("--align", action="store_true")
    # Preserve the original eight-method protocol unless peak is explicitly requested.
    p.add_argument("--methods", nargs="+", choices=list(METHODS), default=[k for k in METHODS if k != "peak"])
    p.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    result = json.dumps(run(args), indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x") as f:
            print(result, file=f)
    else:
        print(result)


if __name__ == "__main__":
    main()

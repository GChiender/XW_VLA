"""Test one asymmetric miss online with independent hidden contact flags."""

import argparse
import json
from pathlib import Path
import platform
import time

import torch
import warp as wp

from evidence.fold_data import TASK, SOURCES, episodes, source
from evidence.fold_loop import SCENES, record
from evidence.fold_policy import Client
from pi1.fold_probe import FirstMiss, Probe, MIN_EXTRA, TEST_OFFSET, MODES
from pi1.fold_env import rollout
from pi1.fold_reach import AdaptedReach


def adapter(mode):
    if mode == "skip":
        return AdaptedReach("servo", "branch")
    return Probe(mode)


def run(initial, worker, group, case, dest):
    layout, mode, miss = case.split(".")
    spec = SCENES[layout]
    batch = group["batch"]
    seeds = [group["noise"] + 1000 * i for i in range(batch)]
    sim = FirstMiss(batch, miss=miss, seed=group["seed"], device="cuda:0", **spec)
    # The policy and controller have no scene pointer or failure-mode field.
    ctl = adapter(mode)
    start = initial.repeat(batch, 1).cuda()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    trace = rollout(
        sim,
        start,
        worker,
        TASK,
        seeds=seeds,
        cycles=group["cycles"],
        stride=group["stride"],
        mode="live",
        side=group["side"],
        adapter=ctl,
        body_mode="live",
    )
    cfg = dict(
        kind="servo",
        refinement="branch",
        mode="live",
        body_mode="live",
        instruction=TASK,
        sensor="wrist",
        mount=None,
        scene=spec,
        shift=0.0,
        noise=seeds,
        probe=mode,
        miss=miss,
        minimum=MIN_EXTRA,
        offset=list(TEST_OFFSET),
        python=platform.python_version(),
        torch=str(torch.__version__),
        warp=wp.__version__,
        simulation_peak_bytes=torch.cuda.max_memory_allocated(),
        model=worker.meta,
        device=torch.cuda.get_device_name(),
        sources={k: v["revision"] for k, v in SOURCES.items()},
        seconds=time.perf_counter() - begin,
        **{k: group[k] for k in ("seed", "side", "stride", "batch", "cycles")},
    )
    trace["suppressed"] = sim.suppressed.cpu().numpy()
    record(dest, trace, sim, cfg)


def validate(plan):
    fields = ("name", "seed", "noise")
    if len(plan) != 2 or any(len({g[k] for g in plan}) != 2 for k in fields):
        raise ValueError("two independent paired groups required")
    cases = {f"large.{mode}.{fault}" for mode in ("skip", *MODES) for fault in ("none", "left", "right")}
    for g in plan:
        if not g["name"].isalnum() or (g["batch"], g["cycles"], g["stride"], g["side"]) != (16, 26, 25, 240):
            raise ValueError("invalid group clock")
        if len(g["cases"]) != len(cases) or set(g["cases"]) != cases:
            raise ValueError("incomplete conditions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    validate(plan)
    if "RTX 4090" not in torch.cuda.get_device_name(0):
        raise ValueError("wrong device")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    q0 = episodes(source(args.root, "data"))[0][0][0]
    with Client(args.root) as policy:
        for group in plan:
            for case in group["cases"]:
                run(q0, policy, group, case, args.out / group["name"] / case)

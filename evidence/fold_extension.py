"""Paired transfer experiments after the frozen main study. Never overwrites runs."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import platform
import time

import torch
import warp as wp

from evidence.fold_data import TASK, source, episodes, SOURCES
from evidence.fold_loop import record, SCENES, Hold
from evidence.fold_policy import Client
from pi1.cloth4090 import LiveCloth
from pi1.fold_env import rollout
from pi1.fold_reach import Reach, AdaptedReach


def controller(kind, version, mode):
    if kind == "pi05" and version == "base" and mode == "live":
        return None
    if kind == "hold":
        kind = "servo"
    if kind not in ("servo", "clock") or mode not in ("live", "frozen"):
        raise ValueError("invalid trial type or feedback")
    if version == "base":
        from pi1.fold_servo import Assist, Clocked

        cls = {"servo": Assist, "clock": Clocked}[kind]
        return cls(sensor="wrist", freeze=mode == "frozen")
    if version == "project":
        return Reach(kind, freeze=mode == "frozen")
    if version in ("forecast", "envelope", "combined", "branch"):
        return AdaptedReach(kind, version, freeze=mode == "frozen")
    raise ValueError("unknown control version")


def trial(q0, policy, group, case, out):
    layout, kind, version, mode, helper, shift = case.split(".")
    spec = SCENES[layout]
    batch, cycles = group["batch"], group["cycles"]
    seed = group["seed"]
    seeds = [group["noise"] + i * 1000 for i in range(batch)]
    shift = int(shift) / 1000.0
    scene = LiveCloth(batch, seed=seed, device="cuda:0", **spec)
    adapter = controller(kind, version, helper)
    if kind in ("clock", "hold"):
        policy = Hold()
    initial = q0.repeat(batch, 1).cuda()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    t = rollout(
        scene,
        initial,
        policy,
        TASK,
        seeds=seeds,
        cycles=cycles,
        stride=25,
        mode=mode,
        shift=shift,
        side=240,
        adapter=adapter,
        body_mode=helper,
    )
    info = dict(
        kind=kind,
        refinement=version,
        scene=spec,
        sensor="wrist" if adapter is not None else None,
        mount=None,
        seed=seed,
        noise=seeds,
        mode=mode,
        body_mode=helper,
        instruction=TASK if mode != "blank" else "",
        shift=shift,
        side=240,
        batch=batch,
        cycles=cycles,
        stride=25,
        seconds=time.perf_counter() - start,
        python=platform.python_version(),
        torch=str(torch.__version__),
        warp=wp.__version__,
        simulation_peak_bytes=torch.cuda.max_memory_allocated(),
        model=policy.meta,
        sources={k: v["revision"] for k, v in SOURCES.items()},
        device=torch.cuda.get_device_name(),
    )
    record(out, t, scene, info)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    plan = json.loads(args.plan.read_text())
    if not plan or any(not g["cases"] for g in plan):
        raise ValueError("empty plan")
    for group in plan:
        for key in [group["name"], *group["cases"]]:
            if not key or ".." in key or Path(key).name != key:
                raise ValueError("unexpected case name")
    args.out.mkdir(parents=True, exist_ok=False)
    if "RTX 4090" not in torch.cuda.get_device_name(0):
        raise ValueError("wrong device")
    torch.backends.cuda.matmul.allow_tf32 = False
    need = any(c.split(".")[1] not in ("clock", "hold") for g in plan for c in g["cases"])
    q0 = episodes(source(args.root, "data"))[0][0][0]
    with Client(args.root) if need else nullcontext(Hold()) as model:
        for group in plan:
            for case in group["cases"]:
                trial(q0, model, group, case, args.out / group["name"] / case)


if __name__ == "__main__":
    main()

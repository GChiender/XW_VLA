"""Run frozen PI05 on observations from the incremental GPU cloth solver."""

import argparse
from contextlib import nullcontext
from functools import partial
import json
import time
import platform
import warp as wp
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from evidence.fold_data import TASK, source, episodes, SOURCES
from evidence.fold_policy import Client
from pi1.fold_arm import FoldArm
from pi1.fold_camera import wrist
from pi1.cloth4090 import LiveCloth
from pi1.fold_env import Session, fold_scores, rollout


MATCHED = dict(width=0.34, length=0.22, center=(-0.006, 0.112), angle=0.066)
SCENES = {
    "flat": dict(**MATCHED, spread=0.0),
    "near": dict(**MATCHED, spread=0.2),
    "vary": dict(**MATCHED, spread=1.0),
    "large": dict(width=0.36, length=0.48, center=(0.0, 0.0), spread=1.0, angle=0.0),
}


class Hold:
    """Diagnostic input: withhold learned actions entirely."""

    meta = dict(type="hold", weights=0)

    def predict(self, state, rgb, tasks, seeds):
        return dict(
            actions=np.repeat(state[:, None], 50, axis=1),
            ms=0.0,
            peak_bytes=0,
            tokens=np.empty((len(state), 0), np.int64),
        )


def record(out, trace, scene, config):
    rows = fold_scores(trace, scene.width, scene.length)
    out.mkdir(parents=True, exist_ok=False)
    log = out / "trace.npz"
    np.savez_compressed(log, **trace)
    report = dict(config=config, rows=rows, sha256=sha256(log.read_bytes()).hexdigest())
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(
        out.name,
        len(rows),
        "both / released / screen:",
        *[sum(r[k] for r in rows) for k in ("both", "released", "screen")],
        "gap mm",
        round(np.mean([r["pair_mm"] for r in rows]), 2),
        flush=True,
    )
    return report


def demonstration(records, out):
    arm = FoldArm()
    length = max(len(s) for s, _, _ in records)
    scene = LiveCloth(len(records), seed=4031, device="cuda:0", **SCENES["flat"])
    q = torch.stack([torch.cat([s, s[-1:].expand(length - len(s), -1)]) for s, _, _ in records]).cuda()
    run = Session(scene, q[:, 0].clamp(*arm.bounds(q)))
    run.apply(q[:, 1:])
    trace = run.finish()
    trace.update(
        raw=q.cpu().numpy(),
        friction=scene.friction.cpu().numpy(),
        count=np.array([len(s) for s, _, _ in records]),
    )
    return record(
        out,
        trace,
        scene,
        dict(kind="demo", seed=4031, scene=SCENES["flat"], note="hold shorter recordings to longest"),
    )


def trial(args, policy, q0, case, out):
    # Each case is an independent run with matching batch order, seed and noise.
    layout, mode, amount, *assist = case.split(".")
    shift = int(amount) / 1000
    spec = SCENES[layout]
    env = LiveCloth(args.batch, seed=args.seed, device="cuda:0", **spec)
    initial = q0.repeat(args.batch, 1).cuda()
    seeds = [args.noise + 1000 * i for i in range(args.batch)]
    mount = json.loads(args.lens.read_text())["camera"] if args.lens else None
    adapter = None
    body_mode = "live"
    kind = "pi05"
    sensor = None
    if assist:
        kind, body_mode, *sources = assist
        (sensor,) = sources or ["overhead"]
        from pi1.fold_servo import Assist, Clocked

        if kind not in ("servo", "hold", "clock"):
            raise ValueError("unknown controller")
        cls = Clocked if kind == "clock" else Assist
        adapter = cls(sensor=sensor, freeze=body_mode == "frozen", mount=mount)
        if kind in ("clock", "hold"):
            policy = Hold()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trace = rollout(
        env,
        initial,
        policy,
        TASK,
        seeds=seeds,
        cycles=args.cycles,
        stride=args.stride,
        mode=mode,
        shift=shift,
        side=args.side,
        camera=partial(wrist, mount=mount),
        adapter=adapter,
        body_mode=body_mode,
    )
    elapsed = time.perf_counter() - start
    info = dict(
        kind=kind,
        sensor=sensor,
        mount=mount,
        scene=spec,
        seed=args.seed,
        noise=seeds,
        mode=mode,
        body_mode=body_mode,
        instruction=TASK if mode != "blank" else "",
        shift=shift,
        side=args.side,
        batch=args.batch,
        cycles=args.cycles,
        stride=args.stride,
        seconds=elapsed,
        python=platform.python_version(),
        warp=wp.__version__,
        simulation_peak_bytes=torch.cuda.max_memory_allocated(),
        model=policy.meta,
        sources={k: v["revision"] for k, v in SOURCES.items()},
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(),
        elapsed_note="includes scene, IPC, rendering, worker and trace transfer",
    )
    return record(out, trace, env, info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lens", type=Path)
    parser.add_argument("--seed", type=int, default=4021)
    parser.add_argument("--noise", type=int, default=8110000)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--stride", type=int, default=25)
    parser.add_argument("--cycles", type=int, default=20)
    parser.add_argument("--side", type=int, default=240)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--cases", nargs="*", default=["flat.live.0", "vary.live.0"])
    args = parser.parse_args()
    if not args.cases and not args.demo:
        parser.error("select at least one trial")
    if (
        len(set(args.cases)) != len(args.cases)
        or any(Path(v).name != v or ".." in v or not v for v in args.cases)
        or not (1 <= args.batch <= 32 and 1 <= args.cycles <= 100 and 1 <= args.stride <= 25)
        or not (36 <= args.side <= 480 and args.side % 3 == 0)
    ):
        parser.error("invalid or repeated case, clock or resolution")
    args.out.mkdir(parents=True, exist_ok=False)
    if "RTX 4090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("wrong card")
    torch.backends.cuda.matmul.allow_tf32 = False
    data = episodes(source(args.root, "data"))
    if args.demo:
        demonstration(data, args.out / "demo")
    if args.cases:
        need = any(not any(control in case for control in (".clock.", ".hold.")) for case in args.cases)
        with Client(args.root) if need else nullcontext(Hold()) as model:
            print(model.meta, flush=True)
            for case in args.cases:
                trial(args, model, data[0][0][0], case, args.out / case)


if __name__ == "__main__":
    main()

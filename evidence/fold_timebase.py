"""Constant FK batch shape for a 10 vs 25 action horizon comparison.

The first run used distinct matrix batch sizes, which produced sub-micrometre
differences for identical first states. Keep that run as a diagnostic and
apply the stricter original comparison to both new runs. No extra time steps.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from evidence import fold_cadence as cadence
from evidence.fold_audit import check
from evidence.fold_data import TASK, episodes, source
from evidence.fold_loop import record
from evidence.fold_policy import Client
from pi1.cloth4090 import LiveCloth
from pi1.fold_arm import FoldArm
from pi1.fold_camera import wrist
from pi1.fold_env import Session, _digests, _record, _finish


class UniformArm(FoldArm):
    def forward(self, state):
        if state.ndim != 3 or state.size(1) != 10:
            return super().forward(state)
        padded = torch.cat([state, state[:, -1:].expand(-1, 15, -1)], dim=1)
        tip, rot = super().forward(padded)
        return tip[:, :10].contiguous(), rot[:, :10].contiguous()


@torch.no_grad()
def direct(initial, worker, cfg, out):
    scene = LiveCloth(16, seed=cfg["seed"], device="cuda:0", **cfg["scene"])
    session = Session(scene, initial.cuda())
    session.arm = UniformArm()
    log = defaultdict(list)
    for k in range(cfg["cycles"]):
        q = session.q
        rgb = wrist(scene.mesh, *session.arm.forward(q), q[:, [7, 15]], side=cfg["side"]).cpu().numpy()
        seeds = np.asarray(cfg["noise"], np.int64) + k
        result = worker.predict(q.cpu().numpy().copy(), rgb, [TASK] * len(q), seeds.tolist())
        sample = result["actions"]
        check(
            sample.shape == (len(q), 50, 16) and sample.dtype == np.float32 and np.isfinite(sample).all(),
            "bad candidate",
        )
        hashes = _digests(rgb)
        _record(
            log,
            provided=hashes,
            observed=hashes,
            sample=sample,
            noise=seeds,
            tokens=result["tokens"],
            ms=np.full(len(q), float(result["ms"])),
            peak_bytes=np.full(len(q), int(result["peak_bytes"])),
        )
        session.apply(torch.from_numpy(sample).to(q)[:, : cfg["stride"]])
    trace = {
        **session.finish(),
        **_finish(log),
        "friction": scene.friction.cpu().numpy(),
        "reference": np.zeros(len(initial), dtype=np.int32),
    }
    cadence.check_start(trace, initial.numpy())
    record(out, trace, scene, cfg)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compare", type=Path)
    args = p.parse_args()
    plan = cadence.readplan(args.plan)
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.backends.cuda.matmul.allow_tf32 = False
    initial = torch.stack([q[0] for q, _, _ in episodes(source(args.root, "data"))])
    check(initial.shape == (10, 16), "expected ten episodes")
    with Client(args.root) as worker:
        args.out.mkdir(parents=True, exist_ok=False)
        np.save(args.out / "initial.npy", initial.numpy(), allow_pickle=False)
        for g in plan:
            for mode in ("common", "varied"):
                for stride in (25, 10):
                    cfg = cadence.config(g, mode, stride, worker.meta)
                    running = cadence.run if stride == 25 else direct
                    running(initial[cfg["starts"]], worker, cfg, args.out / g["name"] / f"{mode}.{stride}")
    result = cadence.summarize(plan, args.out, initial, worker.meta, args.compare, gpu=True)
    with (args.out / "summary.json").open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(result["cadence_10_vs_25"], "verified", result["verified"], flush=True)

"""Reconstruct archived A/B development trials with old suggestions only.

The state tokens and model outputs in these trials belong to the shoulder
run. After the trajectories diverge they do NOT describe fresh predictions.
This diagnostic checks repeatability and is excluded from all model counts.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from evidence.fold_audit import check
from evidence.fold_data import TASK
from evidence.fold_loop import SCENES
from evidence.fold_quality import load, quality
from pi1.fold_probe import FirstMiss, Probe
from pi1.fold_env import rollout, fold_scores

PILOTS = {"advance": ((0.0, -0.012, 0.022), 160), "revised": ((0.0, -0.006, 0.013), 95)}


class Recorded:
    def __init__(self, t):
        self.t = t
        self.i = 0

    def predict(self, state, rgb, tasks, seeds):
        i = self.i
        self.i += 1
        check(np.array_equal(self.t["noise"][:, i], seeds), "wrong development batch")
        return dict(actions=self.t["sample"][:, i], tokens=self.t["tokens"][:, i], ms=0.0, peak_bytes=0)


def replay(base, tag, mode, fault):
    t, r = load(base / "shoulder" / tag / "large.servo.branch.live.live.0")
    cfg = r["config"]
    sim = FirstMiss(16, miss=fault, seed=cfg["seed"], device="cuda:0", **SCENES["large"])
    offset, minimum = PILOTS[mode]
    tr = rollout(
        sim,
        torch.as_tensor(t["state"][:, 0]).cuda(),
        Recorded(t),
        TASK,
        seeds=cfg["noise"],
        cycles=26,
        stride=25,
        mode="live",
        side=240,
        adapter=Probe("select", offset=offset, minimum=minimum),
        body_mode="live",
    )
    original = base / "probe-dev" / "trajectories" / f"probe_{mode}{tag}{fault}.npz"
    with np.load(original, allow_pickle=False) as old:
        check(set(tr) == set(old.files), "development fields differ")
        changed = [k for k in tr if not np.array_equal(tr[k], old[k])]
        check(not changed, f"{original.name} mismatch {changed}")
    rows = quality(tr, dict(config=cfg, rows=fold_scores(tr, sim.width, sim.length)))
    return dict(
        source_sha256=r["sha256"],
        archive_sha256=sha256(original.read_bytes()).hexdigest(),
        n=len(rows),
        matched_fields=len(tr),
        fault=fault,
        offset=offset,
        threshold=minimum,
        retries=tr["retry"].sum((0, 1)).tolist(),
        both=sum(v["both"] for v in rows),
        strict=sum(v["strict"] for v in rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_grad_enabled(False)
    results = {}
    for mode in PILOTS:
        for tag in "AB":
            for fault in ("none", "left", "right"):
                info = replay(args.base, tag, mode, fault)
                name = f"{mode}/{tag}/{fault}"
                results[name] = info
                print(name, info["retries"], info["both"], info["strict"], flush=True)
    with args.out.open("x") as file:
        json.dump(dict(online_model_queries=0, trials=results), file, indent=2, allow_nan=False)

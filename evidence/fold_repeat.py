"""Re-query the official policy from the saved poses, scenes and noise indices."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from pi1.fold_arm import FoldArm
from pi1.fold_camera import wrist
from pi1.fold_env import _digests
from evidence.fold_policy import Client
from evidence.fold_quality import load
from evidence.fold_audit import check


def inputs(mode, live, first):
    if mode in ("live", "blank"):
        return live
    if mode == "frozen":
        return first
    if mode == "black":
        return np.zeros_like(live)
    if mode == "swap":
        return live[:, ::-1].copy()
    raise ValueError("unknown intervention")


def repeat(worker, path):
    trace, report = load(path)
    cfg = report["config"]
    if cfg["kind"] in ("hold", "clock", "demo"):
        return None
    check(cfg["model"] == worker.meta, "wrong policy backend")
    samples = []
    times = []
    for i in range(cfg["cycles"]):
        step = i * cfg["stride"]
        q = torch.from_numpy(trace["state"][:, step]).cuda()
        mesh = torch.from_numpy(trace["mesh"][:, step]).cuda()
        live = (
            wrist(mesh, *FoldArm().forward(q), q[:, [7, 15]], side=cfg["side"], mount=cfg["mount"])
            .cpu()
            .numpy()
        )
        if not i:
            first = live
        image = inputs(cfg["mode"], live, first)
        check(np.array_equal(_digests(image), trace["provided"][:, i]), "different input image")
        seeds = [v + i for v in cfg["noise"]]
        result = worker.predict(q.cpu().numpy(), image, [cfg["instruction"]] * len(q), seeds)
        check(np.array_equal(result["tokens"], trace["tokens"][:, i]), "changed state tokens")
        samples.append(result["actions"])
        times.append(float(result["ms"]))
    p = np.stack(samples, axis=1)
    ref = trace["sample"]
    return dict(
        sha256=report["sha256"],
        queries=cfg["batch"] * cfg["cycles"],
        p50_ms=float(np.median(times[1:])),
        exact_queries=int(np.all(p == ref, axis=(-1, -2)).sum()),
        original=sha256(ref.tobytes()).hexdigest(),
        recomputed=sha256(p.tobytes()).hexdigest(),
        max_difference=float(np.max(np.abs(p - ref))),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("cases", type=Path, nargs="+")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    records = {}
    with Client(args.root) as worker:
        for case in args.cases:
            result = repeat(worker, case)
            if result is None:
                continue
            key = case.parent.name + "/" + case.name
            if key in records:
                raise ValueError("duplicate run")
            print(key, result["queries"], result["exact_queries"], result["max_difference"], flush=True)
            records[key] = result
    with args.out.open("x") as f:
        json.dump(records, f, indent=2, allow_nan=False)
    check(
        records and all(rec["original"] == rec["recomputed"] for rec in records.values()),
        "raw actions changed",
    )

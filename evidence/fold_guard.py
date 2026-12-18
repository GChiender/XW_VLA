"""Offline, one-query diagnostic. Neither the VLA nor subsequent physics is rerun."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from evidence.fold_audit import check
from evidence.fold_quality import load
from pi1.fold_arm import FoldArm
from pi1.fold_camera import wrist
from pi1.fold_env import _digests
from pi1.fold_probe import evidence, decisions
from pi1.fold_guard import authorize


def inspections(t):
    """Use only real recorded inspection times and both adjacent camera pairs."""
    b, n = t["probe_inspect"].shape
    check(np.all(t["probe_inspect"].sum(1) <= 1), "unexpected number of checks")
    i, k = np.nonzero(t["probe_inspect"])
    check((k > 0).all() and t["probe_lift"][i, k - 1].all(), "invalid inspection time")
    cache = {}
    arm = FoldArm()
    for cycle in np.unique(np.concatenate([k - 1, k])):
        at = 25 * cycle
        q = torch.from_numpy(t["state"][:, at]).cuda()
        p = torch.from_numpy(t["mesh"][:, at]).cuda()
        im = wrist(p, *arm.forward(q), q[:, [7, 15]], side=240).cpu().numpy()
        check(np.array_equal(_digests(im), t["observed"][:, cycle]), "changed observation")
        cache[cycle] = im
    if len(i) == 0:
        return None

    def stack(offset):
        return torch.from_numpy(np.stack([cache[v + offset][u] for u, v in zip(i, k)])).cuda()

    return i, k, stack(-1), stack(0)


def variants(before, after):
    yield "clean", after
    yield "swap", after.flip(1)
    for j, hand in enumerate(("left", "right")):
        for kind in (
            "black",
            "grey",
            "white",
            "yellow",
            "freeze",
            "freeze1",
            "desaturate",
            "occlude",
            "dim",
            "other",
        ):
            z = after.clone()
            v = z[:, j]
            if kind in ("black", "grey", "white"):
                v.fill_({"black": 0, "grey": 128, "white": 255}[kind])
            elif kind == "yellow":
                v[:] = v.new_tensor([230, 245, 23])
            elif kind == "freeze":
                v[:] = before[:, j]
            elif kind == "freeze1":
                v[:] = (before[:, j].short() + 1).clamp_max(255).byte()
            elif kind == "desaturate":
                v[:] = v.float().mean(-1, keepdim=True).byte()
            elif kind == "occlude":
                v[:, 72:168, 112:208] = 128
            elif kind == "dim":
                v[:] = (v.float() * 0.55).byte()
            elif kind == "other":
                v[:] = after[:, 1 - j]
            yield hand + "." + kind, z


def diagnose(path):
    t, r = load(path)
    cfg = r["config"]
    check(cfg["probe"] == "select" and cfg["stride"] == 25 and cfg["side"] == 240, "unexpected trial")
    obs = inspections(t)
    results = dict(sha256=r["sha256"], rows=len(t["state"]), cases={})
    if obs is None:
        return results
    i, k, pre, current = obs
    q = torch.from_numpy(t["state"][i, k * 25]).cuda()
    est = torch.from_numpy(t["estimate"][i, k]).cuda()
    pins = torch.from_numpy(t["held"][i, k * 25]).cuda()
    expected = torch.from_numpy(t["retry"][i, k]).cuda()
    active = torch.ones(len(i), device=q.device, dtype=torch.bool)
    results.update(
        indices=i.tolist(),
        cycles=k.tolist(),
        pins=pins.tolist(),
        pre_sha256=sha256(pre.cpu().numpy().tobytes()).hexdigest(),
        current_sha256=sha256(current.cpu().numpy().tobytes()).hexdigest(),
    )
    for name, pair in variants(pre, current):
        counts, visible = evidence(q, pair, est)
        proposed = decisions(counts, visible, active, "select")
        if name == "clean":
            check(torch.equal(counts.cpu(), torch.from_numpy(t["extra_pixels"][i, k])), "changed silhouette")
            check(torch.equal(proposed, expected), "changed original decision")
        gate = authorize(pre, pair, proposed, visible)
        results["cases"][name] = dict(
            n=len(i),
            base_reopens=int(proposed.sum()),
            base_wrong_reopens=int((proposed & pins).sum()),
            after_wrong_reopens=int((gate["retry"] & pins).sum()),
            before_different=int((proposed != expected).any(1).sum()),
            accepted_different=int(((proposed != expected).any(1) & ~gate["pause"]).sum()),
            paused=int(gate["pause"].sum()),
            single_view_accepts_different=int(((proposed != expected).any(1) & gate["good"].all(-1)).sum()),
            accepted_reopens=int(gate["retry"].sum()),
            accepted_needed=int((gate["retry"] & ~pins).sum()),
            missing=int((~pins).sum()),
            extra=counts.tolist(),
            candidate=proposed.tolist(),
            **{k: v.tolist() for k, v in gate.items()},
        )
    return results


def aggregate(proofs):
    totals = {}
    for case in proofs.values():
        for k, row in case["cases"].items():
            tag = k.split(".")[-1]
            entry = totals.setdefault(tag, {})
            for field, value in row.items():
                if isinstance(value, int):
                    entry[field] = entry.get(field, 0) + value
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    paths = [args.root / g / f"large.select.{side}" for g in ("E", "F") for side in ("none", "left", "right")]
    proofs = {str(p.relative_to(args.root)): diagnose(p) for p in paths}
    total = aggregate(proofs)
    with args.out.open("x") as f:
        json.dump(dict(trials=proofs, total=total), f, indent=2, allow_nan=False)
    for label, s in total.items():
        print(
            label,
            s["n"],
            s["paused"],
            s["base_wrong_reopens"],
            s["after_wrong_reopens"],
            s["accepted_different"],
        )

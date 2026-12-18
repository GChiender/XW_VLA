"""Read archived surface heights, or replay jaw commands at different discretizations.

Post hoc diagnostics only. Neither the height diagnostic nor alternate grids
replace the frozen tests. No new perception or decision is made during replay.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from evidence.fold_audit import check
from evidence.fold_quality import coverage, load, quality
from evidence.fold_summary import edge_stats
from pi1.fold_env import fold_scores
from pi1.fold_probe import FirstMiss

SETTINGS = ((13, 0.08), (19, 0.08), (25, 0.08), (37, 0.08), (13, 0.02), (13, 0.0))


def annotate(t, rows):
    p = t["mesh"]
    check(
        p.ndim == 5
        and p.shape[-2] == p.shape[-3]
        and p.shape[-1] == 3
        and p.shape[-2] % 2 == 1
        and len(p) == len(rows)
        and np.isfinite(p).all(),
        "need finite, square, odd meshes",
    )
    edge_stats(t, rows)
    for mesh, row in zip(p[:, -1], rows, strict=True):
        # Match the scalar metre-to-mm conversion used by fold_quality with NumPy 1.26.
        z = mesh[..., 2].astype(np.float64) * 1000.0
        row.update(
            peak_mm=float(z.max()),
            above_10_fraction=float((z > 10.0).mean()),
            profile_mm=z.mean(axis=1, dtype=np.float64).tolist(),
        )
        if "strict" in row:
            row["strict_and_below_or_at_10"] = bool(row["strict"] and z.max() <= 10.0)


def bending(scene, weight):
    check(np.isfinite(weight) and 0 <= weight <= 1, "invalid weight")
    # The last four slots encode the cardinal two-hop links. Keep invalid entries zero.
    k = scene.links[2]
    check((k[:, 8:][k[:, 8:] != 0] == 0.08).all(), "unexpected original link weight")
    k[:, 8:] = (k[:, 8:] > 0) * weight


def check_replay(t, other, control):
    for k in ("friction", "suppressed"):
        check(np.array_equal(t[k], other[k]), "different " + k)
    a, b = t["mesh"], other["mesh"]
    check(a.shape[:2] == b.shape[:2], "different batch or clock")
    for i in (0, -1):
        check(np.array_equal(a[:, 0, i, [0, -1]], b[:, 0, i, [0, -1]]), "different starting corners")
    if control:
        for k in ("mesh", "held"):
            check(np.array_equal(t[k], other[k]), "control differs: " + k)


def summarize(rows):
    check(len(rows) == 32, "missing paired scenes")
    inside = [r for r in rows if r["outside_peak_mm"] <= 0.001]
    result = dict(
        n=len(rows),
        initial_overhang=sum(r["outside_initial_mm"] > 0.001 for r in rows),
        largest_overhang_mm=max(r["outside_peak_mm"] for r in rows),
        entirely_inside=len(inside),
        mean_profile_mm=np.mean([r["profile_mm"] for r in rows], axis=0).tolist(),
    )
    for key in ("both", "released", "stable_release", "strict", "strict_and_below_or_at_10", "held_changed"):
        if key in rows[0]:
            result[key] = sum(bool(r[key]) for r in rows)
            result["inside_" + key] = sum(bool(r[key]) for r in inside)
    for key in (
        "peak_mm",
        "support_fraction",
        "above_10_fraction",
        "pair_mm",
        "paired_iou",
        "max_stretch",
        "end_speed_mm_s",
        "far_max_mm",
        "settle_mm",
    ):
        values = [r[key] for r in rows]
        result[key] = dict(
            min=min(values), mean=float(np.mean(values)), median=float(np.median(values)), max=max(values)
        )
    return result


def sources():
    for layout, shifts in [("large", ("0", "0")), ("vary", ("30", "-30"))]:
        for kind in ("pi05.base", "servo.branch", "clock.branch"):
            yield (
                f"CD/{layout}.{kind}",
                [f"validate/{g}/{layout}.{kind}.live.live.{s}" for g, s in zip("CD", shifts, strict=True)],
            )
    for groups, learned in (("EF", "recover"), ("GH", "learned")):
        for phase in (learned, "fixed"):
            for fault in ("none", "left", "right") + (("both",) if groups == "GH" else ()):
                yield f"{groups}/{phase}.{fault}", [f"{phase}/{g}/large.select.{fault}" for g in groups]
    for mode in ("base", "both"):
        yield f"IJ/{mode}", [f"optics/{g}/{mode}" for g in "IJ"]


def original(base):
    results = {}
    for key, paths in sources():
        rows, hashes = [], {}
        for path in paths:
            t, r = load(base / path)
            scene = r["config"]["scene"]
            check(fold_scores(t, scene["width"], scene["length"]) == r["rows"], "changed score")
            batch = quality(t, r)
            annotate(t, batch)
            for v in batch:
                check(v["peak_mm"] == v["end_height_mm"], "last frame differs")
                v["path"] = path
            rows.extend(batch)
            hashes[path] = r["sha256"]
        results[key] = dict(summary=summarize(rows), trials=hashes, rows=rows)
    return results


@torch.inference_mode()
def replay(t, cfg, n, weight):
    check(cfg["miss"] == "both" and cfg["probe"] == "select" and cfg["shift"] == 0, "wrong condition")
    jaw, closed = (torch.from_numpy(t[k]).cuda() for k in ("jaw", "closed"))
    scene = FirstMiss(len(jaw), seed=cfg["seed"], n=n, miss="both", device="cuda:0", **cfg["scene"])
    bending(scene, weight)
    scene.start(jaw[:, 0], closed[:, 0])
    mesh, held = [scene.mesh], [scene.held]
    for j in range(1, jaw.shape[1]):
        scene.step(jaw[:, j], closed[:, j])
        mesh.append(scene.mesh)
        held.append(scene.held)
    field = dict(
        mesh=torch.stack(mesh, 1).cpu().numpy(),
        held=torch.stack(held, 1).cpu().numpy(),
        friction=scene.friction.cpu().numpy(),
        suppressed=scene.suppressed.cpu().numpy(),
    )
    check_replay(t, field, (n, weight) == SETTINGS[0])
    tr = {k: t[k] for k in ("jaw", "tip", "reference", "closed")}
    tr.update(field)
    dims = cfg["scene"]
    # Ignore screen: its distance tolerance depends on grid spacing.
    rows = fold_scores(tr, dims["width"], dims["length"])
    annotate(tr, rows)
    for i, row in enumerate(rows):
        row.pop("screen")
        row.update(
            index=i,
            held_changed=not np.array_equal(t["held"][i], tr["held"][i]),
            paired_iou=coverage(field["mesh"][i, -1]),
        )
    proof = {k: sha256(np.ascontiguousarray(v)).hexdigest() for k, v in field.items()}
    return rows, proof


def sensitivity(base):
    torch.backends.cuda.matmul.allow_tf32 = False
    studies = {}
    for phase in ("learned", "fixed"):
        inputs = {}
        for g in "GH":
            path = phase + "/" + g + "/large.select.both"
            inputs[path] = load(base / path)
        for n, weight in SETTINGS:
            key = f"{phase}/n{n}-bend{weight:.2f}"
            rows, hashes = [], {}
            for path, (t, r) in inputs.items():
                batch, h = replay(t, r["config"], n, weight)
                for v in batch:
                    v["path"] = path
                rows.extend(batch)
                hashes[path] = dict(source=r["sha256"], **h)
            s = summarize(rows)
            studies[key] = dict(n=n, weight=weight, summary=s, trials=hashes, rows=rows)
            print(
                key,
                "peak mm",
                round(s["peak_mm"]["mean"], 2),
                "support",
                round(s["support_fraction"]["mean"], 3),
                "peak stretch",
                round(s["max_stretch"]["max"], 3),
                "changed pins",
                s["held_changed"],
                flush=True,
            )
    return dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), studies=studies)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    output = sensitivity(args.base) if args.replay else original(args.base)
    with args.out.open("x") as f:
        json.dump(output, f, indent=2, allow_nan=False)

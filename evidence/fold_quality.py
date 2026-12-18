"""Additional fold-quality diagnostics computed *after* rollouts from saved arrays."""

from hashlib import sha256
import json
import numpy as np
import torch

from pi1.fold_arm import FoldArm


def coverage(mesh):
    """IoU between the filled XY projections of both halves on a 1 mm grid.

    The projected triangles match the renderer's diagonal. Both layers include
    the crease line. This measures overlap, not order, contact, or thickness.
    """
    import cv2

    n = len(mesh)
    if n % 2 != 1 or mesh.shape != (n, n, 3) or not np.isfinite(mesh).all():
        raise ValueError("need finite odd square mesh")
    xy = mesh[..., :2]
    points = np.rint((xy - xy.min((0, 1))) * 1000).astype(np.int32)
    w, h = points.max((0, 1)) + 1
    if w > 4096 or h > 4096:
        raise ValueError("out-of-range sheet")
    layers = np.zeros((2, h, w), np.uint8)
    for j in range(n - 1):
        layer = layers[int(j >= n // 2)]
        for k in range(n - 1):
            a, b = points[j, k : k + 2]
            c, d = points[j + 1, k : k + 2]
            cv2.fillConvexPoly(layer, np.array([a, b, c]), 1)
            cv2.fillConvexPoly(layer, np.array([b, c, d]), 1)
    a, b = layers
    return float((a & b).sum() / max((a | b).sum(), 1))


def conservative(r):
    """Predeclared secondary engineering screen, not a real-world guarantee."""
    return bool(
        r["screen"]
        and r["open_end"]
        and r["paired_iou"] >= 0.80
        and r["support_fraction"] >= 0.50
        and r["max_stretch"] <= 0.15
        and r["worst_below_mm"] <= 2.0
        and r["peak_ik_mm"] <= 2.0
        and r["end_speed_mm_s"] <= 1.0
    )


def quality(t, report):
    cfg = report["config"]
    result = []
    applied = t["state"]
    if cfg["kind"] == "demo":
        sampled = t["raw"][:, 1:]
    else:
        sampled = t["sample"][:, :, : cfg["stride"]].reshape(len(applied), -1, 16)
    # Raw-vs-applied differences only use the prefixes submitted for execution.
    real = applied[:, 1 : 1 + sampled.shape[1]]
    lo, hi = [v.numpy() for v in FoldArm().bounds(torch.zeros(1))]
    diff = np.abs(real - sampled).reshape(*real.shape[:2], 2, 8)
    for i, base in enumerate(report["rows"]):
        r = base.copy()
        jaw = t["tip"][i]
        sample = sampled[i]
        y = t["mesh"][i, -1]
        clipped = (sample < lo) | (sample > hi)
        r.update(
            index=i,
            open_end=not bool(t["closed"][i, -31:].any()),
            paired_iou=coverage(y),
            end_height_mm=float(y[..., 2].max() * 1000),
            peak_ik_mm=float(t["ik_error"][i].max() * 1000) if "ik_error" in t else 0.0,
            peak_reach_adjust_mm=float(t["reach_adjust"][i].max() * 1000) if "reach_adjust" in t else 0.0,
            max_step_mm=float(np.linalg.norm(np.diff(jaw, axis=0), axis=-1).max() * 1000),
            raw_range_frames=int(clipped.any(-1).sum()),
            raw_arm_range_frames=int(clipped.reshape(-1, 2, 8)[..., :7].any((1, 2)).sum()),
            raw_width_range_frames=int(clipped[:, [7, 15]].any(-1).sum()),
            joint_correction_rad=float(diff[i, :, :, :7].mean()),
            width_correction_mm=float(diff[i, :, :, 7].mean() * 1000),
        )
        r["strict"] = conservative(r)
        if "estimate" in t:
            for key, j in [("first", 0), ("second", 1)]:
                if j >= t["estimate"].shape[1]:
                    continue
                detected = bool(t["detected"][i, j])
                frame = t["mesh"][i, j * cfg["stride"]]
                truth = frame[[0, -1]][:, [0, -1], :2]
                mm = np.linalg.norm(t["estimate"][i, j] - truth, axis=-1) * 1000
                r[key + "_corner_error_mm"] = float(mm.max()) if detected else None
        result.append(r)
    return result


def load(path):
    report = json.loads((path / "report.json").read_text())
    f = path / "trace.npz"
    if sha256(f.read_bytes()).hexdigest() != report["sha256"]:
        raise ValueError("incorrect trace")
    with np.load(f, allow_pickle=False) as z:
        t = dict(z)
    return t, report

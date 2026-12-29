"""A fixed wrist-camera estimate. Raw controller poses are used for calibration only."""

import argparse
import json
from pathlib import Path
import numpy as np

from evidence.fold_audit import check
from evidence.fold_data import SIDES
from evidence.openarm_replay import ensure_file
from evidence.wrist_pixels import SPEC
from evidence.wrist_timing import REFS
from pi1.fold_arm import FoldArm


def rays(c, side):
    # Invert the OpenCV fisheye theta polynomial in the full pixel-centre coordinates.
    scale = side / c["resolution"][1]
    K = np.array(c["matrix"]) * scale
    v, u = np.indices((side, side * 4 // 3)) + 0.5
    x = (u - K[0, 2] - 0.5 * scale) / K[0, 0]
    y = (v - K[1, 2] - 0.5 * scale) / K[1, 1]
    r = np.hypot(x, y)
    # Outside the circular aperture this polynomial need not even be invertible.
    # Keep an explicit facing-away sentinel (the renderer masks it).
    off_lens = r > 1.72
    r[off_lens] = 0.0
    k1, k2, k3, k4 = c["distortion"]
    t = r.copy()
    for _ in range(6):
        d = t * t
        f = 1 + d * (k1 + d * (k2 + d * (k3 + d * k4)))
        df = 1 + d * (3 * k1 + d * (5 * k2 + d * (7 * k3 + d * 9 * k4)))
        check(np.all(df > 0), "folded lens map")
        t -= (t * f - r) / df
    d = t * t
    check(np.max(abs(t * (1 + d * (k1 + d * (k2 + d * (k3 + d * k4)))) - r)) < 1e-9, "fisheye inversion")
    ratio = np.sinc(t / np.pi) * np.divide(t, r, out=np.ones_like(t), where=r > 0)
    optical = np.stack([x * ratio, y * ratio, np.cos(t)], -1).astype(np.float32)
    optical[off_lens] = (0, 0, -1)
    return optical


def reprojection(c):
    import cv2

    rr = rays(c, 240)
    samples = rr[::7, ::7]
    dots = samples[..., 2] > 0.05
    observed, _ = cv2.fisheye.projectPoints(
        samples[dots].astype(np.float64).reshape(-1, 1, 3),
        np.zeros(3),
        np.zeros(3),
        np.array(c["matrix"]),
        np.array(c["distortion"]),
    )
    uv = (observed[:, 0] + 0.5) * 0.25 - 0.5
    xy = np.indices((240, 320))[::-1].transpose(1, 2, 0)[::7, ::7][dots]
    return float(np.linalg.norm(xy - uv, axis=-1).max())


def calibrate(root, file):
    import pyarrow.parquet as pq
    import torch
    from scipy.spatial.transform import Rotation
    from evidence.appearance_regions import all_records, queries

    path, rec = all_records(root)
    ensure_file(file, SPEC)
    h = json.loads(file.read_text())["handumi"]
    cal = h["recording_sessions"][0]["spatial_session_calibration"]
    info = json.loads((path / "meta/info.json").read_text())["handumi"]
    sessions = info["source_provenance"][0]["recording_sessions_source_indices"]
    check(
        all(s["spatial_calibration_sha256"] == cal["spatial_calibration_sha256"] for s in sessions)
        and h["controller_tcp_calibration"]["sha256"] == info["controller_tcp_calibration"]["sha256"]
        and info["absolute_orientation"] == "relative-start",
        "calibration provenance",
    )
    d = REFS["raw"]
    f = root / d["repo"].split("/")[-1] / next(iter(d["files"]))
    keys = [
        "observation.state",
        "observation.tracking.workspace_from_device_pose",
        "episode_index",
        "frame_index",
    ]
    counts = np.array([len(q) + 1 for q, a, m in rec])
    starts = np.cumsum([0] + counts.tolist())[:-1]
    table = pq.read_table(f, columns=keys).slice(0, int(counts.sum()))
    pose = np.asarray(table[keys[0]].to_pylist())
    check(
        np.array_equal(np.asarray(table[keys[2]]), np.repeat(np.arange(len(rec)), counts))
        and np.array_equal(np.asarray(table[keys[3]]), np.concatenate([np.arange(n) for n in counts])),
        "mismatched raw rows",
    )
    q = torch.cat([torch.cat([q, a[-1:]]) for q, a, _ in rec])
    tip, rot = (x.numpy() for x in FoldArm().forward(q.double()))
    ids = queries(rec)
    events = ids[::4, 0]
    result = dict(
        source_sha256=SPEC["sha256"],
        calibration=cal["spatial_calibration_sha256"],
        calibration_episodes=list(range(10)),
        rows=len(pose),
        cameras={},
    )
    for s, side in enumerate(SIDES):
        c = cal["spatial_calibration"]
        lens = c["cameras"][side]
        tcp = h["controller_tcp_calibration"]["controller_to_gripper_tcp"][side]["position"]
        m = c["controller_camera"][side]["controller_from_camera"]
        raw = pose[:, s * 7 : s * 7 + 7]
        world = Rotation.from_quat(raw[:, 3:]).as_matrix()
        ctrl_cam = Rotation.from_quat(m["quaternion_xyzw"]).as_matrix()
        xyz = ctrl_cam.T @ (np.array(tcp) - m["translation_m"])
        r = Rotation.from_matrix(rot[:, s].transpose(0, 2, 1) @ world @ ctrl_cam)
        pk = raw[:, :3] + world @ tcp
        start = r[starts]
        fixed = start[0]
        avg = start[:10].mean()
        angle = (start[np.repeat(np.arange(len(rec)), counts)].inv() * r).magnitude()
        err = np.linalg.norm(tip[:, s] - pk, axis=-1) * 1000
        # Record discrepancies without using any later state to fit the two mounts.
        close_at = starts[events] + ids[s + 2 :: 4, 2] + 13

        def quantiles(v):
            return np.percentile(v, [0, 50, 95, 100]).tolist()

        diag = {}
        for name, a, b in (("original", 0, 36), ("extra", 36, 68)):
            keys = np.repeat((events >= a) & (events < b), counts)
            diag[name] = dict(
                fk_mm=quantiles(err[keys]),
                within_deg=quantiles(np.degrees(angle[keys])),
                fixed_deg=quantiles(np.degrees((fixed.inv() * r[keys]).magnitude())),
                mean_deg=quantiles(np.degrees((avg.inv() * r[keys]).magnitude())),
                fk_gt30mm=int((err[keys] > 30).sum()),
                close_xyz_mm=(tip[close_at[a:b], s] * 1000).tolist(),
                close_fk_mm=err[close_at[a:b]].tolist(),
            )
        cam = {k: lens[k] for k in ("matrix", "distortion", "resolution")}
        result["cameras"][side] = dict(
            lens=cam,
            tool_from_cam=fixed.as_matrix().tolist(),
            mean_tool_from_cam=avg.as_matrix().tolist(),
            tcp_in_cam=xyz.tolist(),
            distance_mm=np.linalg.norm(xyz) * 1000,
            check_px=reprojection(cam),
            quantiles=[0, 50, 95, 100],
            residuals=diag,
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "file", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    result = calibrate(args.root, args.file)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")

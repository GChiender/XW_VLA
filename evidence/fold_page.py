"""Build one interactive, self-contained view of matched 30 Hz fold trajectories."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np


SCENARIOS = {
    "live": ("vary.live.30.servo.live.wrist", "实时双腕", "π₀.₅ 与视觉辅助共用当下的双腕图像。"),
    "direct": ("vary.live.30", "原始模型", "π₀.₅ 直接输出关节动作，仅限制关节范围和步长。"),
    "stale": (
        "vary.live.30.servo.frozen.wrist",
        "冻结定位",
        "π₀.₅ 仍看实时图像。辅助控制器沿用横移前的布角位置。",
    ),
    "frozen": (
        "vary.frozen.30.servo.live.wrist",
        "冻结模型图像",
        "π₀.₅ 只看首帧。辅助控制器继续从当前双腕图像定位。",
    ),
    "clock": (
        "vary.live.30.clock.live.wrist",
        "几何对照",
        "从双腕图像找布角，定时靠近、夹取和对折。未调用模型。",
    ),
}


def pack(x):
    scaled = np.rint(np.asarray(x) * 1e4)
    if not np.isfinite(scaled).all() or (np.abs(scaled) > 32767).any():
        raise ValueError("geometry outside display range")
    return base64.b64encode(scaled.astype("<i2").tobytes()).decode("ascii")


def keyframe(mesh, start, stop):
    if not 0 <= start < stop <= len(mesh):
        raise ValueError("invalid phase")
    return start + int(np.argmax(mesh[start:stop, ..., 2].max((1, 2))))


def picture(frames):
    import cv2

    ok, buf = cv2.imencode(".webp", frames[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 93])
    if not ok:
        raise RuntimeError("failed to encode display frames")
    return base64.b64encode(buf).decode("ascii")


def track(path, name, note):
    import torch
    from evidence.fold_quality import load, quality
    from pi1.fold_arm import FoldArm
    from pi1.fold_camera import wrist
    from pi1.fold_env import _digests

    t, report = load(path)
    cfg = report["config"]
    arm = FoldArm()
    mesh = t["mesh"][0]
    n = mesh.shape[1]
    q = torch.from_numpy(t["state"][0])
    tip, rot, joints, _ = arm._chain(q)
    width = q[:, [7, 15]]
    # Schematic arm drawing is anchored on the actual joint origins, finger bases
    # and tips. These segments are visual cues, never collision geometry.
    latter = tip - 0.090 * rot[..., 2]
    offset = (width[..., None] + 0.004) * 0.5 * rot[..., 1]
    extra = torch.stack([tip, tip - offset, tip + offset, latter - offset, latter + offset], 2)
    bones = torch.cat([torch.stack(joints, 2), extra], 2).reshape(len(q), -1, 3)
    geometry = np.concatenate([mesh.reshape(len(q), -1, 3), bones.numpy()], 1)
    paired = mesh[:, : n // 2, :, :2] - mesh[:, ::-1][:, : n // 2, :, :2]
    gap = np.linalg.norm(paired, axis=-1).mean((1, 2)) * 1000
    status = quality(t, report)[0]
    views = []
    for i in range(cfg["cycles"]):
        step = i * cfg["stride"]
        state = torch.from_numpy(t["state"][:, step]).cuda()
        p = torch.from_numpy(t["mesh"][:, step]).cuda()
        images = (
            wrist(p, *arm.forward(state), state[:, [7, 15]], side=cfg["side"], mount=cfg["mount"])
            .cpu()
            .numpy()
        )
        if not np.array_equal(_digests(images), t["observed"][:, i]):
            raise ValueError("view hash mismatch")
        views.append([picture(im) for im in images[0]])
    print(path.name, status["both_at"], status["release_at"], status["strict"], flush=True)
    return dict(
        name=name,
        note=note,
        points=pack(geometry),
        pointsPerFrame=geometry.shape[1],
        frames=len(mesh),
        held=t["held"][0].astype(int).tolist(),
        closed=t["closed"][0].astype(int).tolist(),
        width=np.round(width.numpy() * 1000, 1).tolist(),
        summary=status,
        images=views,
        stride=cfg["stride"],
        gap=np.round(gap, 2).tolist(),
        height=np.round(mesh[..., 2].max((1, 2)) * 1000, 1).tolist(),
        digest=report["sha256"][:16],
        n=n,
    ), mesh


def build(root):
    data = {}
    for key, (folder, title, note) in SCENARIOS.items():
        row, mesh = track(root / "holdout" / "A" / folder, title, note)
        data[key] = row
        if key == "live":
            r = row["summary"]
            peak = keyframe(mesh, r["both_at"], r["release_at"])
    return dict(data=data, peak=peak)


def page(tracks, summary):
    results = json.loads(summary.read_text())
    for key, (folder, _, _) in SCENARIOS.items():
        item = tracks["data"][key]
        if results["trials"]["A"][folder]["sha256"][:16] != item["digest"]:
            raise ValueError("does not match holdout")
        stats = results["rollup"][folder.replace(".30", ".shift")]
        item["count"] = stats["strict"]
        item["total"] = stats["n"]
        item["mean"] = round(stats["pair_mm"]["mean"], 1)
    template = world_template(Path(__file__).with_suffix(".html"))
    return template.replace(
        "__RECORDED_DATA__", json.dumps(tracks, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    )


def world_template(path):
    template = path.read_text()
    if template.count("__FOLD_DRAW_WORLD__") != 1 or template.count("__RECORDED_DATA__") != 1:
        raise ValueError("missing renderer or trace slot")
    return template.replace("__FOLD_DRAW_WORLD__", Path(__file__).with_name("fold_world.js").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/fold_loop"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--out", type=Path, default=Path("FOLD_LOOP.html"))
    args = parser.parse_args()
    if not args.cache.exists():
        model = build(args.root)
        args.cache.write_text(json.dumps(model, ensure_ascii=False, allow_nan=False))
    if args.summary:
        tracks = json.loads(args.cache.read_text())
        args.out.write_text(page(tracks, args.summary))

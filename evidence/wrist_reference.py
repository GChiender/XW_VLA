"""Cross-check raw clocks, gripper scale and independent top RGB silhouettes."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
import torch

from evidence.fold_audit import check
from evidence.fold_lens import yellow
from evidence.fold_wrists import digest
from evidence.fold_data import SIDES
from evidence.wrist_timing import REFS, EVENTS, observations, recordings

CAMERAS = (*SIDES, "top")
DEVICES = ["camera." + s for s in CAMERAS] + ["feetech"]


def stats(x):
    return dict(zip(("min", "median", "p95", "max"), np.percentile(x, [0, 50, 95, 100]).tolist()))


def verify_raw(root, path, rec):
    import pyarrow.parquet as pq

    raw = REFS["raw"]
    h = json.loads((path / "meta/info.json").read_text())["handumi"]
    check(h["source_revision"] == raw["revision"], "wrong raw source")
    scale = h["gripper_representation"]
    check(
        scale
        == dict(type="opening_width", unit="m", max_width_m=0.088, source="recorded Feetech normalized"),
        "unrecognized gripper scale",
    )
    columns = [
        "index",
        "episode_index",
        "frame_index",
        "observation.sync.target_time_ns",
        *["observation.feetech." + s + "_normalized" for s in SIDES],
        *[f"observation.{d}.{k}" for d in DEVICES for k in ("sample_time_ns", "sequence", "healthy")],
    ]
    n = sum(len(q) + 1 for q, _, _ in rec)
    f = root / raw["repo"].split("/")[-1] / next(iter(raw["files"]))
    tbl = pq.read_table(f, columns=columns).slice(0, n)
    data = {k.removeprefix("observation."): np.asarray(tbl[k]) for k in columns}
    check(np.array_equal(data["index"], np.arange(n)), "raw sample order")
    widths = np.stack([data["feetech." + s + "_normalized"] for s in SIDES], 1) * scale["max_width_m"]
    check(widths.dtype == np.float32, "wrong precision")
    starts, pos, inside = [], 0, data["episode_index"][1:] == data["episode_index"][:-1]
    for e, (q, a, m) in enumerate(rec):
        starts.append(pos)
        sub = slice(pos, pos + len(q) + 1)
        check(
            (data["episode_index"][sub] == e).all()
            and np.array_equal(data["frame_index"][sub], np.arange(len(q) + 1)),
            "raw frame order",
        )
        reference = np.vstack([q.numpy(), a[-1:].numpy()])[:, [7, 15]]
        check(np.array_equal(reference, widths[sub]), "raw widths disagree")
        for cam in CAMERAS:
            key = "videos/observation.images." + cam
            check(
                m[key + "/file_index"] == 0
                and m[key + "/chunk_index"] == 0
                and abs(m[key + "/from_timestamp"] * 30 - pos) < 1e-3
                and abs(m[key + "/to_timestamp"] * 30 - pos - len(q)) < 1e-3,
                "unexpected PTS map",
            )
        pos += len(q) + 1
    clocks = {}
    for dev in DEVICES:
        delta = np.diff(data[dev + ".sequence"])[inside]
        stamps = data[dev + ".sample_time_ns"]
        check(
            (data[dev + ".healthy"] == 1).all() and (delta >= 0).all(), "unhealthy source or reversed clock"
        )
        clocks[dev] = dict(
            repeats=int((delta == 0).sum()),
            skips=int((delta > 1).sum()),
            minus_sync_ms=stats((stamps - data["sync.target_time_ns"]) / 1e6),
            minus_feetech_ms=stats((stamps - data["feetech.sample_time_ns"]) / 1e6),
            abs_top_delta_ms=stats(abs(stamps - data["camera.top.sample_time_ns"]) / 1e6),
        )
    return (
        data,
        starts,
        dict(
            raw_rows=n,
            converted_rows=n - len(rec),
            gripper_scale_m=scale["max_width_m"],
            mismatched_widths=0,
            clocks=clocks,
        ),
    )


def top_frames(path, points):
    import av

    f = path / "videos/observation.images.top/chunk-000/file-000.mp4"
    masks, hashes = {}, {}
    with av.open(str(f)) as stream:
        for j, frame in enumerate(stream.decode(video=0)):
            check(
                frame.pts * frame.time_base == Fraction(j, 30) and (frame.width, frame.height) == (672, 376),
                "top video format",
            )
            if j in points:
                rgb = frame.to_ndarray(format="rgb24")
                hashes[j] = digest(rgb)
                masks[j] = yellow(torch.from_numpy(rgb)).numpy()
                if len(masks) == len(points):
                    break
    check(masks.keys() == points, "missing top frames")
    return masks, hashes


def iou(a, b):
    union = int((a | b).sum())
    check(union > 0, "empty yellow masks")
    return float((a & b).sum() / union)


def audit(root):
    path, rec = recordings(root)
    data, starts, result = verify_raw(root, path, rec)
    rows = [row for row, _, _ in observations(rec) if row[3] == 13]
    points = {starts[e] + t + dt for e, _, t, _, _ in rows for dt in (-19, -1, 0, 12, 13, 14)}
    masks, hashes = top_frames(path, points)
    measured = []
    for e, event, t, lead, donor in rows:
        k, j = starts[e] + t, starts[e] + donor
        check(k - j == 19, "unexpected time difference")
        pairs = []
        for i in (j, k - 1, k, k + lead - 1, k + lead, k + lead + 1):
            pairs.append(
                dict(
                    frame=i - starts[e],
                    pts_30hz=i,
                    sync_ns=int(data["sync.target_time_ns"][i]),
                    top_sha256=hashes[i],
                    top_yellow_px=int(masks[i].sum()),
                    sample_ns={d: int(data[d + ".sample_time_ns"][i]) for d in DEVICES},
                    sequence={d: int(data[d + ".sequence"][i]) for d in DEVICES},
                )
            )
        measured.append(
            dict(
                episode=e,
                event=EVENTS[event],
                frames=pairs,
                iou_19=iou(masks[k], masks[j]),
                iou_1=iou(masks[k], masks[k - 1]),
                wrist_gap_ms=[
                    (
                        int(data["camera." + s + ".sample_time_ns"][k])
                        - int(data["camera." + s + ".sample_time_ns"][j])
                    )
                    / 1e6
                    for s in SIDES
                ],
            )
        )
    summary = {}
    for event in EVENTS:
        group = [r for r in measured if r["event"] == event]
        summary[event] = dict(
            n=len(group),
            iou_19=stats([r["iou_19"] for r in group]),
            iou_1=stats([r["iou_1"] for r in group]),
            lower_19=int(sum(r["iou_19"] < r["iou_1"] for r in group)),
            wrist_gap_ms=stats([r["wrist_gap_ms"] for r in group]),
            same_top_adjacent=sum(
                r["frames"][1]["sequence"]["camera.top"] == r["frames"][2]["sequence"]["camera.top"]
                for r in group
            ),
        )
    result.update(top_frames=len(masks), summary=summary, rows=measured)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    report = audit(args.root)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")

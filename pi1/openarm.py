"""Read only the two pinned, constant-rate OpenArm exports. No motor or policy API."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import torch
from .fold_arm import FoldArm as FoldArm

CAMERAS = {
    "handover": ("body_cam", "wrist_cam", "right_wrist_cam"),
    "block": ("waist", "wrist_r", "chest"),
}
FPS = {"handover": 30, "block": 50}
JOINTS = {
    "handover": [f"{arm}J{i}.pos" for i in range(1, 9) for arm in "RL"],
    "block": ["right_finger_joint1"] + [f"right_joint{i}" for i in range(1, 8)],
}
STATE = "observation.state"


@dataclass
class Recording:
    episodes: list
    rows: dict
    rgb: torch.Tensor  # uint8 [frame, camera, 3, 16, 16]
    report: dict


def validate_joints(features, name):
    for key in (STATE, "action"):
        f = features[key]
        if f["dtype"] != "float32" or f["shape"] != [len(JOINTS[name])] or f["names"] != JOINTS[name]:
            raise ValueError(f"{name} {key} joint order, type or width changed")


def validate_rows(rows, episodes, fps, width):
    n = len(rows["index"])
    for k in ("index", "frame_index", "episode_index", "task_index", "timestamp"):
        if rows[k].shape != (n,) or (k != "timestamp" and rows[k].dtype != torch.long):
            raise ValueError(f"invalid {k}")
    for k in (STATE, "action"):
        x = rows[k]
        if x.shape != (n, width) or x.dtype != torch.float32 or not torch.isfinite(x).all():
            raise ValueError(f"invalid {k}")
    if not n or not torch.equal(rows["index"], torch.arange(n)) or rows["task_index"].any():
        raise ValueError("expected contiguous single-task recording")
    offset = 0
    for i, e in enumerate(episodes):
        end = offset + e["length"]
        if (e["episode_index"], e["dataset_from_index"], e["dataset_to_index"]) != (
            i,
            offset,
            end,
        ) or end <= offset:
            raise ValueError("overlap, gap or misnumbered episode")
        ticks = torch.arange(end - offset)
        if (rows["episode_index"][offset:end] != i).any() or not torch.equal(
            rows["frame_index"][offset:end], ticks
        ):
            raise ValueError("wrong episode or non-contiguous frame")
        offset = end
    # Float32 timestamps in these exports are rounded samples of an integer grid.
    error = (rows["timestamp"].double() * fps - rows["frame_index"]).abs()
    if offset != n or not (error < 1e-4).all():
        raise ValueError("unexpected row count or off-grid timestamp")
    return float(error.max()) / fps


def video_plan(episodes, camera, fps):
    """Return file -> (global start row, length), verifying every episode's file-local range."""
    prefix = f"videos/observation.images.{camera}/"
    plan = {}
    cursor = 0
    last = None
    for e in episodes:
        path = prefix + f"chunk-{e[prefix + 'chunk_index']:03d}/file-{e[prefix + 'file_index']:03d}.mp4"
        start, length = plan.get(path, (cursor, 0))
        end = length + e["length"]
        if (
            (path in plan and path != last)
            or cursor != e["dataset_from_index"]
            or start + end != e["dataset_to_index"]
        ):
            raise ValueError(f"non-contiguous video {path}")
        for side, tick in (("from", length), ("to", end)):
            if not math.isclose(e[prefix + side + "_timestamp"] * fps, tick, rel_tol=0, abs_tol=1e-6):
                raise ValueError(f"wrong {side} time for {path}")
        plan[path] = (start, end)
        cursor = start + end
        last = path
    return plan


def check_pts(pts, time_base, fps, tick):
    if pts is None or time_base is None or pts * time_base.numerator * fps != tick * time_base.denominator:
        raise ValueError(f"expected PTS at tick {tick}, got {pts} × {time_base}")


def history_indices(start, stop, ticks, fps):
    """Ask for current and five earlier 1 Hz observations within one episode, oldest first."""
    if ticks.ndim != 1 or ticks.dtype != torch.long or start < 0 or stop <= start or fps <= 0:
        raise ValueError("bad episode or query ticks")
    indices = ticks[:, None] - fps * torch.arange(5, -1, -1)
    if (indices < start).any() or (indices >= stop).any():
        raise ValueError("not enough history in this episode")
    return indices


def _decode(path, output, fps, codec):
    import av
    import numpy as np

    previous = None
    repeats = 0
    count = 0
    with av.open(str(path)) as container:
        (stream,) = container.streams.video
        if (stream.width, stream.height, stream.average_rate, stream.codec_context.codec.canonical_name) != (
            640,
            480,
            fps,
            codec,
        ):
            raise ValueError(f"unexpected stream parameters {path}")
        stream.thread_count = 3
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            check_pts(frame.pts, frame.time_base, fps, count)
            if count >= len(output) or (frame.width, frame.height, frame.format.name) != (
                640,
                480,
                "yuv420p",
            ):
                raise ValueError(f"unexpected decoded frame {path} {count}")
            plane = frame.planes[0]
            luma = (
                np.frombuffer(plane, dtype=np.uint8, count=480 * plane.line_size)
                .reshape(480, -1)[:, :640]
                .tobytes()
            )
            repeats += luma == previous
            previous = luma
            small = frame.reformat(16, 12, "rgb24", interpolation="AREA").to_ndarray()
            output[count, :, 2:14, :] = small.transpose(2, 0, 1)
            count += 1
        if count != len(output):
            raise ValueError(f"{path} truncated video {count}/{len(output)}")
        return dict(
            frames=count,
            first_pts=0,
            last_pts=frame.pts,
            time_base=str(frame.time_base),
            codec=codec,
            adjacent_equal_luma=repeats,
        )


def read_recording(root: Path, name: str):
    """Strict offline read. One data shard per release, independent video boundaries per camera."""
    from concurrent.futures import ThreadPoolExecutor
    from hashlib import sha256

    import av
    import pyarrow
    import pyarrow.parquet as pq

    info = json.loads((root / "meta/info.json").read_text())
    features = info["features"]
    validate_joints(features, name)
    fps = FPS[name]
    cameras = CAMERAS[name]
    if (info["codebase_version"], info["fps"], info["total_tasks"]) != ("v3.0", fps, 1):
        raise ValueError("unexpected LeRobot release, fps or task count")
    episodes = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    tasks = pq.read_table(root / "meta/tasks.parquet").to_pylist()
    (task,) = tasks
    if task["task_index"] != 0 or not task["task"] or len(episodes) != info["total_episodes"]:
        raise ValueError("wrong task or episode count")
    for e in episodes:
        if (e["data/chunk_index"], e["data/file_index"], e["tasks"]) != (0, 0, [task["task"]]):
            raise ValueError("unexpected data shard or task")
    table = pq.read_table(root / "data/chunk-000/file-000.parquet")
    if len(table) != info["total_frames"]:
        raise ValueError("wrong total frame count")
    rows = {}
    for key in table.column_names:
        column = table[key].combine_chunks()
        if key in ("action", STATE):
            if column.null_count or not pyarrow.types.is_fixed_size_list(column.type):
                raise ValueError("invalid vector column")
            tensor = torch.tensor(column.values.to_numpy()).view(len(table), -1)
        else:
            tensor = torch.tensor(column.to_numpy())
        rows[key] = tensor
    error = validate_rows(rows, episodes, fps, len(JOINTS[name]))
    rgb = torch.zeros((len(table), len(cameras), 3, 16, 16), dtype=torch.uint8)
    jobs = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for slot, camera in enumerate(cameras):
            meta = features[f"observation.images.{camera}"]["info"]
            if [meta["video." + k] for k in ("fps", "width", "height", "channels")] != [fps, 640, 480, 3]:
                raise ValueError(f"unexpected metadata for {camera}")
            for file, (start, length) in video_plan(episodes, camera, fps).items():
                target = rgb[start : start + length, slot].numpy()
                job = pool.submit(_decode, root / file, target, fps, meta["video.codec"])
                jobs[file] = (start, job)
        videos = {file: dict(first_row=start, **job.result()) for file, (start, job) in jobs.items()}
    report = dict(
        robot=info["robot_type"],
        task=task["task"],
        episodes=len(episodes),
        frames=len(table),
        fps=fps,
        cameras=cameras,
        joint_names=JOINTS[name],
        videos=videos,
        max_parquet_rounding_s=error,
        rgb_shape=list(rgb.shape),
        rgb_sha256=sha256(rgb.numpy()).hexdigest(),
        av=av.__version__,
        pyarrow=pyarrow.__version__,
    )
    return Recording(episodes, rows, rgb, report)

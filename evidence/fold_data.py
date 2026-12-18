"""Pinned HandUMI calibration and ten in-distribution episode checks, no robot API."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import torch

from evidence.openarm_replay import ensure_file
from pi1.fold_arm import FoldArm

SOURCES = json.loads(Path(__file__).with_name("fold_sources.json").read_text())
SIDES = ("left", "right")
TASK = "Fold the yellow towel"
NAMES = [
    name
    for s in SIDES
    for name in [*(f"openarm_{s}_joint{j}.pos" for j in range(1, 8)), f"{s}_gripper.width_m"]
]


def source(root, key, fetch=False):
    m = SOURCES[key]
    path = Path(root).expanduser() / m["repo"].split("/")[-1]
    for name, spec in m["files"].items():
        url = f"https://huggingface.co/{m['repo']}/resolve/{m['revision']}/{name}"
        ensure_file(path / name, spec, url if fetch else None)
    return path


def validate(state, action, index, timestamp):
    if (
        not state.is_floating_point()
        or action.shape != state.shape
        or state.ndim != 2
        or state.size(1) != 16
        or len(state) < 2
        or not torch.isfinite(state).all()
        or not torch.isfinite(action).all()
        or not torch.equal(state[1:], action[:-1])
    ):
        raise ValueError("invalid aligned next-frame joint actions")
    if (
        not torch.equal(index, torch.arange(len(state)))
        or timestamp.shape != index.shape
        or not torch.allclose(timestamp.double(), index.double() / 30, atol=2e-6, rtol=0)
    ):
        raise ValueError("unexpected HandUMI frame clock")


def episodes(path):
    import pyarrow.parquet as pq

    meta = json.loads((path / "meta/info.json").read_text())
    if (
        meta["robot_type"] != "openarmv1"
        or meta["fps"] != 30
        or any(meta["features"][key]["names"] != NAMES for key in ("action", "observation.state"))
        or pq.read_table(path / "meta/tasks.parquet").to_pylist() != [dict(task_index=0, task=TASK)]
    ):
        raise ValueError("wrong robot or instruction")
    specs = pq.read_table(path / "meta/episodes/chunk-000/file-000.parquet").slice(0, 10).to_pylist()
    result = []
    for e, m in enumerate(specs):
        if m["episode_index"] != e or m["data/chunk_index"] != 0 or m["data/file_index"] != e:
            raise ValueError("unexpected episode order")
        table = pq.read_table(path / f"data/chunk-000/file-{e:03d}.parquet")

        def field(name):
            return torch.tensor(table[name].to_pylist())

        s, a = field("observation.state"), field("action")
        validate(s, a, field("frame_index"), field("timestamp"))
        if (
            len(s) != m["length"]
            or not (field("episode_index") == e).all()
            or not (field("task_index") == 0).all()
            or not torch.equal(field("index"), torch.arange(m["dataset_from_index"], m["dataset_to_index"]))
        ):
            raise ValueError("episode metadata mismatch")
        result.append((s, a, m))
    return result


def paired_frames(path, records, selections):
    """Decode by true per-video PTS, not by summing episode lengths."""
    import av

    output = {k: {} for k in selections}
    if not output or len(output) != len(selections):
        raise ValueError("need distinct samples")
    for side in SIDES:
        key = "videos/observation.images." + side
        order = {}
        for e, t in selections:
            if not 0 <= e < len(records) or not 0 <= t < len(records[e][0]):
                raise ValueError("invalid query")
            m = records[e][2]
            at = m[key + "/from_timestamp"] * 30 + t
            if (
                m[key + "/file_index"] != 0
                or m[key + "/chunk_index"] != 0
                or abs(at - round(at)) > 1e-3
                or round(at) in order
                or at / 30 >= m[key + "/to_timestamp"]
            ):
                raise ValueError("out-of-range camera mapping")
            order[round(at)] = (e, t)
        with av.open(str(path / key / "chunk-000/file-000.mp4")) as vid:
            for j, f in enumerate(vid.decode(video=0)):
                if f.pts * f.time_base != Fraction(j, 30) or (f.width, f.height) != (640, 480):
                    raise ValueError("wrong video size or presentation time")
                if j in order:
                    output[order.pop(j)][side] = torch.from_numpy(f.to_ndarray(format="rgb24"))
                if not order:
                    break
        if order:
            raise ValueError("missing wrist views")
    return torch.stack([torch.stack([output[k][s] for s in SIDES]) for k in selections])


def mujoco_positions(path, states):
    """Independent forward dynamics engine reading the dataset's joint tree, no meshes or rendering."""
    import mujoco
    import numpy as np

    urdf = ET.parse(path / "meta/calibrations/openarm_v1.urdf")
    root = urdf.getroot()
    for link in root.findall("link"):
        for child in list(link):
            if child.tag in ("visual", "collision"):
                link.remove(child)
    ET.SubElement(
        ET.SubElement(root, "mujoco"),
        "compiler",
        fusestatic="false",
        discardvisual="true",
        balanceinertia="true",
    )
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    names = [[model.joint(f"openarm_{s}_joint{i}").qposadr[0] for i in range(1, 8)] for s in SIDES]
    ids = [model.body(f"openarm_{s}_hand_tcp").id for s in SIDES]
    results = []
    for q in states.numpy():
        data.qpos[names] = q.reshape(2, 8)[:, :7]
        mujoco.mj_kinematics(model, data)
        results.append(data.xpos[ids].copy())
    xyz = np.stack(results)
    table = np.stack([-xyz[..., 1], xyz[..., 0] - 0.306, xyz[..., 2] - 0.400], axis=-1)
    return torch.from_numpy(table)


def characterize(path, records):
    arm = FoldArm()
    states = torch.cat([s.double() for s, _, _ in records])
    pos, _ = arm.forward(states)
    error = (pos - mujoco_positions(path, states)).abs()
    torch.testing.assert_close(error, torch.zeros_like(error), atol=1e-9, rtol=0)
    result = []
    for i, (s, _, _) in enumerate(records):
        tip, _ = arm.forward(s.double())
        closed = s[:, [7, 15]] <= 0.007
        edges = (closed[1:] & ~closed[:-1]).nonzero()
        events = [dict(frame=int(k + 1), side=SIDES[h], tip=tip[k + 1, h].tolist()) for k, h in edges]
        result.append(dict(episode=i, frames=len(s), minimum_z=tip[..., 2].amin(0).tolist(), closing=events))
    return dict(
        scope="HandUMI IK targets, not robot measurements",
        frames=len(states),
        fk_mujoco_max_abs_m=error.max().item(),
        events=result,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--with-policy", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    path = source(args.root, "data", args.fetch)
    if args.with_policy:
        source(args.root, "policy", args.fetch)
    rec = episodes(path)
    result = characterize(path, rec)
    indices = [(i, t) for i, (s, _, _) in enumerate(rec) for t in range(0, len(s) - 49, 30)]
    rgb = paired_frames(path, rec, indices)
    result.update(queries=len(indices), shape=list(rgb.shape), rgb_sha256=sha256(rgb.numpy()).hexdigest())
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result["frames"], result["queries"], result["fk_mujoco_max_abs_m"])


if __name__ == "__main__":
    main()

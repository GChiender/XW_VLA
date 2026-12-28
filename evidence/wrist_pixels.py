"""Independent geometry and image provenance checks. Does not run a policy."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evidence.fold_audit import check
from evidence.fold_data import SIDES, SOURCES
from evidence.fold_lens import yellow
from evidence.fold_regions import prior
from evidence.openarm_replay import ensure_file
from evidence.wrist_timing import EVENTS, REFS, inputs

CALIBRATION = "https://huggingface.co/datasets/NONHUMAN-RESEARCH/yellow-towel-279/raw/3c366b4f05e0574eecd2f2f6c9298cadaf24592d/meta/info.json"
SPEC = dict(size=159133, sha256="7a5cc55d07191d3ab2d1410c53e7520ea652626ae462805bf5c862d34ebb83ac")


def calibration(root, file, fetch):
    import cv2
    import pyarrow.parquet as pq

    ensure_file(file, SPEC, CALIBRATION if fetch else None)
    h = json.loads(file.read_text())["handumi"]
    info = root / SOURCES["data"]["repo"].split("/")[-1] / "meta/info.json"
    current = json.loads(info.read_text())["handumi"]
    rec = h["recording_sessions"][0]["spatial_session_calibration"]
    ref = current["source_provenance"][0]["recording_sessions_source_indices"][0]
    tcp = h["controller_tcp_calibration"]
    check(
        rec["sha256"] == ref["session_calibration_sha256"]
        and rec["spatial_calibration_sha256"] == ref["spatial_calibration_sha256"]
        and all(
            tcp[k] == current["controller_tcp_calibration"][k]
            for k in ("sha256", "controller_to_gripper_tcp")
        ),
        "unmatched calibration",
    )
    raw = REFS["raw"]
    f = root / raw["repo"].split("/")[-1] / next(iter(raw["files"]))
    key = "observation.tracking.workspace_from_device_pose"
    table = pq.read_table(f, columns=[key, "episode_index"]).slice(0, 14799)
    pose = rec["table_from_device"]
    check(
        table["episode_index"][-1].as_py() == 35
        and np.all(np.asarray(table[key].to_pylist()) == pose["translation_m"] + pose["quaternion_xyzw"]),
        "wrong acquisition transform",
    )
    spatial = rec["spatial_calibration"]
    result = {}
    for side in SIDES:
        hand_eye = spatial["controller_camera"][side]
        cam = spatial["cameras"][side]
        frame = hand_eye["controller_from_camera"]
        quat = np.array(frame["quaternion_xyzw"])
        rho = np.linalg.norm(quat[:3])
        rot = cv2.Rodrigues(quat[:3] * (2 * np.arctan2(rho, quat[3]) / rho))[0]
        tip = tcp["controller_to_gripper_tcp"][side]["position"]
        xyz = rot.T @ (np.array(tip) - frame["translation_m"])
        check(
            xyz[2] > 0 and cam["model"] == "fisheye" and cam["resolution"] == [1280, 960], "unexpected camera"
        )
        p, _ = cv2.fisheye.projectPoints(
            xyz.reshape(1, 1, 3),
            np.zeros(3),
            np.zeros(3),
            np.array(cam["matrix"]),
            np.array(cam["distortion"]),
        )
        u, v = (p.flatten() + 0.5) / 4 - 0.5
        check(112 <= u < 208 and 72 <= v < 168, "TCP outside intervention")
        result[side] = dict(
            tcp_xyz_mm=(xyz * 1000).tolist(),
            tcp_uv=[u, v],
            reprojection_rms_px=cam["rms_px"],
            translation_rms_mm=hand_eye["metrics"]["translation_rms_mm"],
        )
    return dict(
        source=CALIBRATION,
        sha256=SPEC["sha256"],
        session=rec["sha256"],
        opencv=cv2.__version__,
        spatial=rec["spatial_calibration_sha256"],
        cameras=result,
    )


@torch.inference_mode()
def measure(root, base, out, file, fetch):
    torch.backends.cuda.matmul.allow_tf32 = False
    regenerated, batches, *_ = inputs(root, base, False)
    _, archive = prior(out / "pass1")
    for name, values in regenerated.items():
        check(np.array_equal(values, archive[name]), "archived input changed: " + name)
    geom = calibration(root, file, fetch)
    rows = []
    for row, batch in zip(regenerated["ids"].tolist(), batches, strict=True):
        e, event, t, lead, donor = row
        # The baseline, donor pair and simulated pair are the only image sources.
        hand = int(event == 2)
        for side in (0, 1):
            target = hand == side
            inner = [
                0,
                3 if target else 0,
                0 if target else 3,
                3,
                3 if target else 0,
                0 if target else 3,
                9 if target else 0,
                9 if target else 0,
                0 if target else 9,
                9,
                0 if target else 9,
                9 if target else 0,
            ]
            outer = [0, inner[1], inner[2], 3, 0, 0, 0, inner[7], inner[8], 9, 9, 9]
            ref = batch[outer, side]
            ref[:, 72:168, 112:208] = batch[inner, side, 72:168, 112:208]
            check(np.array_equal(batch[:, side], ref), "intervention pixel mismatch")
        roi = torch.from_numpy(batch[[0, 3, 9], hand, 72:168, 112:208])
        mae = (roi[1:].float() - roi[0].float()).abs().mean((1, 2, 3))
        rows.append(
            dict(
                episode=e,
                event=EVENTS[event],
                lead=lead,
                t=t,
                donor=donor,
                yellow_px=yellow(roi).sum((1, 2)).tolist(),
                rgb_mae=mae.tolist(),
            )
        )
    result = dict(
        calibration=geom,
        image_count=len(rows) * 12 * 2,
        yellow_order=["recorded", "donor", "sim"],
        mae_vs_recorded=["donor", "sim"],
        rows=rows,
    )
    with (out / "pixels.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "base", "out", "file"):
        p.add_argument(name, type=Path)
    p.add_argument("--fetch", action="store_true")
    measure(**vars(p.parse_args()))

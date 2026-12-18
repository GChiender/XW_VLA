"""Sensitivity to replacing the centre or its complement on one wrist only."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from evidence.fold_audit import check
from evidence.fold_data import TASK, episodes, source, paired_frames
from evidence.fold_wrists import MODES, DRAWS, digest, score, windows

LABELS = ("recorded", "render_centre", "render_surround", "render_whole_target")


def regions(real, rendered, hand):
    if hand not in (0, 1) or any(
        x.shape != (2, 240, 320, 3) or x.dtype != torch.uint8 for x in (real, rendered)
    ):
        raise ValueError("aligned calibrated RGB observations required")
    out = real.repeat(4, 1, 1, 1, 1)
    out[2:, hand] = rendered[hand]
    centre = (slice(72, 168), slice(112, 208))
    out[1, hand][centre] = rendered[hand][centre]
    out[2, hand][centre] = real[hand][centre]
    return out


def reductions(archive):
    # Keep the same four-column scoring routine, then apply the spatial labels.
    out = score(archive)
    mappings = [*out["summary"].values(), *(row["results"] for row in out["rows"])]
    for m in mappings:
        renamed = {k: m[v] for k, v in zip(LABELS, MODES, strict=True)}
        m.clear()
        m.update(renamed)
    return out


def prior(path):
    report = json.loads((path / "report.json").read_text())
    data = path / "samples.npz"
    check(sha256(data.read_bytes()).hexdigest() == report["sha256"], "archive checksum")
    with np.load(data, allow_pickle=False) as f:
        fields = dict(f)
    check({k: digest(v) for k, v in fields.items()} == report["digests"], "array checksum")
    return report, fields


@torch.inference_mode()
def run(root, source_folder, out, compare=None):
    from pi1.cloth4090 import LiveCloth
    from pi1.fold_arm import FoldArm
    from pi1.fold_camera import wrist
    from evidence.fold_loop import SCENES
    from evidence.fold_policy import Client

    if out.exists():
        raise FileExistsError(out)
    torch.backends.cuda.matmul.allow_tf32 = False
    ref, a = prior(source_folder)
    check(ref["modes"] == list(MODES) and ref["n"] == 640, "wrong original study")
    path = source(root, "data")
    rec = episodes(path)
    ids = [(i, *w) for i, (q, _, _) in enumerate(rec) for w in windows(q)]
    check(np.array_equal(ids, a["ids"]), "different events")
    for j, (episode, side, t, lead) in enumerate(ids):
        q, actions, _ = rec[episode]
        check(
            np.array_equal(q[t], a["state"][j]) and np.array_equal(actions[t : t + 25], a["target"][j]),
            "wrong target",
        )
    actual = paired_frames(path, rec, [(e, t) for e, _, t, _ in ids])
    actual = actual.reshape(len(ids), 2, 240, 2, 320, 2, 3).float().mean((3, 5)).round().byte()
    q = torch.from_numpy(a["state"]).cuda()
    scene = LiveCloth(len(ids), seed=712457, device="cuda:0", **SCENES["flat"])
    virtual = wrist(scene.mesh, *FoldArm().forward(q), q[:, [7, 15]], side=240).cpu()
    prediction, views = [], []
    with Client(root) as worker:
        check(worker.meta == ref["model"], "model changed")
        for j, (_, side, _, _) in enumerate(ids):
            rgb = regions(actual[j], virtual[j], side).numpy()
            hashes = np.array([[digest(img) for img in pair] for pair in rgb], dtype="S64")
            check(
                np.array_equal(hashes[[0, 3]], a["views"][j, [0, 1 + side]])
                and np.all(hashes[:, 1 - side] == hashes[0, 1 - side]),
                "different input",
            )
            views.append(hashes)
            result = worker.predict(
                np.tile(a["state"][j], (4 * DRAWS, 1)),
                np.tile(rgb, (DRAWS, 1, 1, 1, 1)),
                [TASK] * (4 * DRAWS),
                np.repeat(a["seeds"][j], 4).tolist(),
            )
            check((result["tokens"] == a["tokens"][j]).all(), "state token changed")
            commands = result["actions"].reshape(DRAWS, 4, 50, 16)
            check(
                digest(commands[:, [0, 3]]) == digest(a["prediction"][j][:, [0, 1 + side]]),
                "anchor predictions differ",
            )
            prediction.append(commands)
    a.update(views=np.stack(views), prediction=np.stack(prediction))
    report = dict(
        model=worker.meta,
        modes=list(LABELS),
        scope="paired offline spatial substitutions",
        n=640,
        anchor_queries=320,
        source_sha256=ref["sha256"],
        digests={k: digest(v) for k, v in a.items()},
        **reductions(a),
    )
    if compare:
        old, b = prior(compare)
        check({k: v for k, v in old.items() if k != "sha256"} == report, "changed repeated result")
        check(all(x.shape == b[k].shape and x.dtype == b[k].dtype for k, x in a.items()), "archive shape")
        report["matches_archive"] = old["sha256"]
    out.mkdir(parents=True, exist_ok=False)
    data = out / "samples.npz"
    np.savez_compressed(data, **a)
    report["sha256"] = sha256(data.read_bytes()).hexdigest()
    with (out / "report.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print("region substitution", report["n"], report["sha256"], report.get("matches_archive"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--wrists", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compare", type=Path)
    args = p.parse_args()
    run(args.root, args.wrists, args.out, args.compare)

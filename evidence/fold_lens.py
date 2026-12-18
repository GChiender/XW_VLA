"""Pick a virtual mount using early-frame yellow silhouettes. No policy queries."""

import argparse
from hashlib import sha256
import itertools
import json
from pathlib import Path
import torch

from pi1.fold_arm import FoldArm
from pi1.fold_camera import wrist
from pi1.cloth4090 import LiveCloth
from evidence.fold_data import source, episodes, paired_frames
from evidence.fold_loop import SCENES


def yellow(rgb):
    r, g, b = rgb.float().unbind(-1)
    return (r > 125) & (g > 135) & (g - b > 74) & (r - b > 60) & ((g - r).abs() < 82)


def overlap(recording, render):
    area = recording.sum((-2, -1))
    if not (area > 0).all():
        raise ValueError("no reference towel visible")
    return (recording & render).sum((-2, -1)) / (recording | render).sum((-2, -1))


def compare(root):
    path = source(root, "data")
    data = episodes(path)
    pairs = []
    for i, (q, _, _) in enumerate(data):
        closed = q[:, [7, 15]] <= 0.007
        edge = closed[1:] & ~closed[:-1]
        left, right = [int(col.nonzero()[0]) + 1 for col in edge.T]
        pairs.extend((i, t) for t in [0, right // 2, 9 * right // 10, right, (left + right) // 2, left])
    truth = paired_frames(path, data, pairs)
    rgb = truth[:, :, 2::5, 2::5].contiguous()
    mask = yellow(rgb.cuda())
    q = torch.stack([data[i][0][t] for i, t in pairs]).cuda()
    arm = FoldArm()
    tip, rot = arm.forward(q)
    mesh = LiveCloth(len(q), device="cuda:0", **SCENES["flat"]).mesh

    def score(mount):
        sim = wrist(mesh, tip, rot, q[:, [7, 15]], side=96, mount=mount)
        return overlap(mask, yellow(sim)).reshape(len(data), 6, 2).mean(1).cpu()

    original = score(None)
    choices = list(
        itertools.product(
            [0.095, 0.115, 0.135, 0.155, 0.175, 0.195], [0.40, 0.54, 0.68, 0.82, 0.96], [-0.06, 0.0, 0.06]
        )
    )
    # Same scale/pose of sheet throughout. No parameters selected on records 3-9.
    scores = torch.stack([score([choice] * 2) for choice in choices])
    selected = scores[:, :3].mean(1).argmax(0)
    mount = [choices[j] for j in selected.tolist()]
    updated = score(mount)
    return dict(
        protocol="yellow mask IoU on six early frames, equal episodes, grid chosen on 0..2",
        development=[0, 1, 2],
        view_check=list(range(3, 10)),
        pairs=pairs,
        rgb_sha256=sha256(rgb.numpy()).hexdigest(),
        camera=mount,
        grid=choices,
        development_scores=scores[:, :3].mean(1).tolist(),
        initial=original.tolist(),
        updated=updated.tolist(),
        before=original[3:].mean(0).tolist(),
        after=updated[3:].mean(0).tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = compare(args.root)
    print(result["camera"], result["before"], result["after"])
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)

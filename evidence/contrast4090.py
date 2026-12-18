"""Separate luminance experiment. Does not modify the RGB-only reconstruction."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from pi1.cloth4090 import simulate
from pi1.cloth_view import render
from pi1.sim4090 import initial_camera, plan, sightline
from evidence.simweaver4090 import load_demos, stats, SEEDS


def gray(im):
    return cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)


def trial(images, seed, device, guard):
    original = [gray(x) for x in images]
    n = len(original)
    poses = [sightline(x, luminance=True, check_support=guard) for x in original]
    ok = torch.tensor([p is not None for p in poses], device=device)
    coords = torch.tensor([p if p is not None else [0.0, 0.0, 0.0] for p in poses], device=device)
    action = plan(coords, 80)
    action["closed"][~ok] = False
    scene = simulate(n, device=device, seed=seed, replay=action)
    measures = stats(scene)
    cut = np.stack(original)
    cut[:, :, : cut.shape[2] // 2] = 0
    return dict(
        seed=seed,
        n=n,
        color_accept_on_gray=sum(sightline(x) is not None for x in original),
        gray_abstentions=torch.where(~ok)[0].tolist(),
        gray_two_pin=int(scene["attached"].all(2).any(1).sum()),
        gray_pair_gap_m=measures["pair_gap_m"]["mean"],
        gray_corner_gap_m=measures["corner_gap_m"]["mean"],
        accepted_half_hidden=[
            i for i, x in enumerate(cut) if sightline(x, luminance=True, check_support=guard) is not None
        ],
        accepted_empty=sum(
            sightline(np.full_like(original[0], g), luminance=True, check_support=guard) is not None
            for g in (0, 128, 255)
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--guard", action="store_true")
    args = ap.parse_args()
    meta, tensors = load_demos(args.dataset)
    if meta["side"] != 192 or meta["batch_per_seed"] != 100:
        raise ValueError("expected original 200 demonstrations")
    data = tensors["initial_rgb"].numpy()
    result = dict(
        guard=args.guard,
        original=[trial(x, s, "cuda:0", args.guard) for x, s in zip(np.split(data, 2), SEEDS, strict=True)],
        heldout=[],
    )
    for seed in (412019, 415027, 492035, 492041) if args.guard else (412019, 415027):
        initial = initial_camera(simulate(100, device="cuda:0", seed=seed))
        ims = render(initial, side=192, seed=seed + 83)[:, 0, 0].cpu().numpy()
        result["heldout"].append(trial(ims, seed, "cuda:0", args.guard))
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result)

"""Deliberately near-contact proposals on each edge of the synthetic table."""

import argparse
import json

import torch

from .action_check import _select, _spots, detour, peak_detour, peak_spots, quantized_detour
from .data import render


def _images(objects, state):
    rgb = render(objects, state[:, None])[:, 0]
    return {"float": rgb, "8bit": (rgb * 255).round() / 255}


def grid():
    coordinates = torch.linspace(-0.95, 0.95, 191)
    points = torch.cartesian_prod(coordinates, coordinates)
    errors = {}
    for rows in points.split(512):
        objects = torch.stack([rows, -rows], dim=1)
        for kind, rgb in _images(objects, torch.zeros_like(rows)).items():
            for name, locate in (("centroid", _spots), ("peak", peak_spots)):
                xy, ok = locate(rgb)
                if not ok.all():
                    raise RuntimeError("unusable image on the calibration grid")
                errors.setdefault(kind + "_" + name, []).append((xy - objects).norm(dim=-1).amax(1))
    stats = dict(positions=len(points), spacing=0.01)
    for name, batches in errors.items():
        e = torch.cat(batches)
        stats[name] = dict(maximum=float(e.max()), mean=float(e.mean()))
    return stats


def _proposals(samples, seed):
    # The wrong marker is 0.90..0.95 along a normal to one edge. The proposal
    # moves parallel to that edge and ends at radius 0.18 +/- 0.002.
    rng = torch.Generator().manual_seed(seed)
    x, y, delta, offset = torch.rand(4, samples, generator=rng)
    x = 0.8 * x - 0.4
    y = 0.9 + 0.05 * y
    radius = 0.178 + delta * 0.004
    offset = 0.09 * offset - 0.045
    wrong = torch.stack((x, y), 1)
    desired = torch.stack((-x, -y), 1)
    dest = torch.stack([x - (radius.square() - offset.square()).sqrt(), y + offset], 1)
    start = dest - torch.tensor([0.28, 0.0])
    edge = torch.arange(samples) % 4

    def orient(point):
        rotated = torch.where((edge % 2 == 0)[:, None], point, point.flip(1))
        return torch.where((edge >= 2)[:, None], -rotated, rotated)

    state = orient(start)
    command = 2 * (orient(dest) - state)
    target = torch.randint(2, (samples,), generator=rng)
    objects = torch.stack((orient(wrong), orient(desired)), 1)
    objects = torch.where(target[:, None, None] == 1, objects, objects.flip(1))
    return objects, target, state, command, orient(wrong)


def _buffer(rgb, state, command, target):
    return _select(state, command, target, True, peak_spots(rgb), 0.181)


def boundary(*, samples, seed):
    if samples < 1:
        raise ValueError("expected positive sample count")
    objects, target, state, command, wrong = _proposals(samples, seed)
    if (state.abs() > 1).any() or ((state + 0.5 * command).abs() > 1).any():
        raise RuntimeError("invalid synthetic motion")
    # Original segment ends at its nearest point. This is separate from the guard.
    unsafe = (state + 0.5 * command - wrong).norm(dim=1) <= 0.18
    stats = dict(seed=seed, samples=samples, unsafe=int(unsafe.sum()), safe=int((~unsafe).sum()))
    for begin in range(0, samples, 512):
        idx = slice(begin, begin + 512)
        x, u, t = state[idx], command[idx], target[idx]
        for kind, rgb in _images(objects[idx], x).items():
            guards = {"centroid": detour, "peak": peak_detour, "buffer": _buffer}
            if kind == "8bit":
                guards["interval"] = quantized_detour
            for name, guard in guards.items():
                accepted = guard(rgb, x, u, t)
                kept = (accepted == u).all(1)
                still_hits = (x + 0.5 * accepted - wrong[idx]).norm(dim=1) <= 0.18
                result = stats.setdefault(kind, {}).setdefault(
                    name, dict(missed=0, unnecessary=0, wrong_after=0, held=0, first_miss=None)
                )
                missed = kept & unsafe[idx]
                result["missed"] += int(missed.sum())
                result["unnecessary"] += int((~kept & ~unsafe[idx]).sum())
                result["wrong_after"] += int(still_hits.sum())
                result["held"] += int((accepted == 0).all(1).sum())
                if result["first_miss"] is None and missed.any():
                    result["first_miss"] = begin + int(torch.where(missed)[0][0])
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=6719023)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    report = dict(
        torch=str(torch.__version__),
        grid=grid(),
        clearance=dict(centroid=0.18, peak=0.180001, buffer=0.181, interval="0.18 + per-image error"),
        edge=boundary(samples=args.samples, seed=args.seed),
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

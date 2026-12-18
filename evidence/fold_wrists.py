"""Paired wrist substitutions only at recorded states. No trajectory is executed."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from evidence.fold_data import TASK, SIDES, paired_frames, episodes, source
from pi1.fold_arm import FoldArm


MODES = ("recorded", "render_left", "render_right", "render_both")
LEADS = (13, 32)
WIDTH = 0.007
DRAWS = 4


def windows(q):
    """Return side, observation index and lead to its first target closure."""
    if q.ndim != 2 or q.size(1) != 16 or q.size(0) < 2 or not q.is_floating_point() or not q.isfinite().all():
        raise ValueError("invalid recorded sequence")
    rows = []
    for side, width in enumerate((7, 15)):
        closed = q[:, width] <= WIDTH
        edges = (closed[1:] & ~closed[:-1]).nonzero().flatten()
        if not len(edges):
            raise ValueError("no closure")
        t = int(edges[0]) + 1
        if t < max(LEADS) or t - min(LEADS) + 25 >= len(q) or closed[t - max(LEADS) : t].any():
            raise ValueError("incomplete or ambiguous observation window")
        rows.extend((side, t - lead, lead) for lead in LEADS)
    return rows


def pairs(real, sim):
    if (
        real.ndim != 4
        or real.size(0) != 2
        or real.size(-1) != 3
        or real.shape != sim.shape
        or real.dtype != torch.uint8
        or sim.dtype != torch.uint8
    ):
        raise ValueError("expected two aligned RGB pairs")
    return torch.stack([real, torch.stack([sim[0], real[1]]), torch.stack([real[0], sim[1]]), sim])


def measure(prediction, target, side, lead):
    """The first predicted sample refers to recording time t+1, never t."""
    if (
        prediction.ndim != 3
        or not prediction.size(0)
        or prediction.shape[1:] != (50, 16)
        or target.shape != (25, 16)
        or side not in (0, 1)
        or lead not in LEADS
        or not prediction.is_floating_point()
        or not target.is_floating_point()
        or not prediction.isfinite().all()
        or not target.isfinite().all()
    ):
        raise ValueError("invalid wrist intervention")
    idx = 8 * side + 7
    truth = (target[:, idx] <= WIDTH).nonzero().flatten()
    if (int(truth[0]) + 1 if len(truth) else None) != (lead if lead <= 25 else None):
        raise ValueError("reference misalignment")
    edge = prediction[:, :25, idx] <= WIDTH
    first = [
        i + 1 if valid else None for valid, i in zip(edge.any(1).tolist(), edge.long().argmax(1).tolist())
    ]
    offset = [None if i is None else i - lead for i in first]
    if lead > 25:
        return dict(first=first, offset=offset, within=None, tip_mm=None, gap_mm=None)
    arm = FoldArm()
    actual = prediction[:, lead - 1]
    ref = target[lead - 1]
    tip = arm.forward(actual)[0][:, side] - arm.forward(ref)[0][side]
    return dict(
        first=first,
        offset=offset,
        within=[d is not None and abs(d) <= 5 for d in offset],
        tip_mm=(1000 * tip.norm(dim=-1)).tolist(),
        gap_mm=(1000 * (actual[:, idx] - ref[idx]).abs()).tolist(),
    )


def digest(arr):
    return sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def score(arrays):
    ids, target, pred = (arrays[k] for k in ("ids", "target", "prediction"))
    expected = [(e, s, k) for e in range(10) for s in range(2) for k in LEADS]
    if (
        ids.shape != (40, 4)
        or [tuple(map(int, row[[0, 1, 3]])) for row in ids] != expected
        or pred.shape != (40, DRAWS, 4, 50, 16)
        or target.shape != (40, 25, 16)
    ):
        raise ValueError("incomplete or permuted design")
    rows = []
    for j, (episode, side, frame, lead) in enumerate(ids.tolist()):
        scores = {
            name: measure(torch.as_tensor(pred[j, :, k]), torch.as_tensor(target[j]), side, lead)
            for k, name in enumerate(MODES)
        }
        rows.append(dict(episode=episode, hand=SIDES[side], frame=frame, lead=lead, results=scores))
    summary = {}
    for hand in SIDES:
        roll = {}
        for mode in MODES:

            def flat(lead, field, mode=mode):
                return [
                    value
                    for row in rows
                    if row["hand"] == hand and row["lead"] == lead
                    for value in row["results"][mode][field]
                ]

            clean = np.asarray(flat(13, "within", MODES[0]))
            hits = np.asarray(flat(13, "within"))
            offsets = [v for v in flat(13, "offset") if v is not None]
            errors = np.array(flat(13, "tip_mm"))
            deltas = errors - np.array(flat(13, "tip_mm", MODES[0]))
            roll[mode] = dict(
                n=len(hits),
                within=int(hits.sum()),
                closures=len(offsets),
                no_close=len(hits) - len(offsets),
                median_delta_frames=float(np.median(offsets)) if offsets else None,
                premature=sum(v is not None for v in flat(32, "first")),
                lost=int((clean & ~hits).sum()),
                gained=int((~clean & hits).sum()),
                mean_tip_mm=float(errors.mean()),
                mean_width_mm=float(np.mean(flat(13, "gap_mm"))),
                paired_tip_delta_by_episode_mm=deltas.reshape(-1, DRAWS).mean(1).tolist(),
            )
        summary[hand] = roll
    return dict(summary=summary, rows=rows)


@torch.inference_mode()
def sample(root):
    from pi1.cloth4090 import LiveCloth
    from pi1.fold_camera import wrist
    from evidence.fold_policy import Client
    from evidence.fold_loop import SCENES

    path = source(root, "data")
    records = episodes(path)
    ids = [(e, *window) for e, (q, _, _) in enumerate(records) for window in windows(q)]
    selections = list(dict.fromkeys((e, t) for e, _, t, _ in ids))
    real = paired_frames(path, records, selections)
    real = real.reshape(len(selections), 2, 240, 2, 320, 2, 3).float().mean((3, 5)).round().byte()
    state = torch.stack([records[e][0][t] for e, _, t, _ in ids])
    target = torch.stack([records[e][1][t : t + 25] for e, _, t, _ in ids])
    q = state.cuda()
    scene = LiveCloth(len(ids), seed=712457, device="cuda:0", **SCENES["flat"])
    rendered = wrist(scene.mesh, *FoldArm().forward(q), q[:, [7, 15]], side=240).cpu()
    seeds = np.arange(52170000, 52170000 + len(ids) * DRAWS).reshape(-1, DRAWS)
    predictions, tokens, views = [], [], []
    with Client(root) as worker:
        for j, (e, _, t, _) in enumerate(ids):
            rgb = pairs(real[selections.index((e, t))], rendered[j]).numpy()
            views.append([[digest(left), digest(right)] for left, right in rgb])
            result = worker.predict(
                state[j].repeat(4 * DRAWS, 1).numpy(),
                np.tile(rgb, (DRAWS, 1, 1, 1, 1)),
                [TASK] * (4 * DRAWS),
                np.repeat(seeds[j], 4).tolist(),
            )
            token = result["tokens"]
            if not np.all(token == token[:1]):
                raise ValueError("state/instruction tokens diverged")
            tokens.append(token[0])
            predictions.append(result["actions"].reshape(DRAWS, 4, 50, 16))
        meta = worker.meta
    return dict(
        ids=np.array(ids),
        target=target.numpy(),
        state=state.numpy(),
        seeds=seeds,
        views=np.array(views, dtype="S64"),
        tokens=np.stack(tokens),
        prediction=np.stack(predictions),
    ), meta


def run(root, out, compare=None):
    if out.exists():
        raise FileExistsError(out)
    torch.backends.cuda.matmul.allow_tf32 = False
    if "RTX 4090" not in torch.cuda.get_device_name(0):
        raise ValueError("expected the same GPU")
    a, meta = sample(root)
    report = dict(
        model=meta,
        scope="paired offline queries on 10 training episodes",
        modes=MODES,
        n=int(np.prod(a["prediction"].shape[:3])),
        digests={k: digest(v) for k, v in a.items()},
        **score(a),
    )
    if compare is not None:
        previous = json.loads((compare / "report.json").read_text())
        data = compare / "samples.npz"
        if (
            sha256(data.read_bytes()).hexdigest() != previous["sha256"]
            or any(report[k] != previous[k] for k in ("model", "n", "digests", "rows", "summary", "scope"))
            or list(MODES) != previous["modes"]
        ):
            raise ValueError("independent re-run changed")
        with np.load(data, allow_pickle=False) as original:
            if set(a) != set(original.files) or any(
                v.dtype != original[k].dtype
                or v.shape != original[k].shape
                or digest(v) != digest(original[k])
                for k, v in a.items()
            ):
                raise ValueError("saved archive differs")
        report["matches_archive"] = previous["sha256"]
    out.mkdir(parents=True, exist_ok=False)
    data = out / "samples.npz"
    np.savez_compressed(data, **a)
    report["sha256"] = sha256(data.read_bytes()).hexdigest()
    with (out / "report.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print("wrist substitution", report["n"], report["sha256"], report.get("matches_archive"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compare", type=Path)
    args = p.parse_args()
    run(args.root, args.out, args.compare)

"""New appearance-only interventions; retain all older cameras and metrics."""

import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from evidence.fold_audit import check, validate_trace, replay_physics
from evidence.fold_data import TASK, episodes, source, paired_frames, SOURCES
from evidence.fold_lens import yellow
from evidence.fold_loop import SCENES, record
from evidence.fold_policy import Client
from evidence.fold_quality import load, quality
from evidence.fold_regions import prior
from evidence.fold_summary import edge_stats, rollup, compare
from evidence.fold_wrists import measure, digest, DRAWS
from pi1.cloth4090 import LiveCloth
from pi1.fold_arm import FoldArm
from pi1.fold_camera import wrist
from pi1.fold_env import rollout, fold_scores
from pi1.fold_optics import MODES, camera, expose


def compare_trace(a, b):
    check(a.keys() == b.keys(), "changed fields")
    for k, v in a.items():
        if k in {"ms", "peak_bytes"}:
            continue
        check(v.dtype == b[k].dtype and v.shape == b[k].shape and digest(v) == digest(b[k]), "changed " + k)


def features(img, ref):
    check(img.shape == ref.shape and img.shape[1:] == (240, 320, 3), "invalid input pair")
    roi = img[:, 72:168, 112:208]
    difference = (img.float() - ref.float()).abs()
    return dict(
        dark_line=(img[:, 125, 116:204].amax(-1) < 60).sum(1).tolist(),
        yellow=yellow(roi).sum((-1, -2)).tolist(),
        centre_mae=difference[:, 72:168, 112:208].mean((1, 2, 3)).tolist(),
        upper_mae=difference[:, :72].mean((1, 2, 3)).tolist(),
    )


def optics(worker, folder, records, base, out):
    ref, a = prior(base / "wrists")
    check(ref["model"] == worker.meta and ref["modes"][-1] == "render_both", "model or frames changed")
    ids = a["ids"].tolist()
    views = paired_frames(folder, records, [(e, t) for e, _, t, _ in ids])
    real = views.reshape(len(ids), 2, 240, 2, 320, 2, 3).float().mean((3, 5)).round().byte()
    for j, (e, side, t, lead) in enumerate(ids):
        check([digest(x) for x in real[j]] == [x.decode() for x in a["views"][j, 0]], "recording hash")
        check(
            np.array_equal(records[e][0][t], a["state"][j])
            and np.array_equal(records[e][1][t : t + 25], a["target"][j]),
            "shifted query",
        )
    q = torch.from_numpy(a["state"]).cuda()
    mesh = LiveCloth(len(ids), seed=712457, device="cuda:0", **SCENES["flat"]).mesh
    tips, rot = FoldArm().forward(q)
    opening = q[:, [7, 15]]
    original = wrist(mesh, tips, rot, opening)
    images = torch.stack([expose(original, tips, opening, variant) for variant in MODES], dim=1).cpu()
    i = np.arange(len(ids))
    side = a["ids"][:, 1]
    target = real[i, side]
    visible = {"recorded": features(target, target)}
    for k, name in enumerate(MODES):
        visible[name] = features(images[i, k, side], target)
    predictions = []
    hashes = []
    for j in range(len(ids)):
        # No recorded wrist is provided to the policy, even on the opposite side.
        rgb = images[j].numpy()
        hashes.append(np.array([[digest(v) for v in pair] for pair in rgb], dtype="S64"))
        check(np.array_equal(hashes[-1][0], a["views"][j, 3]), "base wrist render changed")
        result = worker.predict(
            np.tile(a["state"][j], (4 * DRAWS, 1)),
            np.tile(rgb, (DRAWS, 1, 1, 1, 1)),
            [TASK] * (4 * DRAWS),
            np.repeat(a["seeds"][j], 4).tolist(),
        )
        check((result["tokens"] == a["tokens"][j]).all(), "state tokens changed")
        proposals = result["actions"].reshape(DRAWS, 4, 50, 16)
        check(digest(proposals[:, 0]) == digest(a["prediction"][j, :, 3]), "original action differs")
        predictions.append(proposals)
    a.update(prediction=np.stack(predictions), views=np.stack(hashes))
    details = []
    for j, (episode, hand, t, lead) in enumerate(ids):
        values = {
            name: measure(
                torch.from_numpy(a["prediction"][j, :, k]), torch.from_numpy(a["target"][j]), hand, lead
            )
            for k, name in enumerate(MODES)
        }
        details.append(dict(episode=episode, hand=hand, frame=t, lead=lead, conditions=values))
    summary = {}
    for label, start, stop in [("calibration", 0, 3), ("other", 3, 10), ("all", 0, 10)]:
        rows = {}
        for hand, name in enumerate(("left", "right")):
            subset = [
                (j, r) for j, r in enumerate(details) if start <= r["episode"] < stop and r["hand"] == hand
            ]
            view = {}
            for mode, stats in visible.items():
                values = {k: float(np.mean([v[j] for j, r in subset])) for k, v in stats.items()}
                if mode != "recorded":
                    near = [r["conditions"][mode] for j, r in subset if r["lead"] == 13]
                    early = [r["conditions"][mode] for j, r in subset if r["lead"] == 32]
                    values.update(
                        n=len(near) * DRAWS,
                        within=sum(sum(r["within"]) for r in near),
                        closures=sum(s is not None for r in near for s in r["first"]),
                        premature=sum(s is not None for r in early for s in r["first"]),
                        tip_mm=float(np.mean([r["tip_mm"] for r in near])),
                        gap_mm=float(np.mean([r["gap_mm"] for r in near])),
                    )
                view[mode] = values
            rows[name] = view
        summary[label] = rows
    data = out / "samples.npz"
    np.savez_compressed(data, **a)
    report = dict(
        n=640,
        anchor_queries=160,
        sha256=digest(data.read_bytes()),
        source_sha256=ref["sha256"],
        modes=list(MODES),
        model=worker.meta,
        digests={k: digest(v) for k, v in a.items()},
        features=visible,
        rows=details,
        summary=summary,
    )
    with (out / "report.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print("offline", summary["other"], flush=True)


def trial(worker, initial, g, mode, out):
    n = g["batch"]
    spec = SCENES["vary"]
    scene = LiveCloth(n, seed=g["seed"], device="cuda:0", **spec)
    seeds = [g["noise"] + 1000 * i for i in range(n)]
    trace = rollout(
        scene,
        initial.repeat(n, 1).cuda(),
        worker,
        TASK,
        seeds=seeds,
        cycles=g["cycles"],
        stride=g["stride"],
        mode="live",
        shift=0.0,
        side=g["side"],
        camera=partial(camera, mode=mode),
    )
    cfg = dict(
        kind="pi05",
        sensor=None,
        mount=None,
        scene=spec,
        seed=g["seed"],
        noise=seeds,
        mode="live",
        body_mode="live",
        instruction=TASK,
        shift=0.0,
        side=g["side"],
        batch=n,
        cycles=g["cycles"],
        stride=g["stride"],
        model=worker.meta,
        optics=mode,
        sources={k: v["revision"] for k, v in SOURCES.items()},
        device=torch.cuda.get_device_name(),
    )
    record(out, trace, scene, cfg)


def summarize(out, plan, reference):
    rows = {m: [] for m in ("base", "both")}
    changes = 0
    proofs = {}
    report, a = prior(out)
    if reference:
        original, b = prior(reference)
        compare_trace(a, b)
        check(
            {k: v for k, v in report.items() if k != "sha256"}
            == {k: v for k, v in original.items() if k != "sha256"},
            "offline report changed",
        )
    for g in plan:
        for mode in g["cases"]:
            name = g["name"] + "/" + mode
            t, r = load(out / name)
            cfg = r["config"]
            check(
                cfg["optics"] == mode
                and cfg["kind"] == "pi05"
                and cfg["sensor"] is None
                and cfg["seed"] == g["seed"]
                and cfg["model"] == report["model"]
                and cfg["shift"] == 0.0
                and cfg["scene"] == json.loads(json.dumps(SCENES["vary"]))
                and cfg["noise"] == [g["noise"] + 1000 * i for i in range(16)],
                "wrong direct policy",
            )
            validate_trace(t, cfg)
            replay_physics(t, cfg)
            check(
                fold_scores(t, cfg["scene"]["width"], cfg["scene"]["length"]) == r["rows"], "changed outcome"
            )
            if mode == "base":
                first = t
            else:
                for key in ("mesh", "state", "tokens"):
                    check(np.array_equal(t[key][:, 0], first[key][:, 0]), "different initial " + key)
                for key in ("friction", "noise"):
                    check(np.array_equal(t[key], first[key]), "unpaired " + key)
                changes += int((t["sample"][:, 0] != first["sample"][:, 0]).any((1, 2)).sum())
            current = quality(t, r)
            edge_stats(t, current)
            for j, v in enumerate(current):
                rising = t["closed"][j, 1:] & ~t["closed"][j, :-1]
                v.update(
                    group=g["name"],
                    left_closures=int(rising[:, 0].sum()),
                    right_closures=int(rising[:, 1].sum()),
                    limited=int(t["slew"][j].sum()),
                )
            rows[mode].extend(current)
            rec = dict(sha256=r["sha256"], actions=digest(t["sample"]), n=len(current))
            if reference:
                old, info = load(reference / name)
                check(info["config"] == cfg and info["rows"] == r["rows"], "changed simulation")
                compare_trace(t, old)
                rec.update(verified_fields=sorted(set(t) - {"ms", "peak_bytes"}), matches=info["sha256"])
            proofs[name] = rec
    summaries = {}
    for key, data in rows.items():
        check(len(data) == 32, "missing trials")
        summaries[key] = dict(
            **rollup(data),
            **{
                field: sum(v[field] for v in data) for field in ("left_closures", "right_closures", "limited")
            },
        )
    result = dict(
        verified=bool(reference),
        offline_n=report["n"],
        online_queries=4 * 16 * 26,
        changed_initial_proposal=changes,
        trials=proofs,
        rows=rows,
        rollup=summaries,
        paired_both_vs_base=compare(rows["both"], rows["base"]),
    )
    with (out / "summary.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print("scores", result["paired_both_vs_base"], "verified", bool(reference), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compare", type=Path)
    args = p.parse_args()
    if "RTX 4090" not in torch.cuda.get_device_name():
        raise ValueError("incorrect GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_grad_enabled(False)
    plan = json.loads((args.base / "optics.json").read_text())
    check(
        [g["name"] for g in plan] == ["I", "J"]
        and all(
            g["cases"] == ["base", "both"]
            and [g[f] for f in ("batch", "cycles", "stride", "side")] == [16, 26, 25, 240]
            for g in plan
        ),
        "unexpected protocol",
    )
    path = source(args.root, "data")
    rec = episodes(path)
    args.out.mkdir(exist_ok=False)
    with Client(args.root) as worker:
        optics(worker, path, rec, args.base, args.out)
        for g in plan:
            for mode in g["cases"]:
                trial(worker, rec[0][0][0], g, mode, args.out / g["name"] / mode)
    summarize(args.out, plan, args.compare)

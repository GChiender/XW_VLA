"""Direct policy, no controller. Compare two start sets and fixed action refresh schedules."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from evidence.fold_audit import check, validate_trace, replay_physics, rerender
from evidence.fold_data import TASK, SOURCES, episodes, source
from evidence.fold_loop import SCENES, record
from evidence.fold_optics import compare_trace
from evidence.fold_policy import Client
from evidence.fold_quality import load, quality
from evidence.fold_summary import edge_stats, rollup, compare
from evidence.fold_wrists import digest
from pi1.cloth4090 import LiveCloth
from pi1.fold_env import fold_scores, rollout


def starts(mode, offset):
    check(mode in ("common", "varied") and offset in (0, 16), "wrong group")
    if mode == "common":
        return [0] * 16
    return [1 + i % 9 for i in range(offset, offset + 16)]


def check_start(t, q):
    check(np.array_equal(t["state"][:, 0], q), "different initial pose")
    check(not t["held"][:, 0].any(), "initially holding")


def paired(slow, fast):
    check(slow["noise"].shape[1] == 26 and fast["noise"].shape[1] == 65, "wrong clock")
    check(np.array_equal(slow["noise"], fast["noise"][:, :26]), "unpaired noise")
    check(np.array_equal(slow["friction"], fast["friction"]), "different friction")
    for key in ("sample", "tokens", "observed", "provided"):
        check(np.array_equal(slow[key][:, 0], fast[key][:, 0]), "different first " + key)
    for key in ("mesh", "closed", "held", "state", "command", "jaw", "tip"):
        check(np.array_equal(slow[key][:, :11], fast[key][:, :11]), "different prefix " + key)


def events(closed):
    check(
        closed.dtype == np.bool_ and closed.ndim == 2 and closed.shape[1] == 2 and len(closed) > 0,
        "bad gripper log",
    )
    result = {}
    for i, name in enumerate(("left", "right")):
        c = closed[:, i]
        result[name + "_opens"] = int((~c[1:] & c[:-1]).sum())
        result[name + "_closures"] = int((c[1:] & ~c[:-1]).sum())
        result[name + "_ever_open"] = bool((~c).any())
    return result


def config(g, mode, stride, model):
    check(stride in (10, 25) and model["weights"] == 813, "wrong schedule or policy")
    return dict(
        kind="pi05",
        sensor=None,
        mount=None,
        scene=SCENES["vary"],
        seed=g["seed"],
        noise=[g["noise"] + 1000 * i for i in range(16)],
        starts=starts(mode, g["offset"]),
        mode="live",
        body_mode="live",
        instruction=TASK,
        shift=0.0,
        side=240,
        batch=16,
        cycles=650 // stride,
        stride=stride,
        model=model,
        sources={k: v["revision"] for k, v in SOURCES.items()},
    )


def run(initial, worker, cfg, out):
    sim = LiveCloth(16, seed=cfg["seed"], device="cuda:0", **cfg["scene"])
    trace = rollout(
        sim,
        initial.cuda(),
        worker,
        TASK,
        **{k: cfg[k] for k in ("cycles", "stride", "side")},
        seeds=cfg["noise"],
    )
    check_start(trace, initial.numpy())
    record(out, trace, sim, cfg)


def count(rows):
    result = rollup(rows)
    for side in ("left", "right"):
        for event in ("opens", "closures", "ever_open"):
            key = side + "_" + event
            result[key] = sum(int(v[key]) for v in rows)
            result[key + "_scenes"] = sum(bool(v[key]) for v in rows)
        j = int(side == "right")
        result[side + "_near_scenes"] = sum(v["closest_mm"][j] <= 9.0 for v in rows)
        result[side + "_closest_median_mm"] = float(np.median([v["closest_mm"][j] for v in rows]))
    return result


def verify(path, cfg, initial, reference, gpu):
    t, r = load(path)
    check(r["config"] == json.loads(json.dumps(cfg)), "configuration mismatch")
    check_start(t, initial.numpy())
    check(
        t["sample"].shape == (16, cfg["cycles"], 50, 16) and t["state"].shape == (16, 681, 16),
        "bad trace shape",
    )
    validate_trace(t, cfg)
    if gpu:
        replay_physics(t, cfg)
        rerender(t, cfg)
    dims = cfg["scene"]
    check(fold_scores(t, dims["width"], dims["length"]) == r["rows"], "incorrect scores")
    proof = dict(sha256=r["sha256"], queries=16 * cfg["cycles"], actions=digest(t["sample"]))
    if reference:
        saved, ref = load(reference)
        check(r["rows"] == ref["rows"] and r["config"] == ref["config"], "previous result differs")
        compare_trace(t, saved)
        proof.update(matches=ref["sha256"], verified_fields=sorted(set(t) - {"ms", "peak_bytes"}))
    batch = quality(t, r)
    edge_stats(t, batch)
    for i, row in enumerate(batch):
        row.update(group=path.parent.name, episode=cfg["starts"][i], **events(t["closed"][i]))
        check(
            all(len(row["closing_at"][j]) == row[s + "_closures"] for j, s in enumerate(("left", "right"))),
            "closure count differs",
        )
    return t, proof, batch


def summarize(plan, out, initial, model, ref=None, *, gpu=False):
    rows, proofs = {}, {}
    for g in plan:
        start_scene = None
        for mode in ("common", "varied"):
            for stride in (25, 10):
                label = f"{mode}.{stride}"
                name = g["name"] + "/" + label
                cfg = config(g, mode, stride, model)
                t, proofs[name], batch = verify(
                    out / name, cfg, initial[cfg["starts"]], ref / name if ref else None, gpu
                )
                rows.setdefault(label, []).extend(batch)
                if start_scene is None:
                    start_scene = (t["mesh"][:, 0].copy(), t["friction"].copy())
                check(
                    np.array_equal(start_scene[0], t["mesh"][:, 0])
                    and np.array_equal(start_scene[1], t["friction"]),
                    "unmatched scene",
                )
                if stride == 25:
                    slow = t
                else:
                    paired(slow, t)
    check(len(proofs) == 8 and all(len(batch) == 32 for batch in rows.values()), "incomplete matrix")
    counts = {k: count(v) for k, v in rows.items()}
    episode5 = {
        k: count([r for r in v if r["episode"] == 5]) for k, v in rows.items() if k.startswith("varied")
    }
    return dict(
        verified=ref is not None,
        n=sum(len(v) for v in rows.values()),
        queries=sum(r["queries"] for r in proofs.values()),
        trials=proofs,
        rollup=counts,
        cadence_10_vs_25={m: compare(rows[m + ".10"], rows[m + ".25"]) for m in ("common", "varied")},
        episode5=episode5,
        rows=rows,
    )


def readplan(path):
    plan = json.loads(path.read_text())
    check(
        [(g["name"], g["offset"]) for g in plan] == [("K", 0), ("L", 16)]
        and len({g["seed"] for g in plan}) == 2
        and abs(plan[0]["noise"] - plan[1]["noise"]) > 16000,
        "invalid trial plan",
    )
    return plan


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compare", type=Path)
    a = p.parse_args()
    plan = readplan(a.plan)
    if a.out.exists():
        raise FileExistsError(a.out)
    torch.backends.cuda.matmul.allow_tf32 = False
    initial = torch.stack([q[0] for q, _, _ in episodes(source(a.root, "data"))])
    check(initial.shape == (10, 16), "expected ten episodes")
    with Client(a.root) as worker:
        a.out.mkdir(parents=True, exist_ok=False)
        np.save(a.out / "initial.npy", initial.numpy(), allow_pickle=False)
        for g in plan:
            for mode in ("common", "varied"):
                for stride in (25, 10):
                    cfg = config(g, mode, stride, worker.meta)
                    run(initial[cfg["starts"]], worker, cfg, a.out / g["name"] / f"{mode}.{stride}")
    result = summarize(plan, a.out, initial, worker.meta, a.compare, gpu=True)
    with (a.out / "summary.json").open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(result["cadence_10_vs_25"], "verified", result["verified"], flush=True)

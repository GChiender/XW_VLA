"""Paired OpenArm diagnostics. One unit is one complete demonstration, never a single frame."""

import argparse
from collections import defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
import random
from statistics import fmean

from evidence.openarm_replay import SOURCES as DATASETS
from pi1.openarm import CAMERAS, JOINTS
from evidence.openarm_smol import LEAD, MODES, NOISE_SEED, SOURCES, merge, write_report
from evidence.vision_probe import MODEL

ROOT = Path(__file__).resolve().parents[1] / "runs/multiview"
SEED = 736911
DRAWS = 10_000


@lru_cache(maxsize=2)
def samples(n):
    rng = random.Random(SEED)
    return [rng.choices(range(n), k=n) for _ in range(DRAWS)]


def paired(before, after):
    """Candidate minus baseline, in scaled fractions. Do not bootstrap four demonstrations."""
    if (
        not before
        or len(before) != len(after)
        or not all(math.isfinite(x) and x >= 0 for xs in (before, after) for x in xs)
    ):
        raise ValueError("need paired finite nonnegative episode errors")
    d = [b - a for a, b in zip(before, after, strict=True)]
    ci = None
    if len(d) >= 10:
        values = sorted(fmean(map(d.__getitem__, sample)) for sample in samples(len(d)))
        ci = [values[249], values[9749]]  # inverse empirical CDF, ranks 250 and 9750
    return dict(
        n=len(d),
        lower=sum(x < 0 for x in d),
        tied=d.count(0),
        higher=sum(x > 0 for x in d),
        before=fmean(before),
        after=fmean(after),
        delta=fmean(d),
        ci95=ci,
    )


def subset(ids, keep, errors):
    groups = defaultdict(list)
    for i, (episode, valid) in enumerate(zip(ids, keep, strict=True)):
        if valid:
            groups[episode].append(i)
    if not groups or not errors or any(len(x) != len(ids) for x in errors.values()):
        raise ValueError("empty or incomplete query group")
    mean = {k: fmean(fmean(xs[i] for i in slots) for slots in groups.values()) for k, xs in errors.items()}
    return dict(queries=sum(keep), episodes=len(groups), mean=mean)


def axes(mae, scale):
    if (
        len(scale) != 16
        or len(mae) != 16
        or min(scale) <= 0
        or not all(math.isfinite(x) and x >= 0 for x in [*mae, *scale])
    ):
        raise ValueError("invalid joint or gripper axis statistics")
    z = [v / d for v, d in zip(mae, scale, strict=True)]
    return dict(arm=fmean(z[:14]), right=z[14], left=z[15], grippers=fmean(z[14:]))


def validate_retrieval(key, phase, report):
    """Recover exact admissible rows from pinned metadata, not from another estimate."""
    src = DATASETS[key]
    lengths, fps = src["episode_lengths"], src["fps"]
    cut = len(lengths) * 3 // 5
    history = 6 if phase == "late" else 1
    lead = fps // 2
    ref, test = set(), []
    start = 0
    for i, length in enumerate(lengths):
        rows = range(start + (history - 1) * fps, start + length - lead, lead)
        if i < cut:
            ref.update(rows)
        else:
            test.extend(rows)
        start += length
    protocol = dict(
        reference_episodes=cut,
        test_episodes=len(lengths) - cut,
        lead_ticks=lead,
        reference_windows=len(ref),
        queries=len(test),
        history=history,
        query_rows=test,
    )
    if any(report.get(k) != v for k, v in protocol.items()):
        raise ValueError("reference and query schedules differ from the pinned episodes")
    cameras = CAMERAS[key]
    methods = {*cameras, *("without_" + cam for cam in cameras), "state", "all", "pixels", "state_and_all"}
    if history > 1:
        methods.update(("history", "stale"))
    if set(report["matches"]) != methods or any(
        len(v) != len(test) or not set(v) <= ref for v in report["matches"].values()
    ):
        raise ValueError("missing matches or out-of-bank reference")
    scores = report["scores_per_episode"]
    methods.update(("clock", "hold_state"))
    scale = report["action_span"]
    if (
        set(scores) != methods
        or set(report["errors"]) != methods
        or len(scale) != len(JOINTS[key])
        or not all(math.isfinite(v) and v > 0 for v in scale)
    ):
        raise ValueError("wrong methods or action range")
    for method, values in scores.items():
        row = report["errors"][method]
        native = row["native_mae"]
        if (
            len(values) != protocol["test_episodes"]
            or len(native) != len(scale)
            or not all(math.isfinite(x) and x >= 0 for x in (*values, *native))
            or not math.isclose(row["mean"], fmean(values), abs_tol=1e-10)
            or not math.isclose(
                row["mean"], fmean(x / y for x, y in zip(native, scale, strict=True)), abs_tol=1e-10
            )
        ):
            raise ValueError("episode and per-axis retrieval scores disagree")


def retrieval(folder):
    originals = json.loads((folder / "openarm.json").read_text())
    if not isinstance(originals, dict) or set(originals) != set(DATASETS):
        raise ValueError("both pinned datasets are required")
    results = {}
    for key, original in originals.items():
        src = DATASETS[key]
        if (
            original["revision"] != src["revision"]
            or original["fps"] != src["fps"]
            or original["frames"] != sum(src["episode_lengths"])
            or original["episodes"] != len(src["episode_lengths"])
            or original["cameras"] != list(CAMERAS[key])
        ):
            raise ValueError("unexpected OpenArm source or dimensions")
        dino = json.loads((folder / f"dino_{key}.json").read_text())
        if (dino["revision"], dino["rgb_sha256"], dino["model_revision"]) != (
            original["revision"],
            original["rgb_sha256"],
            MODEL["revision"],
        ):
            raise ValueError("different media or encoder")
        results[key] = {}
        for phase in ("full", "late"):
            r = original[phase]
            for other in (r, dino["16"][phase], dino["224"][phase]):
                validate_retrieval(key, phase, other)
                if other["action_span"] != r["action_span"] or any(
                    other["scores_per_episode"][k] != r["scores_per_episode"][k]
                    for k in ("state", "hold_state", "pixels", "clock")
                ):
                    raise ValueError("unpaired retrieval comparison")
            local = r["scores_per_episode"]
            lo = dino["16"][phase]["scores_per_episode"]
            hi = dino["224"][phase]["scores_per_episode"]
            group = dict(
                local_to_dino16=paired(local["all"], lo["all"]),
                dino16_to_dino224=paired(lo["all"], hi["all"]),
                local_to_dino224=paired(local["all"], hi["all"]),
                pixels_to_dino224=paired(local["pixels"], hi["all"]),
                state_to_fusion=paired(local["state"], hi["state_and_all"]),
                hold_to_fusion=paired(local["hold_state"], hi["state_and_all"]),
            )
            if phase == "late":
                group.update(
                    current_to_history=paired(hi["all"], hi["history"]),
                    current_to_stale=paired(hi["all"], hi["stale"]),
                )
            results[key][phase] = group
    return results


def validate_controls(controls, frames, lengths):
    """Check admissible reference IDs, fallbacks and score fields before calculating contrasts."""
    methods = {
        "images",
        "state",
        "state_images",
        "state_motion",
        "state_motion_pool",
        "state_images_motion",
        "state_images_motion_pool",
    }
    matches = controls["matches"]
    errors = controls["errors"]
    if set(matches) != methods or set(errors) != methods or controls["step"] != LEAD:
        raise ValueError("missing or unexpected control")
    start = [sum(lengths[:i]) for i in range(10)]
    ref = [t + f for t, n in zip(start, lengths[:10], strict=True) for f in range(0, n - LEAD, 30)]
    all_rows = set(ref)
    history = all_rows - set(start)
    if (
        ref != controls["reference_rows"]
        or controls["motion_references"] != len(history)
        or controls["motion_queries"] != sum(f >= LEAD for f in frames)
        or controls["common_scored_actions"] != 0
        or len(controls["switch"]) != len(frames)
        or any(
            not isinstance(flags, list) or len(flags) != 2 or not all(isinstance(x, bool) for x in flags)
            for flags in controls["switch"]
        )
    ):
        raise ValueError("invalid control pool or switch labels")
    for name, indices in matches.items():
        if len(indices) != len(frames) or not set(indices) <= all_rows:
            raise ValueError("missing match or non-reference index")
        base, motion, _ = name.partition("_motion")
        if motion:
            for i, (f, row) in enumerate(zip(frames, indices, strict=True)):
                if (f >= LEAD and row not in history) or (f < LEAD and row != matches[base][i]):
                    raise ValueError("invalid history match or first-frame fallback")
        record = errors[name]
        if (
            len(record["per_query"]) != len(frames)
            or len(record["per_episode"]) != 40
            or not all(math.isfinite(x) and x >= 0 for x in record["per_query"])
            or not math.isclose(fmean(record["per_episode"]), record["mean"], abs_tol=1e-10)
        ):
            raise ValueError("invalid reference score")


def matched(smol, controls):
    if merge([smol]) != smol:
        raise ValueError("stored summary disagrees with underlying episodes")
    protocol = smol["protocol"]
    if (
        protocol["revisions"] != {k: v["revision"] for k, v in SOURCES.items()}
        or protocol["revisions"]["extra"] != controls["revision"]
        or controls["model_revision"] != MODEL["revision"]
        or protocol["extra_recording"]["rgb_sha256"] != controls["rgb_sha256"]
        or (protocol["noise_base"], protocol["modes"]) != (NOISE_SEED, list(MODES))
        or any(
            protocol[k] != controls[k] for k in ("step", "action_span", "source_check", "reference_revision")
        )
    ):
        raise ValueError("policy and matched controls disagree on input data or protocol")
    episodes = smol["episodes"]
    ids = [e["index"] for e in episodes for _ in e["frames"]]
    frames = [t for e in episodes for t in e["frames"]]
    lengths = SOURCES["extra"]["episode_lengths"]
    rows = [sum(lengths[:i]) + f for i, f in zip(ids, frames, strict=True)]
    if (ids, frames, rows) != (controls["query_episodes"], controls["query_frames"], controls["query_rows"]):
        raise ValueError("unpaired query times")
    validate_controls(controls, frames, lengths)
    q = {k: [x for e in episodes for x in e["errors"][k]["per_query"]] for k in smol["mean"]}
    per_ep = {k: [e["errors"][k]["mean"] for e in episodes] for k in smol["mean"]}
    native = dict(smol["native_mae"])
    if q["state"] != controls["errors"]["state"]["per_query"]:
        raise ValueError("the two state-only reference checks differ")
    for k, result in controls["errors"].items():
        if k == "state":
            continue
        if k in q or len(result["per_episode"]) != len(episodes):
            raise ValueError("duplicate control or inconsistent demonstration count")
        q[k], per_ep[k], native[k] = result["per_query"], result["per_episode"], result["native_mae"]
    scale = protocol["action_span"]
    groups = {k: axes(mae, scale) for k, mae in native.items()}
    means = {k: fmean(values) for k, values in per_ep.items()}
    for k, x in groups.items():
        if not math.isclose((14 * x["arm"] + 2 * x["grippers"]) / 16, means[k], abs_tol=1e-10):
            raise ValueError("axis assignment does not explain the overall mean")
        for i, e in enumerate(episodes):
            own = [v for v, idx in zip(q[k], ids, strict=True) if idx == e["index"]]
            if not math.isclose(fmean(own), per_ep[k][i], abs_tol=1e-10):
                raise ValueError("row errors do not explain the episode mean")
    contrasts = [
        ("state", "state_images"),
        ("state_motion_pool", "state_motion"),
        ("state_images_motion_pool", "state_images_motion"),
        ("state", "normal"),
        ("state_images", "normal"),
        *(("normal", m) for m in MODES if m != "normal"),
    ]
    events = [any(pair) for pair in controls["switch"]]
    return dict(
        mean=means,
        by_axis=groups,
        by_episode=per_ep,
        paired={a + "_to_" + b: paired(per_ep[a], per_ep[b]) for a, b in contrasts},
        switch=subset(ids, events, q),
        steady=subset(ids, [not x for x in events], q),
        time={str(t // 30): subset(ids, [f == t for f in frames], q) for t in sorted(set(frames))},
        event_counts=dict(
            right=sum(a for a, b in controls["switch"]),
            left=sum(b for a, b in controls["switch"]),
            both=sum(a and b for a, b in controls["switch"]),
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    smol = json.loads((args.input_dir / "smol.json").read_text())
    controls = json.loads((args.input_dir / "controls.json").read_text())
    report = dict(
        seed=SEED, draws=DRAWS, retrieval=retrieval(args.input_dir), matched=matched(smol, controls)
    )
    write_report(args.out, report)


if __name__ == "__main__":
    main()

"""Read all preregistered counterfactuals. Preserve the denominator of every case."""

import argparse
import json
import math
from pathlib import Path
from hashlib import sha256

import numpy as np
import torch

from evidence.fold_audit import check, validate_trace
from evidence.fold_data import TASK, SOURCES
from evidence.fold_loop import SCENES
from evidence.fold_quality import load, quality
from pi1.fold_arm import FoldArm
from pi1.fold_env import fold_scores


def paired_prefix(base, change, k, shift):
    """Only the exogenous cloth move may differ before the second request."""
    for key in ("command", "state", "held"):
        check(np.array_equal(base[key][:, : k + 1], change[key][:, : k + 1]), "unmatched prefix " + key)
    for key in ("sample", "observed", "tokens"):
        check(np.array_equal(base[key][:, 0], change[key][:, 0]), "different initial " + key)
    check(np.array_equal(base["noise"], change["noise"]), "different noise schedule")
    check(np.array_equal(base["mesh"][:, :k], change["mesh"][:, :k]), "different pre-intervention scene")
    check(
        np.allclose(change["mesh"][:, k] - base["mesh"][:, k], [shift, 0.0, 0.0], rtol=0, atol=5.0e-7),
        "unexpected perturbation at observation",
    )


def contrasts(a, b, k):
    # First new view at t=k with identical robot pose and noise.
    arm = FoldArm()
    delta = torch.from_numpy(b["sample"][:, 1, k - 1])
    initial = torch.from_numpy(a["sample"][:, 1, k - 1])
    changed = a["observed"][:, 1] != b["observed"][:, 1]
    raw = (arm.forward(delta)[0] - arm.forward(initial)[0]).norm(dim=-1).mean(-1).numpy()
    applied = np.linalg.norm(b["tip"][:, 2 * k] - a["tip"][:, 2 * k], axis=-1).mean(-1)
    return dict(
        changed_scene=int(changed.sum()),
        model_updated=int((b["provided"][:, 1] != b["provided"][:, 0]).sum()),
        locator_updated=int((b["assist_input"][:, 1] != b["assist_input"][:, 0]).sum())
        if "assist_input" in b
        else None,
        raw_tip_delta_mm=(raw * 1000).tolist(),
        applied_tip_delta_mm=(applied * 1000).tolist(),
    )


def fraction_interval(x, n):
    z = 1.95996398454
    v = x / n
    center = (v + z * z / (2 * n)) / (1 + z * z / n)
    delta = z * math.sqrt(v * (1.0 - v) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, center - delta), min(1.0, center + delta)]


def overflow(x):
    """Distance outside the *rendered* desk; physical support extends farther."""
    return np.maximum(0.0, np.maximum(np.abs(x[..., 0]) - 0.55, np.abs(x[..., 1] - 0.05) - 0.325))


def edge_stats(t, rows):
    over = overflow(t["mesh"]).max(axis=(2, 3))
    tips = overflow(t["tip"]).max(axis=-1)
    for i, row in enumerate(rows):
        row.update(
            outside_initial_mm=float(over[i, 0] * 1000),
            outside_peak_mm=float(over[i].max() * 1000),
            outside_tcp_frames=int((tips[i] > 1.0e-6).sum()),
        )


def rollup(rows):
    n = len(rows)
    r = dict(
        n=n,
        left=sum(row["first_pin"][0] is not None for row in rows),
        right=sum(row["first_pin"][1] is not None for row in rows),
    )
    for name in ("both", "released", "screen", "strict", "stable_release", "open_end"):
        r[name] = sum(bool(row[name]) for row in rows)
    r["outside_initial"] = sum(v["outside_initial_mm"] > 0.001 for v in rows)
    r["outside_any"] = sum(v["outside_peak_mm"] > 0.001 for v in rows)
    r["outside_peak_mm"] = max(v["outside_peak_mm"] for v in rows)
    r["outside_tcp"] = sum(v["outside_tcp_frames"] > 0 for v in rows)
    r["wilson95"] = fraction_interval(r["strict"], n)
    for name in (
        "pair_mm",
        "far_max_mm",
        "settle_mm",
        "end_speed_mm_s",
        "max_stretch",
        "paired_iou",
        "support_fraction",
        "max_step_mm",
        "peak_ik_mm",
        "peak_reach_adjust_mm",
        "worst_below_mm",
        "joint_correction_rad",
        "width_correction_mm",
        "second_corner_error_mm",
        "first_corner_error_mm",
    ):
        values = [v[name] for v in rows if v.get(name) is not None]
        if values:
            r[name] = dict(
                mean=float(np.mean(values)),
                median=float(np.median(values)),
                max=max(values),
                count=len(values),
            )
    for name in (
        "range_frames",
        "slew_frames",
        "invalid_frames",
        "raw_range_frames",
        "raw_arm_range_frames",
        "raw_width_range_frames",
        "z_projected_frames",
    ):
        r[name] = sum(row[name] for row in rows)
    return r


def compare(rows, other):
    check(
        [(r["group"], r["index"]) for r in rows] == [(r["group"], r["index"]) for r in other],
        "different subjects",
    )
    left = np.asarray([r["strict"] for r in rows])
    right = np.asarray([r["strict"] for r in other])
    return dict(
        both=int((left & right).sum()),
        only_assist=int((left & ~right).sum()),
        only_control=int((~left & right).sum()),
        neither=int((~left & ~right).sum()),
    )


def intervention(live, other, k, kind, *, side=240):
    """Matched robot state, scene and noise at the intervention, both with shift."""
    check(kind in ("blank", "black", "freeze_model", "freeze_locator"), "unexpected comparison")
    query = 0 if kind in ("blank", "black") else 1
    i = query * k
    stop = i + k + 1
    check(np.array_equal(live["noise"], other["noise"]), "intervention changed noise")
    for name in ("state", "mesh", "command"):
        check(np.array_equal(live[name][:, : i + 1], other[name][:, : i + 1]), "changed prefix " + name)
    result = dict(query=query)
    for key in ("observed", "provided", "assist_input", "tokens", "sample", "state", "command"):
        if key not in live:
            continue
        sl = slice(i + 1, stop) if key in ("command", "state") else query
        changed = live[key][:, sl] != other[key][:, sl]
        result["changed_" + key] = int(changed.reshape(len(changed), -1).any(1).sum())
    check(not result["changed_observed"], "mismatched camera")
    if kind != "blank":
        check(not result["changed_tokens"], "changed language or state tokens")
    if kind == "freeze_locator":
        check(not result["changed_sample"] and not result["changed_provided"], "changed VLA input or sample")
    else:
        check(not result.get("changed_assist_input", 0), "changed locator input")
    if kind == "blank":
        check(not result["changed_provided"], "changed policy image with text")
    if kind == "black":
        digest = sha256(bytes(2 * side * (side * 4 // 3) * 3)).hexdigest().encode()
        check((other["provided"] == digest).all(), "model did not get black images")
        check(result["changed_provided"] == len(live["provided"]), "model already saw a black image")
    return result


def paired_groups(allrows):
    primary = "vary.live.shift.servo.live.wrist"
    return {
        k: compare(allrows[primary], rows)
        for k, rows in allrows.items()
        if "shift" in k.split(".") and k != primary
    }


def summarize(root, plan):
    allrows = {}
    trials = {}
    for group in plan:
        tag = group["name"]
        folder = root / tag
        check(set(p.name for p in folder.iterdir() if p.is_dir()) == set(group["cases"]), "coverage mismatch")
        expected = [group["noise"] + 1000 * i for i in range(group["batch"])]
        refs = {}
        trials[tag] = {}
        for name in group["cases"]:
            layout, mode, shift, *branch = name.split(".")
            branch = branch or ["pi05", "live", None]
            shift = int(shift)
            t, report = load(folder / name)
            cfg = report["config"]
            check(
                all(cfg[k] == group[k] for k in ("batch", "cycles", "seed", "side", "stride"))
                and cfg["noise"] == expected
                and cfg["scene"] == json.loads(json.dumps(SCENES[layout]))
                and cfg["shift"] == shift / 1000
                and cfg["mode"] == mode
                and cfg["instruction"] == ("" if mode == "blank" else TASK)
                and [cfg["kind"], cfg["body_mode"], cfg["sensor"]] == branch
                and cfg["sources"] == {k: v["revision"] for k, v in SOURCES.items()}
                and cfg["mount"] is None,
                "trial does not match plan " + name,
            )
            check(
                cfg["model"]["weights"] == (0 if branch[0] in ("clock", "hold") else 813), "unexpected policy"
            )
            validate_trace(t, cfg)
            check(
                report["rows"] == fold_scores(t, cfg["scene"]["width"], cfg["scene"]["length"]),
                "changed outcome",
            )
            rows = quality(t, report)
            edge_stats(t, rows)
            check(len(rows) == group["batch"], "missing attempts")
            key = name.replace("." + str(group["shift"]), ".shift")
            for row in rows:
                row["group"] = tag
            allrows.setdefault(key, []).extend(rows)
            ms = t["ms"][0, 1:]
            info = dict(
                sha256=report["sha256"],
                seconds=cfg["seconds"],
                simulation_peak=cfg["simulation_peak_bytes"],
                policy_peak=int(t["peak_bytes"].max()),
                p50_ms=float(np.median(ms)),
                p95_ms=float(np.percentile(ms, 95)),
                summary=rollup(rows),
            )
            k = cfg["stride"]
            if layout == "vary" and branch[0] in ("pi05", "servo") and mode != "blank":
                if not shift:
                    refs[branch[0]] = t
                else:
                    paired_prefix(refs[branch[0]], t, k, shift / 1000)
                    info["difference"] = contrasts(refs[branch[0]], t, k)
                    check(info["difference"]["changed_scene"] == len(rows), "invisible perturbation")
            if layout == "vary" and shift and branch[0] in ("pi05", "servo"):
                base = "shifted_" + branch[0]
                if mode == "live" and branch[1] == "live":
                    refs[base] = t
                else:
                    who = {"blank": "blank", "frozen": "freeze_model", "live": "freeze_locator"}[mode]
                    info["matched"] = intervention(refs[base], t, k, who)
            trials[tag][name] = info
    agg = {k: rollup(v) for k, v in allrows.items()}
    comparisons = paired_groups(allrows)
    return dict(trials=trials, rollup=agg, paired=comparisons, rows=allrows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    manifest = args.root.with_suffix(".json")
    report = summarize(args.root, json.loads(manifest.read_text()))
    report["plan_sha256"] = sha256(manifest.read_bytes()).hexdigest()
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    for k, v in report["rollup"].items():
        print(k, v["n"], v["both"], v["released"], v["screen"], v["strict"], round(v["pair_mm"]["mean"], 2))

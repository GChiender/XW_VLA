"""Score all frozen loop cases and deliberate changes to the feedback channel."""

from collections import defaultdict
from pathlib import Path
import argparse
import json

import numpy as np

from evidence.appearance_checks import first_cycle
from evidence.appearance_offline import matched, write_json
from evidence.appearance_witness import verify_rows
from evidence.fold_audit import check, verify
from evidence.fold_quality import load, quality
from evidence.fold_summary import paired_prefix, edge_stats


def demo_commands(t, i, row):
    import torch
    from pi1.fold_arm import FoldArm

    length = int(t["count"][i])
    padded = t["raw"].shape[1]
    total = t["state"].shape[1]
    check(1 < length <= padded and total == padded + 30, "demo clock")

    def flags(lo, hi):
        return dict(
            steps=hi - lo, **{k + "_frames": int(t[k][i, lo:hi].sum()) for k in ("invalid", "range", "slew")}
        )

    row.update(attempt_steps=length - 1, padding=flags(length, padded), stop=flags(padded, total))
    row.update({k: v for k, v in flags(1, length).items() if k != "steps"})
    lo, hi = [v.numpy() for v in FoldArm().bounds(torch.zeros(1))]
    initial = np.clip(t["raw"][i, 0], lo, hi)
    u = t["command"][i]
    check(np.array_equal(t["state"][i, 0], initial) and np.array_equal(u[0], initial), "demo initial pose")
    check(np.array_equal(u[1:padded], t["raw"][i, 1:]), "demo command substitution")
    check(u.shape[0] == total and (u[padded:] == t["state"][i, padded - 1]).all(), "demo hold")
    for dest, start, end in ((row, 1, length), (row["padding"], length, padded)):
        u = t["raw"][i, start:end]
        d = np.abs(t["state"][i, start:end] - u).reshape(-1, 2, 8)
        clipped = ((u < lo) | (u > hi)).reshape(-1, 2, 8)
        dest.update(
            raw_range_frames=int(clipped.any((1, 2)).sum()),
            raw_arm_range_frames=int(clipped[:, :, :7].any((1, 2)).sum()),
            raw_width_range_frames=int(clipped[:, :, 7].any(1).sum()),
            joint_correction_rad=float(d[:, :, :7].mean()) if len(d) else None,
            width_correction_mm=float(d[:, :, 7].mean() * 1000) if len(d) else None,
        )


def augment(t, r, group):
    from pi1.fold_env import fold_scores

    cfg = r["config"]
    check(r["rows"] == fold_scores(t, cfg["scene"]["width"], cfg["scene"]["length"]), "score mismatch")
    rows = quality(t, r)
    proof = verify_rows(t, rows)
    edge_stats(t, rows)
    for i, row in enumerate(rows):
        n = int(t["count"][i] - 1) if cfg["kind"] == "demo" else 650
        closed = t["closed"][i, : n + 1]
        row.update(group=group, attempt_steps=n, physics_frames=t["state"].shape[1])
        if cfg["kind"] == "demo":
            demo_commands(t, i, row)
        first = []
        for j, key in enumerate(("left", "right")):
            opened, close = first_cycle(closed[:, j])
            first.extend([opened, close])
            check((row["closing_at"][j] or [None])[0] == close, "closing time")
            row[key + "_open"] = opened
            row[key + "_close"] = close
            row[key + "_first_mm"] = (row["closing_mm"][j] or [None])[0]
            row[key + "_opens"] = int((closed[:-1, j] & ~closed[1:, j]).sum())
            row[key + "_held"] = row["first_pin"][j] is not None
            row[key + "_peak_mm"] = float(t["state"][i, 1 : n + 1, 7 + 8 * j].max() * 1000)
            if cfg["kind"] == "pi05":
                width = t["sample"][i, :, :, 7 + 8 * j]
                row[key + "_raw_mm"] = float(width[:, :25].max() * 1000)
                row[key + "_tail_mm"] = float(width[:, 25:].max() * 1000)
                row[key + "_raw_open"] = bool((width[:, :25] >= 0.012).any())
                row[key + "_tail_open"] = bool((width[:, 25:] >= 0.012).any())
                row[key + "_blocks_open"] = int((width[:, :25] >= 0.012).any(-1).sum())
        row["order"] = (
            "incomplete"
            if first[0] is None or first[3] is None
            else "left_first"
            if first[0] < first[3]
            else "right_first"
            if first[0] > first[3]
            else "same_frame"
        )
        row["two_close"] = bool(first[1] is not None and first[3] is not None)
    return rows, proof


def dist(x):
    data = np.asarray([v for v in x if v is not None])
    if not len(data):
        return dict(n=0)
    return dict(
        n=len(data),
        min=float(np.min(data)),
        median=float(np.median(data)),
        max=float(np.max(data)),
        mean=float(np.mean(data)),
    )


def describe(rows):
    n = len(rows)
    result = dict(n=n, attempt_steps=sum(r["attempt_steps"] for r in rows))
    for k in (
        "both",
        "released",
        "screen",
        "strict",
        "open_end",
        "stable_release",
        "two_close",
        "left_held",
        "right_held",
    ):
        result[k] = sum(bool(r[k]) for r in rows)
    for j, hand in enumerate(("left", "right")):
        for k in ("open", "close", "first_mm", "peak_mm", "raw_mm", "tail_mm", "blocks_open"):
            field = hand + "_" + k
            if field in rows[0]:
                result[field] = dist(r[field] for r in rows)
        result[hand + "_closest_mm"] = dist(r["closest_mm"][j] for r in rows)
        result[hand + "_closures"] = sum(len(r["closing_at"][j]) for r in rows)
        for k in ("raw_open", "tail_open"):
            field = hand + "_" + k
            if field in rows[0]:
                result[field] = sum(r[field] for r in rows)
    result["order"] = {
        k: sum(r["order"] == k for r in rows)
        for k in ("right_first", "left_first", "same_frame", "incomplete")
    }
    for k in (
        "pair_mm",
        "end_height_mm",
        "support_fraction",
        "paired_iou",
        "end_speed_mm_s",
        "max_stretch",
        "worst_below_mm",
        "outside_peak_mm",
        "outside_initial_mm",
        "peak_ik_mm",
        "joint_correction_rad",
        "width_correction_mm",
    ):
        result[k] = dist(r[k] for r in rows)
    for k in (
        "invalid_frames",
        "range_frames",
        "slew_frames",
        "raw_range_frames",
        "raw_arm_range_frames",
        "raw_width_range_frames",
        "z_projected_frames",
        "outside_tcp_frames",
    ):
        result[k] = sum(r[k] for r in rows)
    result["physics_frames"] = sum(r["physics_frames"] for r in rows)
    if "padding" in rows[0]:
        for period in ("padding", "stop"):
            result[period] = {
                k: sum(r[period][k] for r in rows)
                for k in rows[0][period]
                if k.endswith("_frames") or k == "steps"
            }
        check(
            result["physics_frames"]
            == n + result["attempt_steps"] + result["padding"]["steps"] + result["stop"]["steps"],
            "incomplete demo denominator",
        )
    result["below_gt2"] = sum(r["worst_below_mm"] > 2 for r in rows)
    result["outside_initial"] = sum(r["outside_initial_mm"] > 0.001 for r in rows)
    result["outside_any"] = sum(r["outside_peak_mm"] > 0.001 for r in rows)
    return result


def compare_sets(base, other):
    check([(v["group"], v["index"]) for v in base] == [(v["group"], v["index"]) for v in other], "pairing")
    out = {}
    for k in (
        "both",
        "strict",
        "screen",
        "left_held",
        "right_held",
        "two_close",
        "left_open",
        "left_close",
        "right_open",
        "right_close",
    ):

        def field(rows):
            return np.asarray(
                [
                    r[k] is not None
                    if k in ("left_open", "right_open", "left_close", "right_close")
                    else bool(r[k])
                    for r in rows
                ]
            )

        out[k] = matched(field(base), field(other))
    return out


def changed(a, b):
    return int((a != b).reshape(len(a), -1).any(-1).sum())


def reaction(a, b, step):
    """First altered input, before the change can have affected the robot pose."""
    k = step // 25
    stop = step + 25
    same_prefix = step == 0 or np.array_equal(a["sample"][:, :k], b["sample"][:, :k])
    check(
        same_prefix and np.array_equal(a["state"][:, : step + 1], b["state"][:, : step + 1]),
        "unmatched query",
    )
    result = {
        key: changed(a[key][:, k], b[key][:, k]) for key in ("observed", "provided", "sample", "tokens")
    }
    for key in ("command", "state"):
        result[key] = changed(a[key][:, step + 1 : stop + 1], b[key][:, step + 1 : stop + 1])
    result["frame"] = step
    result["n"] = len(a["state"])
    return result


def shifts(a, b, frozen):
    paired_prefix(a, b, 25, 0.030)
    test = reaction(a, b, 25)
    check(test["observed"] == test["n"], "invisible intervention")
    check(test["tokens"] == 0, "changed text or robot state")
    if frozen:
        for k in ("provided", "tokens", "state", "command", "sample", "tip"):
            check(np.array_equal(a[k], b[k]), "frozen-input leak " + k)
    else:
        check(test["provided"] == test["observed"], "changed live image")
    response = (b["tip"][:, 50] - a["tip"][:, 50]) * 1000
    # Fixed target for directionality only. No assumption of a successful grasp.
    delta = response.copy()
    delta[..., 0] -= 30
    test.update(
        dx_mm=response[..., 0].tolist(),
        norm_mm=np.linalg.norm(response, axis=-1).tolist(),
        error_to_full_translation_mm=np.linalg.norm(delta, axis=-1).tolist(),
        identical_predictions=bool(np.array_equal(a["sample"], b["sample"])),
    )
    return test


def experiment(folder, group, layout, records, proof, reference=None):
    from evidence.appearance_loop import CASES, PRIMARY
    from evidence.fold_optics import compare_trace

    prefix = folder / "loop" / group

    def read(case):
        return load(prefix / (layout + "." + case))

    raw, _ = read("base.live.0")
    live, _ = read("full.live.0")
    frozen, _ = read("full.frozen.0")
    feedback = {}
    for case in CASES:
        path = prefix / (layout + "." + case)
        t, r = read(case)
        name = f"loop/{group}/{layout}.{case}"
        if reference is not None:
            check(
                reference[name]["sha256"] == r["sha256"]
                and reference[name]["resimulated"]
                and reference[name]["cameras"],
                "unverified case",
            )
        else:
            verify(path)
        check(
            np.array_equal(t["noise"], raw["noise"]) and np.array_equal(t["friction"], raw["friction"]),
            "unmatched RNG",
        )
        for key in ("state", "mesh", "held", "closed"):
            check(np.array_equal(t[key][:, 0], raw[key][:, 0]), "unmatched initial " + key)
        rows, audit = augment(t, r, group)
        records[layout + "." + case].extend(rows)
        proof[name] = dict(
            **audit,
            sha256=r["sha256"],
            model_peak_bytes=int(t["peak_bytes"].max()),
            sim_peak_bytes=r["config"]["simulation_peak_bytes"],
            wall_seconds=r["config"]["seconds"],
            median_ms=float(np.median(t["ms"][0])),
        )
        if case in PRIMARY and reference is not None:
            second = folder / "repeat" / group / (layout + "." + case)
            tr, rep = load(second)
            report = reference[f"repeat/{group}/{layout}.{case}"]
            check(
                report["repeated"]
                and report["sha256"] == rep["sha256"]
                and report["cameras"]
                and report["resimulated"],
                "repeat evidence",
            )
            compare_trace(t, tr)
        if case == "clock.live.0":
            check(np.array_equal(raw["observed"][:, 0], t["observed"][:, 0]), "geometry camera")
            continue
        if case.endswith(".30"):
            is_frozen = case == "full.frozen.30"
            feedback[case] = shifts(frozen if is_frozen else live, t, is_frozen)
        elif case == "full.frozen.0":
            paired_prefix(live, t, 25, 0)
            feedback[case] = reaction(live, t, 25)
            check(feedback[case]["tokens"] == feedback[case]["observed"] == 0, "mismatched observation")
        elif case != "full.live.0":
            change = reaction(live, t, 0)
            if case == "full.blank.0":
                check(change["provided"] == 0 and change["tokens"] == 16, "blank task missing")
            else:
                check(change["tokens"] == 0, "first state or instruction changed")
            feedback[case] = change
    return feedback


def demo(root, folder):
    from evidence.appearance_regions import all_records

    path = folder / "demo"
    verify(path)
    t, r = load(path)
    _, rec = all_records(root)
    check(len(t["count"]) == len(rec) == 68, "demo size")
    for i, (q, _, _) in enumerate(rec):
        check(
            t["count"][i] == len(q)
            and np.array_equal(t["raw"][i, : len(q)], q.numpy())
            and (t["raw"][i, len(q) :] == q[-1].numpy()).all(),
            "changed demo",
        )
    rows, witness = augment(t, r, "demo")
    return dict(
        witness=witness,
        sha256=r["sha256"],
        all=describe(rows),
        original=describe(rows[:36]),
        extra=describe(rows[36:]),
        rows=rows,
    )


def score(root, folder):
    from evidence.appearance_loop import CASES, GROUPS, LAYOUTS, cases, plan

    report = json.loads((folder / "loop-audit.json").read_text())
    check(
        set(report)
        == {
            f"{phase}/{g}/{lay}.{c}"
            for phase in ("loop", "repeat")
            for g, lay, c in cases(GROUPS, LAYOUTS, phase == "repeat")
        },
        "cases",
    )
    check(json.loads((folder / "plan.json").read_text()) == json.loads(json.dumps(plan())), "different plan")
    records = defaultdict(list)
    feedback = {}
    proof = {}
    for g in GROUPS:
        for lay in LAYOUTS:
            feedback[g + "/" + lay] = experiment(folder, g, lay, records, proof, report)
    summary = {key: describe(rows) for key, rows in records.items()}
    pairs = {}
    shifts_by_layout = {}
    for lay in LAYOUTS:
        live = records[lay + ".full.live.0"]
        pairs[lay] = {case: compare_sets(records[lay + "." + case], live) for case in CASES}
        shifts_by_layout[lay] = {}
        for key in ("full.live.30", "full.frozen.30"):
            comparisons = [feedback[g + "/" + lay][key] for g in GROUPS]
            dx = np.vstack([r["dx_mm"] for r in comparisons])
            errors = np.vstack([r["error_to_full_translation_mm"] for r in comparisons])
            shifts_by_layout[lay][key] = dict(
                changed_inputs=sum(r["provided"] for r in comparisons),
                changed_actions=sum(r["sample"] for r in comparisons),
                positive_by_side=(dx > 0).sum(0).tolist(),
                dx_median_by_side=np.median(dx, axis=0).tolist(),
                both_positive=int((dx > 0).all(1).sum()),
                closer_than_no_response_by_side=(errors < 30).sum(0).tolist(),
            )
    return dict(
        summary=summary,
        paired=pairs,
        feedback=feedback,
        shift=shifts_by_layout,
        witness=proof,
        demo=demo(root, folder),
        rows=records,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    write_json(a.out, score(a.root, a.folder))

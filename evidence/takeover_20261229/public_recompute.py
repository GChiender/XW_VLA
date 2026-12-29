"""Rebuild the takeover tables from paired scalar measurements (stdlib only)."""
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import median

INPUT_SHA = "37581e290021e5d92ad890ad1e8a3885730bc62a13b823a128685e292418cc33"
CELL_MM = math.hypot(340, 220) / 12
CELLS = ["raw"] + ["".join(t) for t in itertools.product("01", "012", "012")]


def check(test, label):
    if not test:
        raise ValueError(label)


def held(row):
    return row["first_loss"] is None or row["first_loss"] > 275


def strict(row):
    end = row["release_at"]
    geometry = (end is not None and end <= 650 and row["settle_mm"] <= 9
                and max(row["pair_mm"], *row["corner_mm"], row["far_max_mm"]) <= CELL_MM)
    check(geometry == row["screen"], "geometric score")
    return (geometry and row["open_end"] and row["paired_iou"] >= 0.8
            and row["support_fraction"] >= 0.5 and row["max_stretch"] <= 0.15
            and row["worst_below_mm"] <= 2 and row["peak_ik_mm"] <= 2
            and row["end_speed_mm_s"] <= 1)


def factorial(scenes):
    cells = {}
    for key in CELLS:
        rows = [s["frame176"][key] for s in scenes]
        cells[key] = dict(
            n=len(rows), both=sum(r["both"] for r in rows),
            over=sum(r["stretch"] > 0.15 for r in rows),
            pct=100 * median(r["stretch"] for r in rows),
            max_pct=100 * max(r["stretch"] for r in rows),
            err=max(r["err"] for r in rows),
            at_L=sum(r["stretch"] == r["L"] for r in rows),
            at_R=sum(r["stretch"] == r["R"] for r in rows),
            core_max_pct=100 * max(r["mid"] for r in rows),
            **{k: median(r[k] - s["start"][k] for r, s in zip(rows, scenes))
               for k in ("span", "xy", "z", "corner")})
    pairs = {}
    for a, b in [("020", "000"), ("002", "000"), ("022", "002"), ("022", "020"),
                 ("120", "100"), ("102", "100")]:
        pairs[a + "-" + b] = 100 * median(
            s["frame176"][a]["stretch"] - s["frame176"][b]["stretch"] for s in scenes)
    return dict(cells=cells, paired_percentage_points=pairs)


def totals(rows):
    for r in rows:
        check(strict(r) == r["strict"], "strict score")
        f = r["first_over"]
        check((f is not None) == (r["max_stretch"] > 0.15), "stretch history")
        check(f is None or f >= 176, "uncontrolled prefix")
    return dict(
        n=len(rows), strict=sum(r["strict"] for r in rows),
        screen=sum(r["screen"] for r in rows),
        first=sum(r["stretch176"] > 0.15 for r in rows),
        block=sum(r["first_over"] is not None and r["first_over"] <= 200 for r in rows),
        over100=sum(r["peak100"] > 0.15 for r in rows),
        held275=sum(held(r) for r in rows),
        over276=sum(r["stretch276"] > 0.15 for r in rows),
        full=sum(r["max_stretch"] > 0.15 for r in rows),
        peak_pct=max(r["max_stretch"] for r in rows) * 100,
        released=sum(r["release_at"] is not None for r in rows),
        open_end=sum(r["open_end"] for r in rows),
        max_iou=max(r["paired_iou"] for r in rows),
        max_support=max(r["support_fraction"] for r in rows),
        maxstep100=max(r["maxstep100"] for r in rows),
        **{k: median(r[k] for r in rows) for k in ("step176", "step276", "pair_mm")})


def paired(scenes):
    raw, both, carry = ([s["rollouts"][m] for s in scenes] for m in ("raw", "both", "carry"))
    pairs = list(zip(raw, both))
    alive = [(a, b) for a, b in zip(both, carry) if held(a)]
    check(all(held(a) == held(b) for a, b in zip(both, carry)), "shared grasp")
    lost = lambda r: r["first_loss"] or 651
    diff = [lost(b) - lost(a) for a, b in alive]
    return dict(
        retained=sum(held(a) and held(b) for a, b in pairs),
        gained=sum(not held(a) and held(b) for a, b in pairs),
        lost=sum(held(a) and not held(b) for a, b in pairs),
        above_before_loss=sum(a["first_over"] is not None and a["first_over"] < lost(a)
                              for a, _ in alive),
        first_over_frames=sorted(a["first_over"] for a, _ in alive),
        longer=sum(d > 0 for d in diff), shorter=sum(d < 0 for d in diff),
        same=sum(d == 0 for d in diff), median_duration_change=median(diff),
        pair_worse=sum(c["pair_mm"] > a["pair_mm"] for a, c in zip(raw, carry)),
        pair_better=sum(c["pair_mm"] < a["pair_mm"] for a, c in zip(raw, carry)),
        max_step_mm=max(max(c["maxstep100"], c["post_step_max"]) for c in carry),
        max_span_excess_mm=max(c["bound_excess_mm"] for c in carry),
        min_right_path_mm=min(c["post_right_path"] for c in carry))


def recompute(data):
    scenes = data["scenes"]
    check(len(scenes) == 48 and {(s["group"], s["row"]) for s in scenes} ==
          set(itertools.product("OQR", range(16))), "scene IDs")
    for s in scenes:
        modes = {"raw", "both", "carry"}
        if s["group"] != "R":
            modes.update(("span", "rate"))
        check(set(s["rollouts"]) == modes and set(s["frame176"]) == set(CELLS), "groups")
    all_rows = [r for s in scenes for r in s["rollouts"].values()]
    result = {"matrix": dict(n=len(all_rows), scenes=len(scenes), interventions=18 * len(scenes),
                             strict=sum(r["strict"] for r in all_rows))}
    for group in ("O", "Q", "OQ", "R", "OQR"):
        batch = [s for s in scenes if s["group"] in group]
        modes = sorted(set.intersection(*(set(s["rollouts"]) for s in batch)))
        result[group] = dict(
            **factorial(batch), paired=paired(batch),
            rollouts={m: totals([s["rollouts"][m] for s in batch]) for m in modes})
    checks = list(data["opening_checks"].values())
    result["cpu_audit_record"] = dict(
        frames=sum(x["frames"] for x in checks),
        max_error_mm=max(x["max_error_mm"] for x in checks),
        exceeded_after_open=sum(x["gap_exceeded_after_open"] for x in checks))
    return result


if __name__ == "__main__":
    content = Path(__file__).with_name("public_rows.json").read_bytes()
    check(hashlib.sha256(content).hexdigest() == INPUT_SHA, "unexpected input digest")
    print(json.dumps(recompute(json.loads(content)), indent=2, allow_nan=False))

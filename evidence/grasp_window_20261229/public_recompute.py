"""Recompute the two 2026-12-29 batches from published scalar measurements.

Run with Python 3.9+ and no dependencies. Geometry, visibility, and byte
comparisons were measured on the source arrays before export. These checks
cover the projection and aggregation, not inference or simulation.
"""
import json
import math
from pathlib import Path
from statistics import median

CAPTURE_MM, CLOSE_MM, OPEN_MM, STEP_MM = 9, 7, 12, 20


def check(condition, message):
    if not condition:
        raise ValueError(message)


def strict(row, meta):
    """Rebuild fold_scores.screen and fold_quality.conservative."""
    q = row["quality"]
    left, right = (set(row[h]["held"]) for h in ("left", "right"))
    # Simultaneous pins at least once, then no pins at 650 through 680.
    released = bool(left & right) and max(left | right) < meta["frames"] - 31
    cell = math.hypot(meta["width_mm"], meta["length_mm"]) / (meta["mesh_side_nodes"] - 1)
    return (
        released and q["settle_mm"] <= CAPTURE_MM
        and max(q["pair_mm"], *q["corner_mm"], q["far_max_mm"]) <= cell
        and q["open_end"] and q["paired_iou"] >= 0.80
        and q["support_fraction"] >= 0.50 and q["max_stretch"] <= 0.15
        and q["worst_below_mm"] <= 2 and q["peak_ik_mm"] <= 2
        and q["end_speed_mm_s"] <= 1
    )


def summarize(batch, meta):
    rows, events = batch["rows"], batch["events"]
    check([r["row"] for r in rows] == list(range(16)), "episode indices")
    eligible = [(r["row"], t) for r in rows for t in r["right"]["feasible"]]
    check(eligible == sorted(set(eligible)) == [(e["row"], e["t"]) for e in events],
          "each eligible frame must have exactly one paired intervention")
    for r in rows:
        for h in ("left", "right"):
            hand = r[h]
            check((hand["min_mm"] <= CAPTURE_MM) == bool(hand["feasible"]),
                  "inconsistent reach in these unobstructed trials")
            check((hand["closing_count"] > 0) == (hand["min_closing_mm"] is not None),
                  "closure distance missing or extraneous")
    for e in events:
        i, t = e["row"], e["t"]
        check(1 <= t <= 650 and rows[i]["right"]["min_mm"] <= e["distance_mm"] <= CAPTURE_MM,
              "out-of-window frame")
        check(not e["previously_closed"] and e["original_mm"] > CLOSE_MM, "baseline closed")
        # A zero target moves the actuator by at most 20 mm in one step.
        expected = max(0, e["before_mm"] - STEP_MM)
        check(abs(expected - e["modified_mm"]) < 0.00001, "actuator mismatch")
        check(e["next_mm"] >= OPEN_MM, "next command did not reopen")
        check(e["held"] == ([t] if e["modified_mm"] <= CLOSE_MM else []), "pin timing")
        check(e["width_changed_frames"] in ([t], [t, t + 1]), "unexpected width change")
        check(e["control_mismatches"] == [], "source control mismatch")

    left = [r["left"]["min_mm"] for r in rows]
    hits = [e for e in events if e["held"]]
    return dict(
        episodes=len(rows),
        any_pin=sum(bool(r["left"]["held"] or r["right"]["held"]) for r in rows),
        dual=sum(bool(set(r["left"]["held"]) & set(r["right"]["held"])) for r in rows),
        strict=sum(strict(r, meta) for r in rows),
        left_min_mm=min(left), left_median_min_mm=round(median(left), 8),
        left_min_z_mm=min(r["left_min_z_mm"] for r in rows),
        left_max_width_mm=max(r["left_max_width_mm"] for r in rows),
        left_xy_frames=sum(r["left_xy_frames"] for r in rows),
        left_min_z_in_xy_mm=min((r["left_min_z_in_xy_mm"] for r in rows if r["left_xy_frames"]),
                                default=None),
        left_feasible=sum(len(r["left"]["feasible"]) for r in rows),
        right_min_mm=min(r["right"]["min_mm"] for r in rows),
        right_closures=sum(r["right"]["closing_count"] for r in rows),
        right_min_closing_mm=min(r["right"]["min_closing_mm"] for r in rows
                                  if r["right"]["closing_count"]),
        eligible_rows=len({i for i, t in eligible}),
        windows=sum((i, t - 1) not in eligible for i, t in eligible),
        paired_events=len(events), hits=len(hits), hit_rows=len({e["row"] for e in hits}),
        hit_frames_by_row={i: [e["t"] for e in hits if e["row"] == i]
                           for i in sorted({e["row"] for e in hits})},
        held_frames=[len(e["held"]) for e in hits],
        edited_dual=sum(e["both"] for e in events),
        width_changed_next=sum(len(e["width_changed_frames"]) == 2 for e in events),
        max_mesh_delta_vs_control_mm=max(e["mesh_delta_vs_control_mm"] for e in events),
        max_mesh_delta_vs_initial_mm=max(e["mesh_delta_vs_initial_mm"] for e in events),
        peak_z_mm=max(e["peak_z_mm"] for e in events),
    )


def main():
    data = json.loads(Path(__file__).with_name("public_rows.json").read_text(encoding="utf-8"))
    meta = data["metadata"]
    check(data["schema"] == 1 and set(data["batches"]) == {"same", "fresh"}, "batch schema")
    check(meta["frames"] == 681 and meta["action_frames"] == [1, 650]
          and len(set(meta["control_fields"])) == 10, "frame or control schema")
    result = {k: summarize(b, meta) for k, b in data["batches"].items()}
    totals = {k: sum(r[k] for r in result.values()) for k in (
        "episodes", "any_pin", "dual", "strict", "left_feasible", "eligible_rows",
        "windows", "paired_events", "hits", "hit_rows", "edited_dual", "width_changed_next")}
    print(json.dumps(dict(batches=result, totals=totals), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

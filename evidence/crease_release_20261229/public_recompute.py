"""Recompute outcome flags and paired counts from published measurements, Python 3.10+."""
from collections import Counter
from pathlib import Path
from statistics import median
import json
import math

ROOT = Path(__file__).resolve().parent
CELL = math.hypot(340, 220) / 12
GROUPS = "OQRS"
BATCH = 16
FIELDS = """row both_at cross align initial_and_current initial_pre_open held275 exit_frames
release_at reattached reclosed open_end pair_mm corner_mm far_max_mm paired_iou support_fraction
max_stretch peak_ik_mm worst_below_mm settle_mm end_speed_mm_s max_step_mm screen strict""".split()
EXTRA = {
    "switch": "base_intact_275 connected drift_at_cut_mm".split(),
    "sequence": """grant_at ready_at first_permitted arm_at refused complete
prefix_peak_mm travel_mm pre_high_mm pre_worse_gap_mm""".split(),
}
TREATMENTS = "normal pause left right".split()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def valid_value(x):
    if isinstance(x, list):
        return all(map(valid_value, x))
    return x is None or isinstance(x, (int, float)) and math.isfinite(x)


def assess(r, case):
    check(all(map(valid_value, r.values())), case)
    for key in ("corner_mm", "exit_frames", "reattached", "reclosed"):
        check(len(r[key]) == 2, (case, key))
    check(r["both_at"] == 173 and 0 <= r["paired_iou"] <= 1 and 0 <= r["support_fraction"] <= 1, case)
    first = min((f for f in r["exit_frames"] if f is not None), default=651)
    check(r["held275"] is (first > 275), (case, "continuity"))
    last = r["both_at"]
    for key in ("cross", "align", "initial_and_current"):
        if r[key] is not None:
            check(last is not None and last <= r[key] < first, (case, key))
        last = r[key]
    check(not r["initial_pre_open"] or (last is not None and first <= 650), case)
    screen = (r["release_at"] is not None and r["release_at"] <= 650 and r["settle_mm"] <= 9
              and max(r["pair_mm"], *r["corner_mm"], r["far_max_mm"]) <= CELL)
    strict = (screen and r["open_end"] and r["paired_iou"] >= 0.80 and r["support_fraction"] >= 0.50
              and r["max_stretch"] <= 0.15 and r["peak_ik_mm"] <= 2 and r["worst_below_mm"] <= 2
              and r["end_speed_mm_s"] <= 1)
    check(r["screen"] is screen and r["strict"] is strict, (case, "geometric / strict"))
    if "complete" not in r:
        return
    grant = r["ready_at"] if case[2].endswith("_pose") else 350
    check(r["grant_at"] == grant and min(r["first_permitted"]) > grant, (case, "permission"))
    opening = max(r["first_permitted"])
    check(r["exit_frames"] == [opening, opening] and r["release_at"] == opening, (case, "detachment"))
    check(r["arm_at"] == max(r["ready_at"], 25 * math.ceil(opening / 25)), (case, "delegation"))
    complete = (strict and r["initial_pre_open"] and r["cross"] is not None
                and r["reattached"] == [None, None] and not r["refused"]
                and r["arm_at"] is not None and r["max_step_mm"] <= 2)
    check(r["complete"] is complete, (case, "sequence"))


def read(root):
    data = {}
    queries = 0
    for g in GROUPS + "T":
        d = json.loads((root / f"{g}.json").read_text(encoding="utf8"))
        check(d["group"] == g and d["fields"] == FIELDS, g)
        for tag, fields in EXTRA.items():
            check(d[tag + "_fields"] == fields, (g, tag))
        for c in d["cases"]:
            series, name = c["series"], c["name"]
            key = g, series, name
            check(key not in data and len(c["rows"]) == BATCH, key)
            fields = FIELDS + EXTRA.get("sequence" if series == "shorten" else series, [])
            rows = []
            for i, values in enumerate(c["rows"]):
                r = dict(zip(fields, values, strict=True))
                check(r["row"] == i, key)
                assess(r, (*key, i))
                rows.append(r)
            data[key] = rows
            if series == "matrix":
                queries += c["queries"]
            elif series == "sequence":
                queries += BATCH * 19
    base = {name for g, tag, name in data if g == "S" and tag == "matrix"}
    check(len(base) == 56 and "raw" not in base, "reference matrix")
    expect = {(g, "matrix", m) for g in GROUPS for m in base}
    expect.update((g, "matrix", "raw") for g in "OQR")
    expect.update((g, "switch", str(f)) for g in GROUPS for f in range(175, 275, 25))
    expect.update(("T", "sequence", v + "_" + m) for v in TREATMENTS for m in ("timer", "pose"))
    expect.update(("O", tag, "normal_pose") for tag in ("sequence", "shorten"))
    check(set(data) == expect, "missing or extra cases")
    return data, queries


def summarize(root=ROOT):
    data, queries = read(root)
    counts = Counter()
    reused = 0
    for (g, series, name), rows in data.items():
        counts[series] += len(rows)
        if g in "OQR" and series == "matrix" and name in ("carry", "raw"):
            reused += len(rows)
    extra = counts.pop("shorten")
    total = sum(counts.values())
    summary = json.loads((root / "checks.json").read_text(encoding="utf8"))
    ledger = summary["ledger"]
    probes = sum(summary["probes"][k]["n"] for k in ("real", "old", "blank"))
    check(counts == dict(matrix=3632, switch=256, sequence=144) and extra == 16, counts)
    check(ledger["paired_trajectories"] == total == 4032 and ledger["reused_controls"] == reused == 96
          and ledger["fresh_trajectories"] == total - reused and ledger["new_physics_frames"] == (total-reused)*681
          and ledger["new_trajectory_predictions"] == queries == 20000
          and ledger["offline_probe_predictions"] == probes == 192, "ledger")

    def pool(name, series="matrix"):
        return [r for g in GROUPS for r in data[g, series, name]]

    def tally(rows, key="strict"):
        return sum(r[key] for r in rows)

    held = [r["held275"] for r in pool("carry")]
    switch = {}
    for f in range(175, 276, 25):
        rows = pool(str(f), "switch") if f < 275 else pool("late")
        if f < 275:
            check([r["base_intact_275"] for r in rows] == held, f)
            connected = [all(x is None or x > f for x in r["exit_frames"]) for r in pool("carry")]
            check(connected == [r["connected"] for r in rows], (f, "connection"))
        else:
            connected = held
        switch[f] = [sum(connected), tally(rows), tally([r for r, ok in zip(rows, held) if ok])]
    check(list(switch.values()) == [[64, 64, 36], [63, 63, 36], [59, 50, 30], [42, 30, 27], [36, 26, 26]], switch)

    timing = {f: tally(pool(f"arc{f}_{f}")) for f in range(301, 312)}
    check(list(timing.values()) == [0] * 10 + [64], timing)
    check(sum(r["cross"] is not None for r in pool("carry")) == 0, "carry")
    paired = {}
    for name in TREATMENTS:
        t, p = (data["T", "sequence", f"{name}_{m}"] for m in ("timer", "pose"))
        paired[name] = dict(timer=tally(t, "complete"), pose=tally(p, "complete"),
                            gain=sum(b["complete"] and not a["complete"] for a, b in zip(t, p)),
                            loss=sum(a["complete"] and not b["complete"] for a, b in zip(t, p)),
                            iou_higher=sum(b["paired_iou"] > a["paired_iou"] for a, b in zip(t, p)),
                            actual_open=[min(r["release_at"] for r in p), max(r["release_at"] for r in p)],
                            median_iou=median(r["paired_iou"] for r in p))
        check((paired[name]["timer"], paired[name]["pose"]) == (11 if name == "pause" else 16, 16), name)
    correction = [tally(data["O", tag, "normal_pose"], "complete") for tag in ("sequence", "shorten")]
    check(correction == [14, 16] and paired["pause"]["iou_higher"] == 14, "paired results")
    return dict(series=counts, trajectories=total, reused=reused, predictions=queries, probes_separate=probes,
                carry_cross=0, strict_by_opening=timing, connected_strict_strict_fixed36=switch,
                paired_T=paired, complete_O_before_after=correction, shortened_separate=extra)


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))

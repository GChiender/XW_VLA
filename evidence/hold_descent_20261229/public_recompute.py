"""Aggregate the assisted hold/descent study with Python 3.9+ (stdlib only).

Each scene contains the same row in eight main and two follow-up conditions.
Held spans have an exclusive stop. Opportunity timestamps, geometry, stretch
and quality measurements were extracted before export. This rechecks event
logic, the strict fold criteria and arithmetic, without simulation or inference.
"""
from hashlib import sha256
import json
from math import hypot
from pathlib import Path
from statistics import median

LEFT = ("rest", "approach")
RIGHT = ("free", "width", "fixed", "open")
MAIN = [l + "." + r for l in LEFT for r in RIGHT]
RESUME = ("timed", "geometric")
STEP = ("model", "still", "clock")
WINDOW = set(range(151, 276))
CELL_MM = hypot(340, 220) / 12


def check(ok, why):
    if not ok:
        raise ValueError(why)


def expand(spans):
    result = set()
    last = -1
    for start, stop in spans:
        check(last < start < stop <= 681, "invalid hold span")
        result.update(range(start, stop))
        last = stop
    return result


def outcome(row):
    left, right = expand(row["left"]), expand(row["right"])
    dual, held = left & right, left | right
    released = bool(dual) and 680 not in held
    settled = released and max(held) < 650 and row["settle_mm"] <= 9
    screen = settled and max(row["pair_mm"], *row["corner_mm"], row["far_max_mm"]) <= CELL_MM
    strict = (screen and row["open_end"] and row["paired_iou"] >= .8
              and row["support_fraction"] >= .5 and row["max_stretch"] <= .15
              and row["worst_below_mm"] <= 2 and row["peak_ik_mm"] <= 2
              and row["end_speed_mm_s"] <= 1)
    check(row["strict"] is strict, "strict mismatch")
    return dict(left=left, right=right, dual=dual, released=released, strict=strict)


def continuation(held):
    if 275 not in held:
        return None
    return next((t - 276 for t in range(276, 651) if t not in held), 375)


def matrix_row(scene, label):
    r = scene["conditions"][label]
    o = outcome(r)
    right, left = o["right"], o["left"]
    check(150 in right and 150 not in left, "initial grip mismatch")
    frames = r["opportunities"]
    check(frames == sorted(set(frames) & WINDOW), "invalid opportunity list")
    concurrent = [t for t in frames if set(range(151, t + 1)) <= right]
    return dict(right_all=WINDOW <= right, left_new=bool(left & WINDOW),
                dual_window=bool(o["dual"] & WINDOW), dual_full=bool(o["dual"]),
                strict=o["strict"], net_mm=r["z150"] - r["z275"], closest_mm=r["closest"],
                post_hold=continuation(right), opportunities=len(frames),
                concurrent=concurrent, over_stretch=r["max_stretch"] > .15,
                below_table_over_2mm=r["worst_below_mm"] > 2)


def summarize(rows):
    result = {k: sum(r[k] for r in rows) for k in
              ("right_all", "left_new", "dual_window", "dual_full", "strict",
               "opportunities", "over_stretch", "below_table_over_2mm")}
    result.update(n=len(rows), opportunity_rows=sum(bool(r["opportunities"]) for r in rows),
                  net_mm=median(r["net_mm"] for r in rows),
                  closest_mm=median(r["closest_mm"] for r in rows))
    return result


def paired(scenes, l, a, b):
    # The paired effect is the median within-scene difference, positive if a is lower.
    by_batch = {"O": [], "Q": []}
    for s in scenes:
        x, y = (s["conditions"][l + "." + k] for k in (a, b))
        check(x["z150"] == y["z150"], "mismatched left start")
        by_batch[s["batch"]].append(y["z275"] - x["z275"])
    values = by_batch["O"] + by_batch["Q"]
    return dict(n=len(values), lower=sum(d > 0 for d in values), median_mm=median(values),
                by_batch_mm={g: median(v) for g, v in by_batch.items()})


def resume(scenes, name):
    at = 255 if name == "timed" else 173
    out = [outcome(s["conditions"][name]) for s in scenes]
    continuous = [x["dual"] for x in out if set(range(at, 276)) <= x["dual"]]
    extra = [continuation(d) for d in continuous]
    return dict(n=len(out), dual=sum(bool(x["dual"]) for x in out),
                unbroken_to_275=len(continuous),
                unbroken_to_650=sum(t == 375 for t in extra),
                median_additional_frames=median(extra) if extra else None,
                released=sum(x["released"] for x in out), strict=sum(x["strict"] for x in out))


def stats(values):
    return dict(min=min(values), median=median(values), max=max(values))


def step(scenes, name):
    rows = [s["step176"][name] for s in scenes]
    stretch = [r["stretch"] for r in rows]
    return dict(n=len(rows), still_dual=sum(r["both"] for r in rows),
                displacement_mm=stats([r["displacement_mm"] for r in rows]),
                stretch_pct=stats([100 * v for v in stretch]),
                over_15pct=sum(v > .15 for v in stretch))


def main():
    source = Path(__file__).with_name("public_rows.json").read_bytes()
    check(sha256(source).hexdigest() == "8d1560506e78010b47af7b8837e4cd80aa57893a51412431caf59f5d8b20f5cc",
          "unexpected scalar data digest")
    data = json.loads(source)
    scenes = data["scenes"]
    check(data["metadata"]["schema"] == 1 and
          [(s["batch"], s["row"]) for s in scenes] == [(g, i) for g in "OQ" for i in range(16)],
          "batch or row mismatch")
    for s in scenes:
        check(set(s["conditions"]) == set(MAIN).union(RESUME) and set(s["step176"]) == set(STEP),
              "incomplete condition set")
        o = outcome(s["conditions"]["geometric"])
        check(min(o["dual"]) == 173 and s["step176"]["model"]["both"] == (176 in o["dual"]),
              "geometric handover mismatch")
        check(s["stretch175"] <= .15 < s["step176"]["model"]["stretch"] and s["first_over"] == 176,
              "first threshold crossing mismatch")

    groups = {k: [matrix_row(s, k) for s in scenes] for k in MAIN}
    all_rows = [r for rows in groups.values() for r in rows]
    post = {}
    for k in ("width", "fixed"):
        steps = [r["post_hold"] for l in LEFT for r in groups[l + "." + k]]
        post[k] = dict(n=len(steps), median_frames=median(steps), through_650=steps.count(375))
    pairs = {f"{l}.{a}-{b}": paired(scenes, l, a, b)
             for l in LEFT for a, b in (("fixed", "open"), ("width", "free"), ("fixed", "width"))}
    candidates = [(s, k, r["concurrent"]) for k, rows in groups.items()
                  for s, r in zip(scenes, rows) if r["concurrent"]]
    check(len(candidates) == 1, "ambiguous event")
    s, label, frames = candidates[0]
    original = s["conditions"][label]
    replay = data["posthoc"]
    for variant in ("pulse", "sustain"):
        r = replay[variant]
        check(r["row"] == s["row"] and r["frame"] == r["first"] == frames[0]
              and r["last"] - r["first"] + 1 == r["continuous"], "replay timing mismatch")
    timed = outcome(s["conditions"]["timed"])
    d = sorted(timed["dual"])
    check(d == list(range(frames[0], d[-1] + 1)) and d[-1] + 1 not in timed["right"],
          "timed continuation mismatch")
    event = dict(batch=s["batch"], row=s["row"], condition=label, frames=frames,
                 below_table=len(set(frames) - set(original["unclamped"])),
                 projection_needed=len(set(frames) - set(original["raw_reach"])),
                 replay=replay, live_dual=len(d), prescribed=sum(t <= 275 for t in d),
                 live_after_275=continuation(timed["dual"]), live_right_loss=d[-1] + 1)
    follow_up = {name: {g: resume([s for s in scenes if g in ("all", s["batch"])], name)
                        for g in ("O", "Q", "all")} for name in RESUME}
    motion = {k: stats([s["conditions"]["geometric"][k] for s in scenes])
              for k in ("lift_mm", "separation_change_mm")}
    starts = {l: median(s["conditions"][l + ".free"]["z150"] for s in scenes) for l in LEFT}
    by_batch = {g: {k: median(r["net_mm"] for s, r in zip(scenes, v) if s["batch"] == g)
                    for k, v in groups.items()} for g in ("O", "Q")}
    result = dict(scenes=len(scenes), start_z_mm=starts, net_mm_by_batch=by_batch,
                  groups={k: summarize(v) for k, v in groups.items()},
                  matrix=summarize(all_rows), post_hold=post, paired=pairs, event=event,
                  resume=follow_up, max_stretch175_pct=100 * max(s["stretch175"] for s in scenes),
                  first_over_at_176=sum(s["first_over"] == 176 for s in scenes),
                  step176={k: step(scenes, k) for k in STEP}, model_motion=motion)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()

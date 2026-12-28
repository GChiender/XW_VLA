"""Score wrist counterfactuals and recheck the direct-control recordings."""

import argparse
import json
from pathlib import Path

import numpy as np

from evidence.fold_audit import check, verify
from evidence.fold_quality import load
from evidence.fold_regions import prior
from evidence.wrist_timing import EVENTS, MODES, observations, recordings


def crossing(width, opening):
    mask = width >= 0.012 if opening else width <= 0.007
    return np.where(mask.any(-1), mask.argmax(-1) + 1, 0)


def on_time(first, lead):
    return (first > 0) & (first <= 25) & (abs(first - lead) <= 5)


def direct(base):
    reports, rows = {}, []
    for group in "CD":
        path = base / "validate" / group / "large.pi05.base.live.live.0"
        reports[group] = verify(path)
        t, r = load(path)
        cfg = r["config"]
        check(
            (cfg["kind"], cfg["mode"], cfg["stride"], cfg["cycles"], cfg["shift"])
            == ("pi05", "live", 25, 26, 0.0),
            "unexpected trajectory type",
        )
        for i in range(16):
            sample = t["sample"][i, :, :, 7]
            state = t["state"][i, 1:651, 7]
            closed = t["closed"][i, :651]
            check(closed[0].tolist() == [True, True], "unexpected initial grippers")
            suffix = np.argwhere(sample[:, 25:] >= 0.012)
            right = np.flatnonzero(~closed[:-1, 1] & closed[1:, 1]) + 1
            rows.append(
                dict(
                    group=group,
                    index=i,
                    raw_peak_mm=float(sample[:, :25].max()) * 1000,
                    raw_open_commands=int((sample[:, :25] >= 0.012).sum()),
                    applied_peak_mm=float(state.max()) * 1000,
                    opened=bool((~closed[:, 0]).any()),
                    unused_peak_mm=float(sample[:, 25:].max()) * 1000,
                    unused_first_per_trajectory=[int(suffix[0, 0]), int(suffix[0, 1]) + 26]
                    if len(suffix)
                    else None,
                    opened_right=bool((~closed[:, 1]).any()),
                    first_right_close=int(right[0]) if len(right) else None,
                    ever_held=t["held"][i].any(axis=0).tolist(),
                )
            )
    return dict(
        n=len(rows),
        checked=reports,
        max_raw_mm=max(r["raw_peak_mm"] for r in rows),
        max_applied_mm=max(r["applied_peak_mm"] for r in rows),
        ever_requested=sum(r["raw_open_commands"] > 0 for r in rows),
        ever_opened=sum(r["opened"] for r in rows),
        ever_unused=sum(r["unused_first_per_trajectory"] is not None for r in rows),
        ever_right_opened=sum(r["opened_right"] for r in rows),
        ever_right_closed=sum(r["first_right_close"] is not None for r in rows),
        held_per_hand=np.sum([r["ever_held"] for r in rows], axis=0).tolist(),
        rows=rows,
    )


def paired(base, out, rec):
    first, a = prior(out / "pass1")
    second, b = prior(out / "pass2")
    for r in (first, second):
        check(
            r["events"] == list(EVENTS)
            and r["modes"] == list(MODES)
            and r["model"] == first["model"]
            and r["anchors"] == 400
            and r["paired_predictions"] == 6912
            and len(r["batch_ms"]) == 432,
            "metadata",
        )
    shapes = dict(
        ids=(144, 5),
        state=(144, 16),
        target=(144, 25, 16),
        seeds=(144, 4),
        views=(144, 12, 2),
        tokens=(144, 200),
        prediction=(144, 4, 12, 50, 16),
    )
    check(a.keys() == b.keys() == shapes.keys(), "unexpected fields")
    for name, shape in shapes.items():
        x, y = a[name], b[name]
        check(
            x.shape == y.shape == shape and x.dtype == y.dtype and x.tobytes() == y.tobytes(),
            "different replicate " + name,
        )
    check(np.isfinite(a["prediction"]).all(), "nonfinite prediction")
    old, reg = prior(base / "regions")
    _, wrists = prior(base / "wrists")
    check(old["model"] == first["model"], "different policy")
    for j, (row, q, target) in enumerate(observations(rec)):
        e, event, t, lead, donor = row
        check(
            np.array_equal(row, a["ids"][j])
            and np.array_equal(a["target"][j], target)
            and np.array_equal(a["state"][j], q),
            "misaligned observation",
        )
        hand = int(event == 2)
        views = a["views"][j]
        check(
            np.array_equal(views[1], [views[3 if h == hand else 0, h] for h in (0, 1)])
            and np.array_equal(views[2], [views[0 if h == hand else 3, h] for h in (0, 1)])
            and np.all(views[[4, 6, 7], 1 - hand] == views[0, 1 - hand])
            and np.all(views[[5, 8], hand] == views[0, hand])
            and views[10, 1 - hand] == views[9, 1 - hand]
            and views[11, hand] == views[9, hand],
            "mismatched arms",
        )
        if event == 0:
            check(np.array_equal(views[3], a["views"][j ^ 1, 0]), "wrong donor")
        if e < 10 and event:
            i = 4 * e + 2 * hand
            for archive, dst, src in [(reg, [0, 6, 7], [0, 1, 3]), (wrists, [8, 9], [2 - hand, 3])]:
                check(
                    np.array_equal(archive["seeds"][i], a["seeds"][j])
                    and np.array_equal(archive["tokens"][i], a["tokens"][j])
                    and np.array_equal(archive["views"][i, src], views[dst])
                    and np.array_equal(archive["prediction"][i][:, src], a["prediction"][j][:, dst]),
                    "old control changed",
                )
    runs = [
        dict(
            sha256=r["sha256"],
            peak_bytes=r["peak_bytes"],
            median_batch_ms=float(np.median(r["batch_ms"][1:])),
            model_s=sum(r["batch_ms"]) / 1e3,
        )
        for r in (first, second)
    ]
    return a, dict(reproduced=list(shapes), runs=runs, model=first["model"], anchors=400)


def summarize(first, width, lead):
    # The early window scores premature crossings, not successes.
    mask = (first > 0) & (first <= 25)
    metric = on_time(first, lead) if lead == 13 else mask
    results = {}
    for i, label in enumerate(MODES):
        base, hit = metric[:, :, 0], metric[:, :, i]
        delta = hit.sum(1) - base.sum(1)
        results[label] = dict(
            count=int(hit.sum()),
            all_four=int(hit.all(1).sum()),
            any=int(hit.any(1).sum()),
            lost=int((base & ~hit).sum()),
            gained=int((~base & hit).sum()),
            segments_down=int((delta < 0).sum()),
            segments_up=int((delta > 0).sum()),
            crossed_by_25=int(mask[:, :, i].sum()),
            first_in_tail=int((first[:, :, i] > 25).sum()),
            no_cross_50=int((first[:, :, i] == 0).sum()),
            median_max_mm=float(np.median(width[:, :, i, :25].max(-1))) * 1000,
            median_min_mm=float(np.median(width[:, :, i, :25].min(-1))) * 1000,
        )
    return dict(
        n=len(mask),
        draws=int(mask.shape[0] * mask.shape[1]),
        metric="on_time" if lead == 13 else "premature",
        results=results,
    )


def score(a):
    summary, rows = {}, []
    for event, lead in [(0, 13), (0, 32), (1, 13), (2, 13)]:
        subset = (a["ids"][:, 1] == event) & (a["ids"][:, 3] == lead)
        col = 15 if event == 2 else 7
        target = a["target"][subset, :, col]
        state = a["state"][subset, col]
        expected = 13 if lead == 13 else 0
        check((crossing(target, event == 0) == expected).all(), "misaligned target")
        check((state == 0).all() if not event else (state > 0.007).all(), "already at target")
        width = a["prediction"][subset, :, :, :, col]
        first = crossing(width, event == 0)
        for row, outcomes in zip(a["ids"][subset].tolist(), first, strict=True):
            e, _, t, _, donor = row
            rows.append(
                dict(
                    episode=e,
                    event=EVENTS[event],
                    frame=t,
                    lead=lead,
                    donor=donor,
                    first_step={k: v.tolist() for k, v in zip(MODES, outcomes.T, strict=True)},
                )
            )
        key = EVENTS[event] + "_" + str(lead)
        summary[key] = {
            name: summarize(first[s], width[s], lead)
            for name, s in [("original", slice(10)), ("extra", slice(10, 36)), ("all", slice(36))]
        }
    return summary, rows


def sensitivity(a, gap):
    """Post-hoc checks. Noise is matched within each window, not between windows."""
    late = crossing(a["prediction"][0::4, :, :, :, 7], True)
    early = crossing(a["prediction"][1::4, :, :, :, 7], True)
    hit = on_time(late, 13)
    premature = (early > 0) & (early <= 25)
    stable = gap >= 32
    result = {}
    for i, mode in enumerate(MODES):
        consistent = hit[:, :, i].all(1) & ~premature[:, :, i].any(1)
        result[mode] = {
            "late_on_time_without_straddle": int(hit[stable, :, i].sum()),
            "premature_without_straddle": int(premature[stable, :, i].sum()),
            "all_late_on_time_none_premature": np.flatnonzero(consistent).tolist(),
        }
    return dict(straddled=np.flatnonzero(~stable).tolist(), kept=int(stable.sum()), results=result)


def main(root, base, out):
    _, rec = recordings(root)
    a, replication = paired(base, out, rec)
    summary, rows = score(a)
    order = a["ids"].reshape(36, 4, 5)
    gap = order[:, 0, 2] - order[:, 3, 2]
    report = dict(
        replication=replication,
        right_close_to_left_open_frames=gap.tolist(),
        post_hoc=sensitivity(a, gap),
        direct=direct(base),
        summary=summary,
        rows=rows,
    )
    with (out / "score.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    main(**vars(p.parse_args()))

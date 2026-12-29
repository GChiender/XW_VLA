"""Audit and score paired PA1/PA2 observations. Inputs are never executed here."""

from pathlib import Path
import argparse
import json

import numpy as np

from evidence.appearance_checks import measure, task_prefix
from evidence.appearance_regions import GROUPS, MODES
from evidence.fold_audit import check
from evidence.fold_regions import prior
from evidence.wrist_score import crossing


def matched(left, right):
    """Keep absolute counts and discordant pairs, preserving the denominator."""
    check(left.shape == right.shape and left.dtype == right.dtype == np.bool_, "unpaired")
    return dict(
        pairs=left.size,
        off=int(left.sum()),
        on=int(right.sum()),
        gained=int((~left & right).sum()),
        lost=int((left & ~right).sum()),
    )


def factor(measured, keep, masks):
    result = {}
    for i, group in enumerate(GROUPS):
        bit = 1 << i
        off = np.array([k for k in range(16) if not k & bit])
        slot = {}
        for key, (_, valid) in measured.items():
            hit = valid[keep]
            a, b = hit[:, :, off], hit[:, :, off + bit]
            per_ep = b.sum((1, 2)) - a.sum((1, 2))
            slot[key] = dict(
                **matched(a, b),
                contexts={str(k): matched(hit[:, :, k], hit[:, :, k + bit]) for k in off},
                episodes_up=int((per_ep > 0).sum()),
                episodes_down=int((per_ep < 0).sum()),
            )
        for j, label in enumerate(("area_late", "area_early")):
            area = (masks[j::2][keep] == bit).sum((1, 2))
            slot[label] = dict(
                mean=float(area.mean()),
                empty=int((area == 0).sum()),
                min=int(area.min()),
                max=int(area.max()),
            )
        result[group] = slot
    return result


def score(a, labels, keep, reference):
    measured = measure(a)
    episodes = a["ids"][a["ids"][:, 3] == 32, 0][keep]
    late = measured["left_open"][1][keep]
    early = measured["early_open"][1][keep]
    consistent = late.all(1) & ~early.any(1)
    entries = {}
    for i, label in enumerate(labels):
        entry = {}
        for k, (first, hits) in measured.items():
            h = hits[keep, :, i]
            f = first[keep, :, i]
            entry[k] = dict(
                count=int(h.sum()),
                all_four=int(h.all(1).sum()),
                any=int(h.any(1).sum()),
                first_in_tail=int((f > 25).sum()),
                none_50=int((f == 0).sum()),
                vs_base=matched(hits[keep, :, 0], h),
                vs_reference=matched(hits[keep, :, reference], h),
            )
        entry["dual_window"] = episodes[consistent[:, i]].tolist()
        if "right_close" in measured:
            both = measured["right_close"][1][keep, :, i].all(1) & measured["left_close"][1][keep, :, i].all(
                1
            )
            entry["all_events"] = episodes[consistent[:, i] & both].tolist()
        if "pixels" in a and i < a["pixels"].shape[1]:
            p = a["pixels"][np.repeat(keep, 4), i]
            entry["pixels"] = dict(
                pooled_iou=(p[..., 0].sum(0) / p[..., 1].sum(0)).tolist(),
                centre_mae=p[..., 4].mean(0, dtype=np.float64).tolist(),
                zero_union=(p[..., 1] == 0).sum(0).tolist(),
            )
        entries[label] = entry
    summary = dict(episodes=episodes.tolist(), draws=int(keep.sum() * 4), results=entries)
    if "mask" in a:
        summary["factor"] = factor(measured, keep, a["mask"])
    return summary


def validate(a, r, n, modes, n_events):
    count = n * n_events
    check(r["modes"] == modes and r["n"] == count * 4 * len(modes) == 16 * len(r["batch_ms"]), "conditions")
    shape = dict(
        ids=(count, 5),
        state=(count, 16),
        target=(count, 25, 16),
        seeds=(count, 4),
        clock=(count, 14),
        pts=(count, 2, 2),
        views=(count, len(modes), 2),
        tokens=(count, 200),
        prediction=(count, 4, len(modes), 50, 16),
    )
    if n_events == 2:
        shape.update(mask=(count, 96, 96))
    else:
        shape.update(pixels=(count, 8, 2, 5))
    check({k: x.shape for k, x in a.items()} == shape and np.isfinite(a["prediction"]).all(), "shape")
    check(task_prefix(a["tokens"]) and np.unique(a["seeds"]).size == count * 4, "tokens or noise")
    for j, (e, event, t, lead, gap) in enumerate(a["ids"]):
        check((event, lead) == [(0, 13), (0, 32), (1, 13), (2, 13)][j % n_events], "event order")
        width = 15 if event == 2 else 7
        goal = a["target"][j, :, width]
        check(crossing(goal, event == 0) == (13 if lead == 13 else 0), "off-by-one reference")
        check(a["state"][j, width] <= 0.007 if not event else a["state"][j, width] > 0.007, "initial opening")
    ids = a["ids"].reshape(n, n_events, 5)
    check(
        np.all(ids[:, :, 0] == ids[:, 0:1, 0])
        and np.all(ids[:, :, 4] == ids[:, 0:1, 4])
        and np.all(ids[:, 0, 2] - ids[:, 1, 2] == 19),
        "broken pair",
    )
    if n_events == 4:
        check(np.all(ids[:, 0, 2] - ids[:, 3, 2] == ids[:, 0, 4]), "action order")
    check((a["clock"][:, 4::3] == 1).all(), "clock health")


def correspondence(old, reg, cam, name):
    is_open = cam["ids"][:, 1] == 0
    for k in ("ids", "state", "seeds", "target", "tokens", "clock", "pts"):
        check(np.array_equal(cam[k][is_open], reg[k]), "PA1 PA2 " + k)
    for k, axis in (("views", 1), ("prediction", 2)):
        check(
            np.array_equal(np.take(cam[k][is_open], [0, 8], axis), np.take(reg[k], [0, 16], axis)),
            "common mode mismatch",
        )
        if name == "original":
            check(
                np.array_equal(np.take(cam[k], [0, 8], axis), np.take(old[k], [9, 0], axis))
                and np.array_equal(
                    np.take(reg[k], [0, 15, 16, 17, 18], axis),
                    np.take(old[k][is_open], [9, 11, 0, 10, 8], axis),
                ),
                "previous model control",
            )
    q = reg["views"]
    check(
        (q[:, :16, 0] == q[:, 0:1, 0]).all()
        and np.isin(reg["mask"], [1, 2, 4, 8]).all()
        and np.array_equal(q[:, 16, 0], q[:, 18, 0])
        and np.array_equal(q[:, 18, 1], q[:, 0, 1])
        and np.array_equal(q[:, 16, 0], q[:, 19, 0])
        and np.array_equal(q[:, 0, 1], q[:, 17, 1]),
        "different wrist",
    )
    if name == "original":
        check(
            np.array_equal(old["ids"][:, :4], cam["ids"][:, :4])
            and all(np.array_equal(old[k], cam[k]) for k in ("state", "target", "seeds", "tokens")),
            "old state",
        )


def common_timing(clock):
    relative = (clock[:, 2::3] - clock[:, 1:2]) * 1e-6
    delta = np.abs(relative[:, 0] - relative[:, 1])
    return dict(
        n=len(clock),
        max_abs_ms=np.abs(relative).max(0).tolist(),
        median_abs_ms=np.median(np.abs(relative), axis=0).tolist(),
        max_wrist_ms=float(delta.max()),
        median_wrist_ms=float(np.median(delta)),
    )


def paired(folder, old, repeat=None):
    from evidence.appearance_replay import LABELS

    ref, prev = prior(old / "pass1")
    report = dict(
        groups={},
        model=ref["model"],
        previous_region_predictions=1440,
        previous_camera_predictions=1152,
        common_predictions=1088,
    )
    identifiers = []
    for name, start, n in (("original", 0, 36), ("extra", 36, 32)):
        b = {}
        archives = {}
        for level, labels, rows in (("regions", MODES, 2), ("camera", LABELS, 4)):
            r, a = prior(folder / level / name)
            validate(a, r, n, labels, rows)
            check(
                r["model"] == ref["model"]
                and np.array_equal(a["ids"][::rows, 0], np.arange(start, start + n)),
                "study population",
            )
            if repeat is not None:
                rep, again = prior(repeat / level / name)
                check(
                    rep["model"] == r["model"]
                    and rep["modes"] == labels
                    and rep["digests"] == r["digests"]
                    and all(
                        a[k].dtype == again[k].dtype
                        and a[k].shape == again[k].shape
                        and a[k].tobytes() == again[k].tobytes()
                        for k in a
                    ),
                    "unstable replica",
                )
            gaps = a["ids"][::rows, 4]
            episodes = dict(
                all=np.ones(n, bool),
                right_first=gaps > 0,
                left_first=gaps < 0,
                right_already_closed=gaps >= 32,
            )
            check((gaps != 0).all(), "simultaneous")
            info = {
                k: score(a, labels, keep, 16 if level == "regions" else 8)
                for k, keep in episodes.items()
                if keep.any()
            }
            info.update(
                predictions=r["n"],
                sha256=r["sha256"],
                ms=float(np.median(r["batch_ms"])),
                seconds=sum(r["batch_ms"]) * 0.001,
                peak_bytes=int(r["peak_bytes"]),
            )
            b[level] = info
            archives[level] = a
        cam = archives["camera"]
        correspondence(prev, archives["regions"], cam, name)
        b["times"] = common_timing(cam["clock"])
        identifiers.extend(cam["seeds"].ravel().tolist())
        report["groups"][name] = b
    check(len(set(identifiers)) == len(identifiers) == 1088, "shared seeds")
    report["replicated"] = repeat is not None
    return report


def write_json(outfile, data):
    txt = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if outfile.exists():
        check(txt == outfile.read_text(), "report differs")
    else:
        temp = outfile.with_suffix(".partial")
        temp.write_text(txt)
        temp.rename(outfile)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "old", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--repeat", type=Path)
    args = p.parse_args()
    write_json(args.out, paired(args.folder, args.old, args.repeat))

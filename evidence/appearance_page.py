"""Build the standalone simulation and recording inspector, without any source footage."""

import argparse
from base64 import b64encode
import json
from pathlib import Path
import zlib

import numpy as np

from evidence.fold_audit import check
from evidence.fold_quality import load
from evidence.fold_regions import prior


def frames(closed, held):
    edges = np.flatnonzero(((closed[1:] != closed[:-1]) | (held[1:] != held[:-1])).any(1)) + 1
    return np.unique(np.r_[np.arange(0, len(closed), 5), edges, len(closed) - 1])


def paired_time(rows):
    keys = {(r["group"], r["index"], t["closed"].shape[1]) for t, r in rows}
    if len(keys) != 1:
        raise ValueError("unpaired frame selection")
    return np.unique(
        np.concatenate([frames(t["closed"][r["index"]], t["held"][r["index"]]) for t, r in rows])
    )


def trace(t, index, steps):
    def mask(key):
        b = t[key][index, steps]
        return (b[:, 0].astype(int) + 2 * b[:, 1])[:, None]

    x = np.concatenate(
        [
            t["state"][index, steps][:, [7, 15]],
            t["tip"][index, steps].reshape(len(steps), 6),
            t["mesh"][index, steps, ::3, ::3].reshape(len(steps), 75),
        ],
        axis=1,
    )
    return np.concatenate(
        [mask("closed"), mask("held"), np.rint(x * 10000).astype(np.int32)], axis=1
    ).tolist()


def curve(width, opening):
    mm = np.rint(width * 10000).astype(int)
    hit = np.flatnonzero(width >= 0.012 if opening else width <= 0.007)
    return [int(hit[0]) + 1 if len(hit) else 0, *mm.tolist()]


def assisted(rows):
    shown = [dict(r, left_open=r["delta"]["opened"][0], right_close=r["delta"]["closed"][1]) for r in rows]
    counts = [
        sum(r["delta"]["carried"] == [False, True] for r in rows),
        sum(all(r["delta"]["carried"]) for r in rows),
        sum(r["delta"]["first_new_pair"] is not None for r in rows),
        *[sum(bool(r[s]) for r in rows) for s in ("released", "screen", "strict")],
    ]
    return shown, counts


def pack_scene(folder, stage, group, layout, cases, results):
    series = {}
    audit = results["witness" if stage == "loop" else "checks"]
    counts = {}
    for case in cases:
        key = layout + "." + case
        path = f"{stage}/{group}/{key}"
        t, r = load(folder / path)
        check(r["sha256"] == audit[path]["sha256"], "unknown trajectory archive")
        rows = [v for v in results["rows"][key] if v["group"] == group]
        check([v["index"] for v in rows] == list(range(16)), "row order")
        check(t["mesh"].shape == (16, 681, 13, 13, 3), "invalid mesh")
        check(np.array_equal(t["held"].all(-1).any(-1), [v["both"] for v in rows]), "grasp disagreement")
        if stage == "handover":
            display, counts[case] = assisted(results["rows"][key])
            summary = results["summary"][key]
            check(
                counts[case][1:]
                == [summary[s] for s in ("both_at", "new_pair", "released", "screen", "strict")],
                "handover count disagreement",
            )
            series[case] = (t, [v for v in display if v["group"] == group])
            continue
        check(
            np.array_equal((~t["closed"][:, :651, 0]).any(-1), [v["left_open"] is not None for v in rows]),
            "opening disagreement",
        )
        summary = results["summary"][key]
        counts[case] = [
            summary[s]["n"] if s in ("left_open", "right_close") else summary[s]
            for s in ("left_open", "right_close", "both", "released", "screen", "strict")
        ]
        check(
            counts[case]
            == [
                sum(
                    r[s] is not None if s in ("left_open", "right_close") else bool(r[s])
                    for r in results["rows"][key]
                )
                for s in ("left_open", "right_close", "both", "released", "screen", "strict")
            ],
            "count mismatch",
        )
        series[case] = (t, rows)
    trials = []
    for i in range(16):
        paired = [(t, r[i]) for t, r in series.values()]
        steps = paired_time(paired)
        values = {}
        for case, (t, rows) in series.items():
            r = rows[i]
            values[case] = dict(
                data=trace(t, i, steps),
                at=r.get("at"),
                **{
                    k: r[k]
                    for k in (
                        "both_at",
                        "release_at",
                        "strict",
                        "left_open",
                        "right_close",
                        "first_pin",
                        "pair_mm",
                        "worst_below_mm",
                        "range_frames",
                        "screen",
                    )
                },
            )
        trials.append(dict(steps=steps.tolist(), v=values))
    return dict(group=group, layout=layout, counts=counts, cases=cases, trials=trials)


def pack_offline(folder, level, name, stats):
    r, a = prior(folder / level / name)
    check(r["sha256"] == stats["sha256"], "unknown prediction archive")
    modes = r["modes"]
    flags = ["left_open", "early_open", "left_close", "right_close"][: 2 if level == "regions" else 4]
    selected = {}
    hits = np.zeros((len(modes), len(flags)), int)
    for j, (ep, code, t, lead, _) in enumerate(a["ids"].tolist()):
        col = 15 if code == 2 else 7
        lines = []
        for k in range(len(modes)):
            variants = [curve(v, code == 0) for v in a["prediction"][j, :, k, :, col]]
            hits[k, j % len(flags)] += sum(
                8 <= x[0] <= 18 if lead == 13 else 0 < x[0] <= 25 for x in variants
            )
            lines.append(variants)
        selected.setdefault(ep, []).append(
            dict(
                at=t,
                start=round(float(a["state"][j, col]) * 1000, 3),
                target=curve(a["target"][j, :, col], code == 0),
                lines=lines,
                seeds=a["seeds"][j].tolist(),
            )
        )
    check(
        hits.tolist() == [[stats["all"]["results"][m][key]["count"] for key in flags] for m in modes],
        "unmatched event counts",
    )
    check(all(len(v) == len(flags) for v in selected.values()), "event count")
    check(len(selected) * len(flags) * len(modes) * 4 == r["n"], "draw count")
    return dict(modes=modes, selected=selected, flags=flags, counts=hits.tolist(), n=r["n"])


def section(key, value):
    raw = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    compressed = zlib.compress(raw, 6)
    check(zlib.decompress(compressed) == raw, "invalid pack")
    return (
        '<script type="application/octet-stream" id="pack-'
        + key
        + '">'
        + b64encode(compressed).decode()
        + "</script>"
    )


def save_page(out, parts):
    template = Path(__file__).with_suffix(".html").read_text()
    check(template.count("<!-- PAYLOAD -->") == 1, "template")
    tmp = out.with_suffix(".partial")
    tmp.write_text(template.replace("<!-- PAYLOAD -->", "\n".join(parts)))
    tmp.replace(out)


def build(folder, out):
    parts = []
    for stage, plan, results in [
        ("loop", "plan.json", "loop-summary.json"),
        ("native", "native-plan.json", "native.json"),
    ]:
        cfg = json.loads((folder / plan).read_text())
        summary = json.loads((folder / results).read_text())
        for group in cfg.get("groups", cfg.get("batches")):
            for layout in cfg["layouts"]:
                key = group + "-" + layout
                data = pack_scene(folder, stage, group, layout, cfg.get("cases", cfg.get("views")), summary)
                parts.append(section(key, data))
                print(key, len(data["trials"]) * len(data["cases"]), flush=True)
    handover = json.loads((folder / "handover.json").read_text())
    handover_plan = json.loads((folder / "handover-plan.json").read_text())
    for group in handover_plan["native"]["batches"]:
        for layout in handover_plan["native"]["layouts"]:
            key = "H" + group + "-" + layout
            data = pack_scene(folder, "handover", group, layout, handover_plan["cases"], handover)
            parts.append(section(key, data))
            print(key, len(data["trials"]) * len(data["cases"]), flush=True)
    for level in ("regions", "camera", "contact"):
        ref = "contact-summary.json" if level == "contact" else "offline.json"
        stats = json.loads((folder / ref).read_text())["groups"]
        for name in ("dev", "fresh") if level == "contact" else ("original", "extra"):
            key = level + "-" + name
            data = pack_offline(
                folder, level, name, stats[name] if level == "contact" else stats[name][level]
            )
            parts.append(section(key, data))
            print(key, data["n"], flush=True)
    check(len(parts) == 18, "incomplete page")
    save_page(out, parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.folder, args.output)

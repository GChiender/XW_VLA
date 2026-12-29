"""Location diagnostics only until the first attachment. No controller changes."""

import argparse
import json
from pathlib import Path

import numpy as np

from evidence.appearance_offline import write_json
from evidence.fold_contact import CAPTURE, closest, inspect, plane
from evidence.fold_quality import load
from evidence.fold_audit import check


def opportunity(t, i):
    hit = np.flatnonzero(t["held"][i, :651].any(-1))
    end = int(hit[0]) if len(hit) else min(len(t["held"][i]) - 1, 650)
    before = t["mesh"][i, np.maximum(0, np.arange(end + 1) - 1)]
    geom = [v.astype(np.float64) for v in plane(before)]
    tip = t["tip"][i, : end + 1].astype(np.float64)
    jaw = t["jaw"][i, : end + 1].astype(np.float64)
    d = closest(jaw, *geom)
    plain = closest(tip, *geom)
    closed = t["closed"][i, : end + 1]
    wide = t["state"][i, : end + 1][:, [7, 15]] >= 0.012
    edge = np.zeros_like(closed)
    edge[1:] = closed[1:] & ~closed[:-1]
    result = dict(
        end=end,
        first_pin=bool(len(hit)),
        closing_at=[np.flatnonzero(v).tolist() for v in edge.T],
        below_table_at_close=((tip[..., 2] < 0) & edge).any(0).tolist(),
        below_two_at_close=((tip[..., 2] < -0.002) & edge).any(0).tolist(),
    )
    for key, values in (
        ("sheet", d["sheet"]),
        ("near", d["near"]),
        ("corner", d["assigned"]),
        ("raw_sheet", plain["sheet"]),
        ("raw_corner", plain["assigned"]),
    ):
        result["best_" + key + "_mm"] = (1000 * values.min(0)).tolist()
        result["best_" + key + "_at"] = values.argmin(0).tolist()
        result["ever_" + key] = (values <= CAPTURE).any(0).tolist()
        for tag, mask in (("open_", ~closed), ("closed_", closed), ("wide_", wide)):
            result[tag + key] = ((values <= CAPTURE) & mask).any(0).tolist()
        result["initial_" + key] = ((values[0] <= CAPTURE) & closed[0]).tolist()
        result["closing_" + key] = ((values <= CAPTURE) & edge).any(0).tolist()
        result["at_close_" + key + "_mm"] = [
            (1000 * v[mask]).tolist() for v, mask in zip(values.T, edge.T, strict=True)
        ]
    return result


def summarize(rows):
    s = dict(n=len(rows), pinned=sum(r["first_pin"] for r in rows))
    masks = [
        k
        for k in rows[0]
        if k.startswith(("initial_", "ever_", "closing_", "below_", "open_", "wide_", "closed_"))
        and k != "closing_at"
    ]
    for key in masks:
        pairs = np.array([r[key] for r in rows], bool)
        s[key] = dict(
            left=int(pairs[:, 0].sum()),
            right=int(pairs[:, 1].sum()),
            any=int(pairs.any(1).sum()),
            both=int(pairs.all(1).sum()),
        )
    for key in (k for k in rows[0] if k.startswith("best_") and k.endswith("_mm")):
        s[key] = np.median([r[key] for r in rows], 0).tolist()
    return s


def analyze(folder, stage):
    src = "loop-summary.json" if stage == "loop" else "native.json"
    proof = json.loads((folder / src).read_text())
    groups = "MN" if stage == "loop" else "OP"
    archive = proof["witness" if stage == "loop" else "checks"]
    out = {}
    for key, expected in proof["rows"].items():
        if ".clock." in key:
            continue
        rows = []
        for group in groups:
            path = f"{stage}/{group}/{key}"
            t, r = load(folder / path)
            check(
                archive[path]["sha256"] == r["sha256"] and t["held"].shape == (16, 681, 2), "different trace"
            )
            for i in range(16):
                ref = expected[len(rows)]
                obs = opportunity(t, i)
                check((ref["group"], ref["index"]) == (group, i), "row order")
                pins = [x for x in ref["first_pin"] if x is not None]
                check(obs["first_pin"] == bool(pins) and obs["end"] == min(pins or [650]), "first pin time")
                if not pins:
                    old = inspect(
                        {k: t[k][i : i + 1, :651] for k in ("held", "closed", "jaw", "tip", "mesh")}
                    )[0]
                    check(obs["closing_at"] == old["edges"] == ref["closing_at"], "wrong closures")
                    for new, prev in [
                        ("ever_sheet", "ever_9mm"),
                        ("closing_sheet", "closing_9mm"),
                        ("closing_near", "near_9mm"),
                        ("closing_corner", "designated_9mm"),
                        ("closing_raw_sheet", "nominal_9mm"),
                    ]:
                        check(obs[new] == old[prev], "different reach " + new)
                rows.append(dict(group=group, index=i, **obs))
        out[key] = dict(summary=summarize(rows), rows=rows)
    write_json(folder / f"reach-{stage}.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("stage", choices=["loop", "native"])
    args = parser.parse_args()
    analyze(args.folder, args.stage)

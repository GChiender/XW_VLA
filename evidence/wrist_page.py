"""Build a self-contained width inspector from the first run. No source frames included."""

import argparse
from pathlib import Path
import json

import numpy as np

from evidence.fold_regions import prior
from evidence.fold_audit import check
from evidence.wrist_score import score
from evidence.wrist_timing import MODES


def build(folder):
    report, a = prior(folder / "pass1")
    check(report["modes"] == list(MODES), "wrong mode order")
    summary, rows = score(a)
    lookup = {(r["episode"], r["event"], r["lead"]): r for r in rows}
    output = []
    for j, (ep, index, t, lead, donor) in enumerate(a["ids"].tolist()):
        event = report["events"][index]
        row = lookup[ep, event, lead]
        check(t == row["frame"] and donor == row["donor"], "event order")
        col = 15 if index == 2 else 7
        suffix = summary[f"{event}_{lead}"]["all"]["results"]

        def millimeters(x):
            return (x.astype(np.float64) * 1000).round(3).tolist()

        output.append(
            dict(
                t=t,
                lead=lead,
                ep=ep,
                donor=donor,
                seeds=a["seeds"][j].tolist(),
                counts=[suffix[m]["count"] for m in MODES],
                first=[row["first_step"][m] for m in MODES],
                target=millimeters(a["target"][j, :, col]),
                curves=millimeters(a["prediction"][j, :, :, :, col]),
            )
        )
    template = Path(__file__).with_name("wrist_page.html").read_text()
    check(template.count("__SERIES__") == 1, "page placeholder")
    return template.replace("__SERIES__", json.dumps(output, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    page = build(args.folder)
    with args.dest.open("x") as f:
        f.write(page)

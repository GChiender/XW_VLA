"""Rebuild published counts from derived metrics. Python 3.10+, no simulation."""
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
CELL_MM = math.hypot(340, 220) / 12
EXPECTED = {
    "ordinary": ("1234", 36, "032ff4179636f66919a4747fa019c6204e2db6eca5ae64c06d1b834d8d7a2a27"),
    "stress": ("56", 10, "e2e693cb317dd36f783cdcf0ff3f6246bf6cda2dca10566d05f8a1846f9481e1"),
    "fresh": ("789", 15, "ad66007ac5211078b01a2a67dbe36f44a7c2cc1ca03db65b26bef390902cbd7c"),
    "known": ("OQRSUVWX", 84, "cfcf69d3a9c043e7c98cdd6348fe1409198ebb9191619c688e06a8fa1cb1a17a"),
    "replay": ("UVWX", 9, "9382d8436451dd62be4d822b857c61c4b25ba03a6080b854d4484b1d01a72732"),
}


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def grade(r):
    sync = r["left"] is not None and r["left"] == r["right"]
    stable = r["release_at"] is not None and r["release_at"] <= 650 and r["settle_mm"] <= 9
    shape = max(r["pair_mm"], r["corner_max_mm"], r["far_max_mm"]) <= CELL_MM
    strict = (stable and shape and r["open_end"] and r["paired_iou"] >= .8
              and r["support_fraction"] >= .5 and r["max_stretch"] <= .15
              and r["worst_below_mm"] <= 2 and r["peak_ik_mm"] <= 2 and r["end_speed_mm_s"] <= 1)
    complete = (strict and sync and not r["reattached"] and r["cross"] is not None
                and r["initial_pre_open"]
                and r["arm_at"] is not None and not r["rejected"] and r["max_step_mm"] <= 2)
    return strict, complete


def read(name, root=HERE):
    groups, count, digest = EXPECTED[name]
    data = (root / (name + ".json")).read_bytes()
    require(sha256(data).hexdigest() == digest, f"{name} changed or incomplete")
    doc = json.loads(data)
    require(len(doc["blocks"]) == count, name)
    for key, block in doc["blocks"].items():
        g, source, variant = key.split("/")
        require(g in groups and (source == "fixed") == (name == "replay") and len(block) == 16, key)
        for i, values in enumerate(block):
            r = dict(zip(doc["fields"], values, strict=True))
            require(grade(r) == (r["strict"], r["complete"]), (key, i, "grade"))
            require(bool(r["failure"]) != r["complete"], (key, i, "failure"))
            require(0 <= r["guided_mm"] <= r["total_mm"], (key, i, "travel"))
            yield variant, (g, i), r


def main():
    n = 0
    print("cohort method n crossed ever_aligned opened returned strict complete guided% peak_strain% median_open")
    for name in EXPECTED:
        cases = defaultdict(dict)
        for variant, scene, row in read(name):
            require(scene not in cases[variant], (name, variant, scene))
            cases[variant][scene] = row
            n += 1
        for variant, group in sorted(cases.items()):
            rows = list(group.values())
            opened = [r["left"] for r in rows if r["left"] is not None and r["left"] == r["right"]]
            guided = sum(r["guided_mm"] for r in rows) / sum(r["total_mm"] for r in rows)
            print(name, variant, len(rows), sum(r["cross"] is not None for r in rows),
                  sum(r["initial_and_current"] is not None for r in rows), len(opened),
                  sum(r["arm_at"] is not None for r in rows), sum(r["strict"] for r in rows),
                  sum(r["complete"] for r in rows), f"{guided*100:.2f}",
                  f"{max(r['max_stretch'] for r in rows)*100:.2f}", median(opened) if opened else "-")
        for a, b in [("base", "combined"), ("combined", "axis5"), ("axis5", "axis8"), ("switch8", "cross8")]:
            if a in cases and b in cases and cases[a].keys() == cases[b].keys():
                changes = [int(cases[b][s]["complete"]) - int(r["complete"]) for s, r in cases[a].items()]
                print(f"  {a} -> {b} gained {changes.count(1)}, lost {changes.count(-1)}")
    require(n == 2464, "total")
    print(f"{n} rows across 272 scenes. Includes 128 previous and 144 fixed-input rows.")


if __name__ == "__main__":
    main()

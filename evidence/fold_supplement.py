"""Offline receipt for the separate optics, cadence and geometry analyses.

Uses the saved observations, proposals and trajectories. Complete physical
reproduction, including the alternate mesh hashes, is a separate GPU check.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from evidence import fold_cadence as cadence, fold_relief as relief
from evidence.fold_audit import check, validate_trace
from evidence.fold_optics import MODES, compare_trace
from evidence.fold_receipt import checksum, read, check_layout
from evidence.fold_regions import prior
from evidence.fold_quality import load, quality
from evidence.fold_summary import compare, rollup, edge_stats
from evidence.fold_wrists import measure, digest
from pi1.fold_env import fold_scores


def queries(records, expected):
    check(set(records) == set(expected) and bool(expected), "incomplete trials")
    for k, n in expected.items():
        r = records[k]
        check(
            r["queries"] == 16 * n
            and r["matches"]
            and r["actions"]
            and {"mesh", "sample", "tokens", "state", "observed"} <= set(r["verified_fields"]),
            "incomplete repeat",
        )
    return sum(v["queries"] for v in records.values())


def check_initial(a, q):
    starts = a["query"][:, 1] == 0
    check(
        q.shape == (10, 16)
        and q.dtype == np.float32
        and np.array_equal(a["query"][starts, 0], np.arange(10))
        and np.array_equal(q, a["state"][starts]),
        "wrong initial states",
    )


def check_anchor(a, b, report, source):
    check(
        report["modes"] == list(MODES)
        and report["n"] == 640
        and report["anchor_queries"] == 160
        and report["source_sha256"] == source,
        "invalid optics metadata",
    )
    for key in ("ids", "seeds", "state", "target", "tokens"):
        check(np.array_equal(a[key], b[key]), "changed offline " + key)
    check(
        np.array_equal(a["views"][:, 3], b["views"][:, 0])
        and np.array_equal(a["prediction"][:, :, 3], b["prediction"][:, :, 0]),
        "different base render",
    )


def substitutions(base, model):
    ref, source = prior(base / "wrists")
    r, a = prior(base / "optics")
    s, b = prior(base / "optics-repeat")
    compare_trace(a, b)
    check(r == s and r["model"] == ref["model"] == model, "different offline experiment")
    check_layout(a)
    check_anchor(source, a, r, ref["sha256"])
    details = []
    for j, (episode, hand, t, lead) in enumerate(a["ids"].tolist()):
        truth = torch.from_numpy(a["target"][j])
        scores = {
            name: measure(torch.from_numpy(a["prediction"][j, :, k]), truth, hand, lead)
            for k, name in enumerate(MODES)
        }
        details.append(dict(episode=episode, hand=hand, frame=t, lead=lead, conditions=scores))
    check(r["rows"] == details, "changed closure measurements")
    for label, lo, hi in (("calibration", 0, 3), ("other", 3, 10), ("all", 0, 10)):
        for side, name in enumerate(("left", "right")):
            ids = [j for j, d in enumerate(details) if lo <= d["episode"] < hi and d["hand"] == side]
            for mode in ("recorded", *MODES):
                stats = {k: float(np.mean([v[j] for j in ids])) for k, v in r["features"][mode].items()}
                if mode != "recorded":
                    near, early = (
                        [details[j]["conditions"][mode] for j in ids if details[j]["lead"] == lead]
                        for lead in (13, 32)
                    )
                    stats.update(
                        n=len(near) * 4,
                        within=sum(sum(v["within"]) for v in near),
                        closures=sum(i is not None for v in near for i in v["first"]),
                        premature=sum(i is not None for v in early for i in v["first"]),
                        tip_mm=float(np.mean([v["tip_mm"] for v in near])),
                        gap_mm=float(np.mean([v["gap_mm"] for v in near])),
                    )
                check(stats == r["summary"][label][name][mode], "changed appearance study mean")
    return r["n"]


def optics(base, initial, model):
    plan = read(base / "optics.json")
    check([g["name"] for g in plan] == ["I", "J"], "missing optics batch")
    verified = {}
    for repeat in (False, True):
        location = base / ("optics-repeat" if repeat else "optics")
        results = {"base": [], "both": []}
        proofs = {}
        changed = 0
        for g in plan:
            check(
                g["cases"] == list(results)
                and (g["cycles"], g["stride"], g["batch"], g["side"]) == (26, 25, 16, 240),
                "wrong optics protocol",
            )
            cfg = cadence.config(dict(g, offset=0), "common", 25, model)
            q = initial[cfg.pop("starts")]
            for mode in g["cases"]:
                trial = g["name"] + "/" + mode
                ref = base / "optics" / trial if repeat else None
                t, info = load(location / trial)
                expected = dict(cfg, optics=mode, device=model["device"])
                check(info["config"] == json.loads(json.dumps(expected)), "wrong optics settings")
                cadence.check_start(t, q.numpy())
                validate_trace(t, expected)
                dims = cfg["scene"]
                check(fold_scores(t, dims["width"], dims["length"]) == info["rows"], "changed optics outcome")
                rows = quality(t, info)
                edge_stats(t, rows)
                proof = dict(sha256=info["sha256"], actions=digest(t["sample"]), n=len(rows))
                if mode == "base":
                    other = t
                else:
                    for k in ("mesh", "state", "tokens"):
                        check(np.array_equal(t[k][:, 0], other[k][:, 0]), "different paired start")
                    for k in ("noise", "friction"):
                        check(np.array_equal(t[k], other[k]), "different paired scene")
                    changed += int((t["sample"][:, 0] != other["sample"][:, 0]).any((1, 2)).sum())
                if repeat:
                    original, old = load(ref)
                    compare_trace(t, original)
                    proof.update(matches=old["sha256"], verified_fields=sorted(set(t) - {"ms", "peak_bytes"}))
                    verified[trial] = dict(proof, queries=int(np.prod(t["sample"].shape[:2])))
                proofs[trial] = proof
                for j, row in enumerate(rows):
                    row.update(
                        group=g["name"],
                        left_closures=len(row["closing_at"][0]),
                        right_closures=len(row["closing_at"][1]),
                        limited=int(t["slew"][j].sum()),
                    )
                results[mode].extend(rows)
        totals = {
            k: dict(
                rollup(rows),
                **{f: sum(v[f] for v in rows) for f in ("limited", "left_closures", "right_closures")},
            )
            for k, rows in results.items()
        }
        check(
            read(location / "summary.json")
            == dict(
                verified=repeat,
                offline_n=640,
                online_queries=1664,
                changed_initial_proposal=changed,
                trials=proofs,
                rows=results,
                rollup=totals,
                paired_both_vs_base=compare(results["both"], results["base"]),
            ),
            "wrong optics scores",
        )
    return queries(verified, {g + "/" + m: 26 for g in "IJ" for m in ("base", "both")})


def intervals(base, initial, model):
    plan = cadence.readplan(base / "cadence.json")
    for repeat in (False, True):
        out = base / ("cadence-repeat" if repeat else "cadence")
        q = np.load(out / "initial.npy", allow_pickle=False)
        check(q.dtype == np.float32 and np.array_equal(q, initial.numpy()), "cadence starting state changed")
        result = cadence.summarize(plan, out, initial, model, base / "cadence" if repeat else None)
        check(result == read(out / "summary.json"), "cadence scores changed")
    return queries(
        result["trials"],
        {
            f"{g}/{mode}.{stride}": 650 // stride
            for g in "KL"
            for mode in ("common", "varied")
            for stride in (25, 10)
        },
    )


def grids(base):
    check(read(base / "relief.json") == relief.original(base), "wrong heights")
    path = base / "grid.json"
    check(checksum(path) == checksum(base / "grid-repeat.json"), "replay mismatch")
    studies = read(path)["studies"]
    check(len(studies) == 2 * len(relief.SETTINGS), "wrong grid count")
    for phase in ("learned", "fixed"):
        for n, w in relief.SETTINGS:
            r = studies[f"{phase}/n{n}-bend{w:.2f}"]
            check(
                (r["n"], r["weight"]) == (n, w) and r["summary"] == relief.summarize(r["rows"]),
                "invalid grid counts",
            )
            paths = [phase + "/" + g + "/large.select.both" for g in "GH"]
            check(
                set(r["trials"]) == set(paths)
                and [(v["path"], v["index"]) for v in r["rows"]]
                == [(p, j) for p in paths for j in range(16)],
                "unmatched grid trial",
            )
            for trial, h in r["trials"].items():
                check(h["source"] == checksum(base / trial / "trace.npz"), "jaw replay source differs")
                if (n, w) == relief.SETTINGS[0]:
                    t, info = load(base / trial)
                    for k in ("mesh", "held", "friction", "suppressed"):
                        check(
                            h[k] == sha256(np.ascontiguousarray(t[k])).hexdigest(), "control trace checksum"
                        )
    return sum(v["summary"]["n"] for v in studies.values())


def verify(base):
    model = read(base / "recover/E/large.select.none/report.json")["config"]["model"]
    q = np.load(base / "cadence/initial.npy", allow_pickle=False)
    replay = base / "replay/actions.npz"
    check(checksum(replay) == read(base / "replay/report.json")["sha256"], "changed recording")
    with np.load(replay, allow_pickle=False) as a:
        check_initial(a, q)
    initial = torch.from_numpy(q)
    counts = dict(
        offline_optics=substitutions(base, model),
        optics=optics(base, initial, model),
        cadence=intervals(base, initial, model),
        open_loop_grid=grids(base),
    )
    names = [
        "verification.json",
        "relief.json",
        "grid.json",
        "grid-repeat.json",
        "optics/report.json",
        "optics-repeat/report.json",
        *(s + t + "/summary.json" for s in ("optics", "cadence") for t in ("", "-repeat")),
    ]
    return dict(
        counts=counts,
        sha256={p: checksum(base / p) for p in names},
        scope="Offline check of separate paired trials. Re-run fold_receipt for original stages and fold_relief --replay for grid physics.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    receipt = verify(args.base)
    with args.out.open("x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
    print(receipt["counts"])

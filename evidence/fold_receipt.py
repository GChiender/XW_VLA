"""Offline cross-check of experiment receipts against archived output arrays.

Read-only apart from the requested new receipt. Does not run a GPU client,
simulate physics, render images or replace the independent reruns.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from evidence import fold_audit, fold_contact, fold_fixed, fold_guard, fold_recovery_summary, fold_regions
from evidence import fold_summary, fold_transfer, fold_wrists
from evidence.fold_audit import check
from evidence.fold_quality import load

SETS = {
    "holdout": ("holdout",),
    "adjust": ("ikdiagnostic", "ikretest", "forecast", "shoulder"),
    "validate": ("validate",),
    "recover": ("recover",),
    "fixed": ("fixed",),
    "learned": ("learned",),
}


def read(path):
    return json.loads(path.read_text())


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def reconcile(trials, audit, repeats):
    expected = {k for k, v in trials.items() if v["model"]}
    check(trials and set(trials) == set(audit) and expected == set(repeats), "unmatched receipts")
    for key, item in trials.items():
        fold_transfer.match_proof(item, audit[key], repeats.get(key))
    return dict(
        archives=len(trials),
        rollouts=sum(v["n"] for v in trials.values()),
        observations=sum(v["n"] * v["cycles"] for v in trials.values()),
        model_batches=len(expected),
        exact_queries=sum(v["exact_queries"] for v in repeats.values()),
    )


def trace_count(base):
    results = {}
    for phase, folders in SETS.items():
        trials = {}
        for folder in folders:
            spec = read(base / (("fixed" if folder == "learned" else folder) + ".json"))
            if folder == "learned":
                spec = spec[2:]
            paths = {g["name"] + "/" + case for g in spec for case in g["cases"]}
            actual = {
                f.parent.relative_to(base / folder).as_posix()
                for f in (base / folder).glob("*/*/report.json")
            }
            check(paths == actual, "incomplete folder " + folder)
            for key in sorted(paths):
                check(key not in trials, "duplicate case")
                path = base / folder / key
                cfg = read(path / "report.json")["config"]
                log = path / "trace.npz"
                with np.load(log, allow_pickle=False) as f:
                    sample = f["sample"]
                    n, cycles = sample.shape[:2]
                    check(
                        sample.shape == (16, 26, 50, 16)
                        and f["observed"].shape == (16, 26)
                        and f["state"].shape == (16, 681, 16),
                        "wrong trace shape",
                    )
                    check((cfg["batch"], cfg["cycles"]) == (n, cycles), "wrong run size")
                digest = checksum(log)
                check(digest == read(path / "report.json")["sha256"], "changed archive")
                trials[key] = dict(
                    n=n,
                    cycles=cycles,
                    sha256=digest,
                    helper=bool(cfg.get("sensor")),
                    model=cfg["model"]["weights"] == 813,
                    actions_sha256=sha256(sample.tobytes()).hexdigest(),
                )
        audit = read(base / (phase + "-audit.json"))
        repeat = read(base / (phase + "-repeat.json")) if phase != "fixed" else {}
        results[phase] = reconcile(trials, audit, repeat)
    total = {k: sum(r[k] for r in results.values()) for k in results["holdout"]}
    return dict(stages=results, total=total)


def rescore(base):
    original = fold_summary.summarize(base / "holdout", read(base / "holdout.json"))
    original["plan_sha256"] = checksum(base / "holdout.json")
    reports = {"summary": original}
    for phase, key in (("adjust", "adjust-summary"), ("validate", "transfer-summary")):
        reports[key] = fold_transfer.summarize(base, list(SETS[phase]), verified=True)
    reports["recovery-summary"] = fold_recovery_summary.summarize(base / "recover", verified=True)
    reports["fixed-summary"] = fold_fixed.summarize(base)
    output = {}
    for name, recomputed in reports.items():
        path = base / (name + ".json")
        check(json.loads(json.dumps(recomputed, allow_nan=False)) == read(path), "changed scores in " + name)
        output[name] = checksum(path)
    return output


def coverage(guard, contact):
    variants = "black grey white yellow freeze freeze1 desaturate occlude dim other".split()
    cases = {"clean", "swap"} | {s + "." + v for s in ["left", "right"] for v in variants}
    check(
        set(guard) == {s + "/large.select." + k for s in "EF" for k in ("none", "left", "right")},
        "incomplete sensor study",
    )
    check(all(set(trial["cases"]) == cases for trial in guard.values()), "missing sensor intervention")
    check(set(contact) == {"large", "vary"}, "missing contact layout")
    for layout, shifts in [("large", ("0", "0")), ("vary", ("30", "-30"))]:
        check(
            set(contact[layout]["proof"])
            == {s + "/" + layout + ".pi05.base.live.live." + d for s, d in zip("CD", shifts, strict=True)},
            "missing direct policy trajectory",
        )


def count_guard(row, pins, expected):
    def flags(key, shape):
        a = np.asarray(row[key])
        check(a.dtype == np.bool_ and a.shape == shape, "invalid " + key)
        return a

    n = len(pins)
    proposed, accepted, good = (flags(k, (n, 2)) for k in ("candidate", "retry", "good"))
    pause, duplicate, crossed = (flags(k, (n,)) for k in ("pause", "duplicate", "crossed"))
    changed = (proposed != expected).any(1)
    check(np.array_equal(pause, ~good.all(1) | duplicate | crossed), "wrong pause")
    check(np.array_equal(accepted, proposed & ~pause[:, None]), "unexpected retry")
    counts = dict(
        n=n,
        base_reopens=proposed.sum(),
        base_wrong_reopens=(proposed & pins).sum(),
        after_wrong_reopens=(accepted & pins).sum(),
        before_different=changed.sum(),
        accepted_different=(changed & ~pause).sum(),
        paused=pause.sum(),
        single_view_accepts_different=(changed & good.all(1)).sum(),
        accepted_reopens=accepted.sum(),
        accepted_needed=(accepted & ~pins).sum(),
        missing=(~pins).sum(),
    )
    check(
        all(type(row[k]) is int and row[k] == v for k, v in counts.items()), "recomputed guard counts differ"
    )


def check_study(phase, report, data, model, source=None):
    modes = {"wrists": fold_wrists.MODES, "regions": fold_regions.LABELS}[phase]
    check(report.get("modes") == list(modes) and report.get("model") == model, "wrong conditions or model")
    if phase == "regions":
        check(
            source is not None
            and report.get("source_sha256") == source
            and report.get("anchor_queries") == 320,
            "wrong region anchors",
        )
    check_layout(data)


def check_layout(data):
    layout = dict(
        ids=((40, 4), "int64"),
        target=((40, 25, 16), "float32"),
        state=((40, 16), "float32"),
        seeds=((40, 4), "int64"),
        views=((40, 4, 2), "S64"),
        tokens=((40, 200), "int64"),
        prediction=((40, 4, 4, 50, 16), "float32"),
    )
    check(set(layout) == set(data), "wrong study fields")
    for field, (shape, dtype) in layout.items():
        x = data[field]
        check(x.shape == shape and x.dtype == np.dtype(dtype), "wrong shape or type for " + field)


def offline(base):
    model = read(base / "recover/E/large.select.none/report.json")["config"]["model"]
    digest = None
    for phase, reduce in [("wrists", fold_wrists.score), ("regions", fold_regions.reductions)]:
        report, a = fold_regions.prior(base / phase)
        repeat, b = fold_regions.prior(base / (phase + "-repeat"))
        check_study(phase, report, a, model, digest)
        check_study(phase, repeat, b, model, digest)
        check(report["sha256"] == repeat["matches_archive"], "wrong repeated archive")
        check(report["n"] == repeat["n"] == 640 and report["digests"] == repeat["digests"], "repeat changed")
        check(all(np.array_equal(a[k], b[k]) for k in a), "repeated samples differ")
        for name, value in reduce(a).items():
            check(value == report[name] == repeat[name], "changed offline scores")
        if phase == "wrists":
            source = a
            digest = report["sha256"]
        else:
            for k in ("tokens", "ids", "seeds", "target", "state"):
                check(np.array_equal(source[k], a[k]), "unmatched paired windows")
            for j, (_, s, _, _) in enumerate(a["ids"]):
                check(s in (0, 1), "invalid hand")
                check(
                    np.array_equal(source["views"][j, [0, 1 + s]], a["views"][j, [0, 3]])
                    and (a["views"][j, :, 1 - s] == a["views"][j, 0, 1 - s]).all(),
                    "changed anchor images or unmodified wrist",
                )
                check(
                    np.array_equal(source["prediction"][j][:, [0, 1 + s]], a["prediction"][j][:, [0, 3]]),
                    "changed region controls",
                )
    guard = read(base / "guard.json")
    contact = read(base / "contact.json")
    coverage(guard["trials"], contact)
    check(guard["total"] == fold_guard.aggregate(guard["trials"]), "changed sensor counters")
    for path, trial in guard["trials"].items():
        t, r = load(base / "recover" / path)
        check(trial["sha256"] == r["sha256"], "different probe trace")
        i, k = np.nonzero(t["probe_inspect"])
        check(
            trial["rows"] == 16
            and np.array_equal(i, np.arange(16))
            and np.array_equal(i, trial["indices"])
            and np.array_equal(k, trial["cycles"]),
            "wrong probe indices",
        )
        pins = t["held"][i, k * 25]
        retry = t["retry"][i, k]
        clean = trial["cases"]["clean"]
        check(
            np.array_equal(pins, trial["pins"])
            and np.array_equal(clean["candidate"], retry)
            and np.array_equal(clean["extra"], t["extra_pixels"][i, k]),
            "unmatched inspection",
        )
        for row in trial["cases"].values():
            count_guard(row, pins, retry)
    split = {}
    for name in "EF":
        totals = fold_guard.aggregate({k: v for k, v in guard["trials"].items() if k.startswith(name + "/")})
        split[name] = {
            field: sum(t[field] for t in totals.values())
            for field in ("n", "paused", "base_wrong_reopens", "accepted_different", "after_wrong_reopens")
        }
    for key, trial in contact.items():
        rows = []
        for path, digest in trial["proof"].items():
            tr, r = load(base / "validate" / path)
            check(
                digest == r["sha256"] and path.startswith(("C/", "D/")) and r["config"]["kind"] == "pi05",
                "changed direct policy",
            )
            for j, row in enumerate(fold_contact.inspect(tr)):
                rows.append(dict(row, group=path[0], index=j))
        check(
            len(rows) == 32 and rows == trial["rows"] and trial["summary"] == fold_contact.reduce_rows(rows),
            "contact diagnosis changed: " + key,
        )
    baseproof = read(base / "baseline-audit.json")
    check(fold_audit.remeasure(base / "replay") == baseproof["replay"], "recording scores differ")
    return dict(
        replay_windows=baseproof["replay"]["n"],
        wrists_queries=640,
        regions_queries=640,
        region_reference_queries=320,
        guard_inputs=sum(t["n"] for t in guard["total"].values()),
        guard_pauses=sum(t["paused"] for t in guard["total"].values()),
        guard_by_group=split,
    )


def verify(base):
    print("Checking all trace hashes, observed pairs and repeated outputs", flush=True)
    receipt = trace_count(base)
    print(receipt["total"], flush=True)
    receipt["scores_sha256"] = rescore(base)
    print("All episode scores match", flush=True)
    receipt["offline"] = offline(base)
    receipt["scope"] = "offline recheck of trials and saved independent audits, not new rollouts"
    # The optional development proofs exist in the original archive only.
    # Keep unrelated later reruns in their own receipts.
    names = {name + "-audit.json" for name in (*SETS, "baseline", "dev1", "dev2")}
    names.update(name + "-repeat.json" for name in SETS if name != "fixed")
    names.update(("guard.json", "contact.json"))
    receipt["evidence_sha256"] = {
        name: checksum(base / name) for name in sorted(names) if (base / name).is_file()
    }
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    receipt = verify(args.base)
    with args.out.open("x") as file:
        json.dump(receipt, file, indent=2, allow_nan=False)

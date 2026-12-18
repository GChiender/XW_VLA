"""Score recovery only from saved history after the controller has exited."""

import argparse
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

from evidence.fold_audit import check, validate_trace
from evidence.fold_quality import load, quality
from evidence.fold_recover import validate
from evidence.fold_summary import compare, edge_stats
from evidence.fold_transfer import (
    augment_rows,
    check_config,
    check_match,
    describe,
    first_observation,
    match_proof,
)
from pi1.fold_env import fold_scores
from pi1.fold_probe import TEST_OFFSET, MIN_EXTRA


def paired_at(a, b, i, k, stride):
    """No camera, actual pins, predicted actions or inputs may diverge before repair."""
    for key in ("state", "command", "mesh", "held", "observed", "provided", "tokens", "sample", "noise"):
        stop = k * stride + 1 if key in ("state", "command", "mesh", "held") else k + 1
        check(np.array_equal(a[key][i, :stop], b[key][i, :stop]), "earlier divergence in " + key)


COUNTERS = (
    "inspected",
    "misses_seen",
    "retries",
    "restored",
    "incorrect_retries",
    "unnecessary_releases",
    "missing_not_retried",
    "valid_miss_unflagged",
    "valid_false_alarm",
    "invalid_missing",
    "invalid_views",
    "both_after",
    "faults_applied",
)


def outcomes(t, rows, stride):
    for i, v in enumerate(rows):
        v.update({k: 0 for k in COUNTERS})
        v.update(inspected_at=None, faults_applied=int(t["suppressed"][i].sum()))
        if "probe_inspect" not in t:
            continue
        decisions = np.flatnonzero(t["probe_inspect"][i])
        lifted = t["probe_lift"][i]
        reclosed = t["retry"][i]
        check(
            len(decisions) <= 1 and lifted.sum() <= 1 and not reclosed[~t["probe_inspect"][i]].any(),
            "unexpected retries",
        )
        check(
            np.array_equal(t["probe_inspect"][i, 1:], lifted[:-1]) and not t["probe_inspect"][i, 0],
            "inspection must immediately follow a lift",
        )
        if not len(decisions):
            continue
        k = int(decisions[0])
        frame = k * stride
        old = t["held"][i, frame]
        end = t["held"][i, frame + stride]
        redo = reclosed[k]
        valid = t["probe_visible"][i, k]
        flagged = t["extra_pixels"][i, k] < MIN_EXTRA
        released = (~t["held"][i, frame + 1 : frame + stride + 1]).any(0)
        # Even a regrasp that succeeds still counts a needless release.
        v.update(
            inspected=1,
            inspected_at=frame,
            pins_before=old.tolist(),
            pins_after=end.tolist(),
            both_after=int(end.all()),
            misses_seen=int((~old).sum()),
            retries=int(redo.sum()),
            restored=int((redo & ~old & end).sum()),
            incorrect_retries=int((redo & old).sum()),
            unnecessary_releases=int((old & released).sum()),
            missing_not_retried=int((~old & ~redo).sum()),
            valid_miss_unflagged=int((~old & valid & ~flagged).sum()),
            valid_false_alarm=int((old & valid & flagged).sum()),
            invalid_missing=int((~old & ~valid).sum()),
            invalid_views=int((~t["probe_visible"][i, k]).sum()),
            retry_hands=redo.tolist(),
            extra_pixels=t["extra_pixels"][i, k].tolist(),
        )
        if "closed" in t:
            opened = (~t["closed"][i, frame + 1 : frame + stride + 1]).any(0)
            check(np.array_equal(opened, redo), "unexpected gripper reopening")


def report_group(rows):
    return {**describe(rows), **{key: sum(r[key] for r in rows) for key in COUNTERS}}


def summarize(root, verified=False):
    manifest = root.with_suffix(".json")
    plan = json.loads(manifest.read_text())
    validate(plan)
    check({p.name for p in root.iterdir() if p.is_dir()} == {g["name"] for g in plan}, "extra groups")
    results = {}
    trials = {}
    for group in plan:
        name = group["name"]
        check(
            {p.name for p in (root / name).iterdir() if p.is_dir()} == set(group["cases"]),
            "incomplete experiment",
        )
        ref = None
        for fault in ("none", "left", "right"):
            baseline = None
            for mode in ("skip", "observe", "select", "always"):
                case = f"large.{mode}.{fault}"
                key = f"{name}/{case}"
                t, report = load(root / key)
                cfg = report["config"]
                check_config(cfg, group, "large.servo.branch.live.live.0")
                check(
                    (cfg["miss"], cfg["probe"], cfg["minimum"], tuple(cfg["offset"]))
                    == (fault, mode, MIN_EXTRA, TEST_OFFSET),
                    "wrong intervention",
                )
                validate_trace(t, cfg)
                check(
                    report["rows"] == fold_scores(t, cfg["scene"]["width"], cfg["scene"]["length"]),
                    "different result",
                )
                now = first_observation(t)
                if ref is None:
                    ref = now
                check_match(ref, now, True)
                scheduled = np.array([fault == "left", fault == "right"])
                applied = (t["closed"][:, 1:] & ~t["closed"][:, :-1]).any(1) & scheduled
                check(np.array_equal(applied, t["suppressed"]), "failure did not match first closing")
                batch = quality(t, report)
                edge_stats(t, batch)
                augment_rows(t, batch)
                outcomes(t, batch, cfg["stride"])
                check(len(batch) == cfg["batch"], "lost subject")
                for r in batch:
                    r["group"] = name
                if mode == "skip":
                    check("probe_lift" not in t, "unexpected verification")
                    skip = t
                else:
                    check("probe_lift" in t, "missing check")
                    for i, row in enumerate(batch):
                        if mode == "observe":
                            probes = np.flatnonzero(t["probe_lift"][i])
                            q = int(probes[0]) if len(probes) else cfg["cycles"] - 1
                            paired_at(skip, t, i, q, cfg["stride"])
                        else:
                            q = row["inspected_at"]
                            check(
                                np.array_equal(t["probe_inspect"][i], baseline["probe_inspect"][i]),
                                "unmatched timing",
                            )
                            paired_at(
                                baseline,
                                t,
                                i,
                                q // cfg["stride"] if q is not None else cfg["cycles"] - 1,
                                cfg["stride"],
                            )
                            check(
                                np.array_equal(t["extra_pixels"][i], baseline["extra_pixels"][i]),
                                "unmatched sensor",
                            )
                    if mode == "observe":
                        baseline = t
                results.setdefault(case, []).extend(batch)
                trials[key] = dict(
                    n=len(batch),
                    cycles=cfg["cycles"],
                    sha256=report["sha256"],
                    model=True,
                    helper=True,
                    actions_sha256=sha256(t["sample"].tobytes()).hexdigest(),
                    seconds=cfg["seconds"],
                    peak_bytes=int(t["peak_bytes"].max()),
                    p50_ms=float(np.median(t["ms"][0, 1:])),
                )
    if verified:
        audit = json.loads((root.parent / "recover-audit.json").read_text())
        repeated = json.loads((root.parent / "recover-repeat.json").read_text())
        check(set(audit) == set(repeated) == set(trials), "missing checks")
        for k, v in trials.items():
            match_proof(v, audit[k], repeated[k])
    paired = {
        k: compare(results["large.select." + k.split(".")[-1]], rows)
        for k, rows in results.items()
        if ".select." not in k
    }
    return dict(
        plan_sha256=sha256(manifest.read_bytes()).hexdigest(),
        verified=verified,
        trials=trials,
        rows=results,
        rollup={k: report_group(v) for k, v in results.items()},
        paired=paired,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verified", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    result = summarize(options.root, options.verified)
    with options.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    for k, r in result["rollup"].items():
        print(
            k,
            *(
                r[n]
                for n in (
                    "n",
                    "both",
                    "released",
                    "strict",
                    "inspected",
                    "retries",
                    "restored",
                    "unnecessary_releases",
                )
            ),
        )

"""Compare matched refinements without pooling development and new seeds."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from evidence.fold_audit import check, validate_trace
from evidence.fold_data import TASK, SOURCES
from evidence.fold_loop import SCENES
from evidence.fold_quality import load, quality
from evidence.fold_summary import edge_stats, rollup, compare, paired_prefix, intervention
from pi1.fold_env import fold_scores


def first_observation(t):
    fields = ("state", "mesh", "observed", "provided", "tokens", "sample")
    return {**{k: t[k][:, 0].copy() for k in fields}, **{k: t[k].copy() for k in ("noise", "friction")}}


def check_match(a, b, same_input):
    shared = ["state", "mesh", "observed", "noise", "friction"]
    if same_input:
        shared += ["provided", "tokens", "sample"]
    for k in shared:
        check(np.array_equal(a[k], b[k]), "not paired: " + k)


def normalized(case, group):
    *base, d = case.split(".")
    check(len(base) == 5 and d in ("0", str(group["shift"])), "unexpected condition")
    return ".".join([*base, ("0" if d == "0" else "shift")])


INTENT_FIELDS = ("intent_changes", "forecast_at_intent", "forecast_only_narrowing", "forecast_after_intent")


def augment_rows(t, rows):
    for i, r in enumerate(rows):
        r["original_target_error_mm"] = (
            float(t["ik_original_error"][i].max() * 1000) if "ik_original_error" in t else r["peak_ik_mm"]
        )
        r["height_adjustment_mm"] = (
            float(t["height_adjustment"][i].max() * 1000) if "height_adjustment" in t else 0.0
        )
        r["forecast_hand_blocks"] = int(t["anticipated_close"][i].sum()) if "anticipated_close" in t else 0
        r.update({k: 0 for k in INTENT_FIELDS})
        if "grasp" in t:
            grasp = t["grasp"][i]
            prior = np.vstack((np.zeros_like(grasp[:1]), grasp[:-1]))
            transition = grasp & ~prior
            r["intent_changes"] = int(transition.sum())
            if "anticipated_close" in t:
                forecast = t["anticipated_close"][i]
                w = t["sample"][i, :, :25][:, :, [7, 15]].clip(0.0, 0.088)
                narrowing = (w[:, -6:].mean(1) < 0.009) | ((w[:, :4].mean(1) - w[:, -4:].mean(1)) > 0.004)
                r["forecast_at_intent"] = int((forecast & transition).sum())
                r["forecast_only_narrowing"] = int((forecast & transition & ~narrowing).sum())
                r["forecast_after_intent"] = int((forecast & prior).sum())


def match_proof(item, audit, repeat):
    check(
        audit is not None
        and audit["sha256"] == item["sha256"]
        and item["n"] == audit["n"]
        and audit["resimulated"]
        and audit["cameras"]
        and audit["controller"] == item["helper"],
        "unverified simulator or camera",
    )
    if not item["model"]:
        check(repeat is None, "unpredicted model use")
        return
    check(
        repeat is not None
        and repeat["sha256"] == item["sha256"]
        and repeat["queries"] == repeat["exact_queries"] == item["n"] * item["cycles"]
        and repeat["max_difference"] == 0.0
        and repeat["original"] == repeat["recomputed"]
        and repeat["original"] == item.get("actions_sha256", repeat["original"]),
        "unverified prediction",
    )


def describe(rows):
    s = rollup(rows)
    for name in ("original_target_error_mm", "height_adjustment_mm", "end_height_mm"):
        s[name] = dict(mean=float(np.mean([v[name] for v in rows])), max=max(v[name] for v in rows))
    s["max_corner_gap_mm"] = max(max(v["corner_mm"]) for v in rows)
    s["forecast_hand_blocks"] = sum(r["forecast_hand_blocks"] for r in rows)
    for k in INTENT_FIELDS:
        s[k] = sum(r[k] for r in rows)
    for field, scope in [("outside_initial_mm", "initially_inside"), ("outside_peak_mm", "always_inside")]:
        inside = [r for r in rows if r[field] <= 0.001]
        s[scope] = dict(n=len(inside), strict=sum(r["strict"] for r in inside))
    return s


def check_config(cfg, g, case):
    layout, kind, version, mode, helper, d = case.split(".")
    model = kind in ("pi05", "servo")
    check(
        cfg["kind"] == kind
        and cfg["refinement"] == version
        and cfg["mode"] == mode
        and cfg["sensor"] == ("wrist" if kind != "pi05" else None)
        and cfg["mount"] is None
        and cfg["body_mode"] == helper
        and cfg["shift"] == int(d) / 1000.0
        and cfg["scene"] == json.loads(json.dumps(SCENES[layout]))
        and cfg["instruction"] == ("" if mode == "blank" else TASK)
        and all(cfg[k] == g[k] for k in ("seed", "batch", "cycles", "stride", "side"))
        and cfg["noise"] == [g["noise"] + 1000 * i for i in range(g["batch"])]
        and cfg["model"]["weights"] == (813 if model else 0)
        and cfg["sources"] == {k: v["revision"] for k, v in SOURCES.items()}
        and "RTX 4090" in cfg["device"],
        "metadata differ from manifest: " + case,
    )
    return layout, model


def check_plan(root, plan):
    check(
        len(plan) == 2 and len({p["name"] for p in plan}) == 2 and len({p["seed"] for p in plan}) == 2,
        "expected two different groups",
    )
    check(set(p.name for p in root.iterdir() if p.is_dir()) == {g["name"] for g in plan}, "incomplete groups")
    names = None
    for g in plan:
        tag = g["name"]
        check({p.name for p in (root / tag).iterdir() if p.is_dir()} == set(g["cases"]), "incomplete cases")
        current = {normalized(c, g) for c in g["cases"]}
        check(
            current and len(current) == len(g["cases"]) and current == (names or current), "unbalanced cases"
        )
        names = current


def summarize(base, folders, verified=False):
    subjects = {}
    first = {}
    trials = {}
    rows = {}
    plans = {}
    experiments = {}
    for fname in folders:
        root = base / fname
        manifest = root.with_suffix(".json")
        plan = json.loads(manifest.read_text())
        plans[fname] = sha256(manifest.read_bytes()).hexdigest()
        check_plan(root, plan)
        for group in plan:
            tag = group["name"]
            signature = {k: v for k, v in group.items() if k != "cases"}
            check(subjects.setdefault(tag, signature) == signature, "unequal scene or noise schedule")
            refs = {}
            for case in group["cases"]:
                name = normalized(case, group)
                path = root / tag / case
                key = tag + "/" + case
                check(key not in trials, "duplicate run " + key)
                t, report = load(path)
                cfg = report["config"]
                layout, model = check_config(cfg, group, case)
                validate_trace(t, cfg)
                check(
                    report["rows"] == fold_scores(t, cfg["scene"]["width"], cfg["scene"]["length"]),
                    "score mismatch",
                )
                now = first_observation(t)
                check_match(first.setdefault((tag, layout), now), now, False)
                if model and cfg["mode"] in ("live", "frozen"):
                    check_match(first.setdefault((tag, layout, "model"), now), now, True)
                batch = quality(t, report)
                check(len(batch) == group["batch"], "missing run")
                edge_stats(t, batch)
                augment_rows(t, batch)
                for row in batch:
                    row["group"] = tag
                rows.setdefault(name, []).extend(batch)
                item = dict(
                    n=len(batch),
                    cycles=cfg["cycles"],
                    sha256=report["sha256"],
                    model=model,
                    actions_sha256=sha256(t["sample"].tobytes()).hexdigest(),
                    helper=cfg["sensor"] is not None,
                    seconds=cfg["seconds"],
                    peak_bytes=int(t["peak_bytes"].max()),
                    p50_ms=float(np.median(t["ms"][0, 1:])),
                    p95_ms=float(np.percentile(t["ms"][0, 1:], 95)),
                )
                trials[key] = item
                if name == "large.servo.branch.live.live.0":
                    refs["normal"] = t
                elif name == "large.servo.branch.live.live.shift":
                    paired_prefix(refs["normal"], t, cfg["stride"], cfg["shift"])
                    refs["shift"] = t
                elif name in (
                    "large.servo.branch.live.frozen.shift",
                    "large.servo.branch.frozen.live.shift",
                    "large.servo.branch.blank.live.shift",
                    "large.servo.branch.black.live.shift",
                ):
                    intervention_type = {
                        "live": "freeze_locator",
                        "frozen": "freeze_model",
                        "blank": "blank",
                        "black": "black",
                    }[cfg["mode"]]
                    experiments[key] = intervention(
                        refs["shift"], t, cfg["stride"], intervention_type, side=cfg["side"]
                    )
    check(len(subjects) == 2, "must not pool development and evaluation seeds")
    for name, batch in rows.items():
        check(len(batch) == sum(g["batch"] for g in subjects.values()), "missing denominator " + name)
    if verified:
        prefix = "validate" if folders == ["validate"] else "adjust"
        audit = json.loads((base / (prefix + "-audit.json")).read_text())
        repeat = json.loads((base / (prefix + "-repeat.json")).read_text())
        check(
            set(audit) == set(trials) and set(repeat) == {k for k, v in trials.items() if v["model"]},
            "proof coverage",
        )
        for k, v in trials.items():
            match_proof(v, audit.get(k), repeat.get(k))
    comparisons = {}
    for name, r in rows.items():
        scene, _, _, _, _, shift = name.split(".")
        main = f"{scene}.servo.branch.live.live.{shift}"
        if name != main and main in rows:
            comparisons[name] = compare(rows[main], r)
    return dict(
        groups=subjects,
        manifests=plans,
        verified=verified,
        trials=trials,
        rows=rows,
        rollup={k: describe(v) for k, v in rows.items()},
        paired=comparisons,
        matched=experiments,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--development", action="store_true")
    p.add_argument("--verified", action="store_true")
    a = p.parse_args()
    folders = ["ikdiagnostic", "ikretest", "forecast", "shoulder"] if a.development else ["validate"]
    results = summarize(a.base, folders, a.verified)
    with a.out.open("x") as f:
        json.dump(results, f, allow_nan=False, indent=2)
    for name, s in results["rollup"].items():
        print(
            name,
            *(s[k] for k in ("n", "both", "released", "screen", "strict")),
            round(s["pair_mm"]["mean"], 2),
        )

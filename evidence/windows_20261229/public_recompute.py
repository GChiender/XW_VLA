#!/usr/bin/env python3
"""Verify bundled VLA score summaries with Python standard library only."""
from __future__ import annotations
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED = {
    "prior_same_input_baseline": {"both": 0, "released": 0, "screen": 0, "strict": 0},
    "condition_independent_baseline_warpcache": {"both": 0, "released": 0, "screen": 0, "strict": 0},
    "condition_width_swap_diagnostic_run1": {"both": 0, "released": 0, "screen": 0, "strict": 0},
    "condition_assist_corner_run1": {"both": 16, "released": 16, "screen": 16, "strict": 16},
}
SUMMARY_TO_CONDITION = {
    "prior_same_input_baseline": "prior_same_input_baseline",
    "independent_baseline": "condition_independent_baseline_warpcache",
    "width_swap_diagnostic": "condition_width_swap_diagnostic_run1",
    "assist_corner": "condition_assist_corner_run1",
}
AUDIT_TO_CONDITION = {
    "independent_baseline": "condition_independent_baseline_warpcache",
    "width_swap_diagnostic": "condition_width_swap_diagnostic_run1",
    "assist_corner": "condition_assist_corner_run1",
}
CONSERVATIVE_KEYS = (
    "screen", "open_end", "paired_iou", "support_fraction",
    "max_stretch", "worst_below_mm", "peak_ik_mm", "end_speed_mm_s",
)
NUMERIC_KEYS = set(CONSERVATIVE_KEYS) - {"screen", "open_end"}
EXPECTED_SCORER_HASHES = {
    "evidence/fold_quality.py": "132a1b9f70cc763feafe95761b53144748d6622d1874f293e661ecd46a6e0d36",
    "evidence/appearance_result.py": "f3722626d3ffeb1bbcac4f4dd50b6dd8b040549cb23af69e46293f443443e374",
}

def load_json(name: str):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))

def fail(message: str):
    raise SystemExit("PUBLIC_RECOMPUTE_FAIL: " + message)

def exact_int(value, label: str):
    if type(value) is not int:
        fail(label + " must be an integer")
    return value

def exact_bool(value, label: str):
    if type(value) is not bool:
        fail(label + " must be a boolean")
    return value

audit = load_json("stage_trace_audit.json")
strict = load_json("strict_score_recompute.json")
diagnosis = load_json("diagnosis_summary.json")
summary = load_json("stage_comparison_summary.json")

if audit.get("status") != "STAGE_TRACE_AUDIT_PASS":
    fail("stage audit status")
if strict.get("status") != "STRICT_SCORE_RECOMPUTE_PASS":
    fail("strict audit status")
if strict.get("scorer", {}).get("function") != "evidence.fold_quality.quality -> conservative":
    fail("scorer function summary")
source_hashes = strict.get("scorer", {}).get("source_hashes", {})
expected_hashes = {
    key: {"sha256": value, "size_bytes": (4081 if key.endswith("fold_quality.py") else 15558)}
    for key, value in EXPECTED_SCORER_HASHES.items()
}
if source_hashes != expected_hashes:
    fail("scorer source summary")

strict_items = strict.get("conditions")
if not isinstance(strict_items, list) or len(strict_items) != 4:
    fail("strict condition denominator groups")
strict_names = [item.get("condition") for item in strict_items]
if len(set(strict_names)) != 4 or set(strict_names) != set(EXPECTED):
    fail("strict condition names must be unique and complete")

strict_by_name = {}
for group in strict_items:
    name = group["condition"]
    exact_int(group.get("rows"), name + " denominator")
    if group["rows"] != 16:
        fail(name + " denominator must be 16")
    rows = group.get("row_checks")
    if not isinstance(rows, list) or len(rows) != 16:
        fail(name + " row_checks length")
    indexes = [row.get("index") for row in rows]
    if indexes != list(range(16)):
        fail(name + " row indexes")
    expected_count = 0
    screen_count = 0
    for row in rows:
        values = row.get("quality_inputs")
        if not isinstance(values, dict) or set(values) != set(CONSERVATIVE_KEYS):
            fail(name + " missing conservative input")
        exact_bool(values["screen"], name + " screen")
        exact_bool(values["open_end"], name + " open_end")
        exact_bool(row.get("base_screen"), name + " base_screen")
        if row["base_screen"] is not values["screen"]:
            fail(name + " row " + str(row["index"]) + " base_screen mismatch")
        screen_count += int(values["screen"])
        for key in NUMERIC_KEYS:
            value = values[key]
            if type(value) not in (int, float) or not math.isfinite(float(value)):
                fail(name + " " + key + " must be finite numeric and not boolean")
        computed = bool(
            values["screen"]
            and values["open_end"]
            and values["paired_iou"] >= 0.80
            and values["support_fraction"] >= 0.50
            and values["max_stretch"] <= 0.15
            and values["worst_below_mm"] <= 2.0
            and values["peak_ik_mm"] <= 2.0
            and values["end_speed_mm_s"] <= 1.0
        )
        exact_bool(row.get("strict"), name + " row strict")
        if row["strict"] is not computed:
            fail(name + " row " + str(row["index"]) + " strict mismatch")
        expected_count += int(computed)
    score = group.get("recomputed_score")
    if not isinstance(score, dict) or set(score) != {"both", "released", "screen", "strict"}:
        fail(name + " recomputed score fields")
    for key in score:
        exact_int(score[key], name + " " + key + " count")
    if score != EXPECTED[name]:
        fail(name + " strict/base score mismatch")
    if score["screen"] != screen_count:
        fail(name + " screen row sum mismatch")
    if group.get("strict_true_rows") != expected_count:
        fail(name + " strict true count")
    if group.get("strict_false_rows") != 16 - expected_count:
        fail(name + " strict false count")
    if name != "prior_same_input_baseline" and group.get("quality_inputs_present") is not True:
        fail(name + " quality input flag")
    strict_by_name[name] = expected_count

summary_items = summary.get("items")
if not isinstance(summary_items, list) or len(summary_items) != 4:
    fail("summary denominator groups")
summary_names = [item.get("name") for item in summary_items]
if len(set(summary_names)) != 4 or set(summary_names) != set(SUMMARY_TO_CONDITION):
    fail("summary names must be unique and complete")
for item in summary_items:
    summary_name = item["name"]
    condition = SUMMARY_TO_CONDITION[summary_name]
    score = item.get("score")
    if not isinstance(score, dict) or set(score) != {"both", "released", "screen"}:
        fail(summary_name + " base score fields")
    expected_base = {key: EXPECTED[condition][key] for key in ("both", "released", "screen")}
    if score != expected_base:
        fail(summary_name + " base score summary")
    strict_summary = item.get("strict_recomputed")
    if not isinstance(strict_summary, dict) or strict_summary.get("strict") != EXPECTED[condition]["strict"]:
        fail(summary_name + " strict summary")
    if "trace_path" in item:
        fail(summary_name + " private trace_path field")
    if item.get("trace_evidence") != {
        "prior_same_input_baseline": "evidence/prior_same_input_trace.raw.npz",
        "independent_baseline": "evidence/independent_baseline.trace.raw.npz",
        "width_swap_diagnostic": "evidence/width_swap_diagnostic.trace.raw.npz",
        "assist_corner": "evidence/assist_corner.trace.raw.npz",
    }[summary_name]:
        fail(summary_name + " relative trace evidence")
    if exact_int(item.get("batch"), summary_name + " batch") != 16:
        fail(summary_name + " batch")
    if exact_int(item.get("frames"), summary_name + " frames") != 681:
        fail(summary_name + " frames")
    if exact_int(item.get("cycles"), summary_name + " cycles") != 26:
        fail(summary_name + " cycles")

strict_by_trace = {item["condition"]: item for item in strict_items}
audit_items = audit.get("conditions")
if not isinstance(audit_items, list) or len(audit_items) != 3:
    fail("three stage audit groups")
audit_names = [item.get("condition") for item in audit_items]
if len(set(audit_names)) != 3 or set(audit_names) != set(AUDIT_TO_CONDITION):
    fail("audit names must be unique and complete")
for audit_item in audit_items:
    audit_name = audit_item["condition"]
    condition = AUDIT_TO_CONDITION[audit_name]
    strict_item = strict_by_trace[condition]
    if audit_item.get("raw_trace_sha256") != strict_item.get("trace_sha256"):
        fail(audit_name + " trace digest mismatch")
    if audit_item.get("score_summary_recomputed") != {
        key: EXPECTED[condition][key] for key in ("both", "released", "screen")
    }:
        fail(audit_name + " audit score mismatch")
    if audit_item.get("score_summary_report") != audit_item.get("score_summary_recomputed"):
        fail(audit_name + " report/audit score mismatch")
    if audit_item.get("score_matches_report") is not True:
        fail(audit_name + " score match flag")
    if exact_int(audit_item.get("batch"), audit_name + " batch") != 16:
        fail(audit_name + " batch")
    if exact_int(audit_item.get("cycles"), audit_name + " cycles") != 26:
        fail(audit_name + " cycles")

if diagnosis["events"]["left_open_edges"] != 0 or diagnosis["events"]["left_close_edges"] != 0:
    fail("diagnosis left events")

result = {
    "status": "PUBLIC_RECOMPUTE_PASS",
    "groups": 4,
    "rows": 64,
    "strict_counts": strict_by_name,
    "base_counts": {name: {key: values[key] for key in ("both", "released", "screen")} for name, values in EXPECTED.items()},
    "checks": [
        "unique complete group names",
        "4 x 16 denominators",
        "row indexes 0..15",
        "screen/open_end exact booleans",
        "six finite numeric conservative inputs",
        "row-level strict recomputation",
        "base both/released/screen cross-check",
        "strict summaries",
        "three stage audit digests and scores",
        "scorer source hashes",
        "relative trace evidence paths",
    ],
}
print(json.dumps(result, ensure_ascii=False, indent=2))

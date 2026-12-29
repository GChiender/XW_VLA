"""标准库公开数据复算器。

脚本只检查随附的轻量 JSON。完整模型、相机和仿真重跑仍依赖外部环境、权重和原始文件。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

EXPECTED_GROUPS = {
    "prior_same_input_baseline",
    "independent_baseline",
    "width_swap_diagnostic",
    "assist_corner",
    "independent_baseline_same_seed",
    "model_width_repair_independent_retry",
    "model_width_repair_same_input",
}
EXPECTED_STRICT = {
    "independent_baseline_same_seed",
    "model_width_repair_independent_retry",
    "model_width_repair_same_input",
}
EXPECTED_PAIR_CONDITIONS = {
    "prior_same_input_baseline",
    "independent_baseline_same_seed",
    "model_width_repair_independent_retry",
    "model_width_repair_same_input",
}
CONSERVATIVE_INPUTS = (
    "screen",
    "open_end",
    "paired_iou",
    "support_fraction",
    "max_stretch",
    "worst_below_mm",
    "peak_ik_mm",
    "end_speed_mm_s",
)
NUMERIC_QUALITY_INPUTS = (
    "paired_iou",
    "support_fraction",
    "max_stretch",
    "worst_below_mm",
    "peak_ik_mm",
    "end_speed_mm_s",
)


def fail(message: str) -> None:
    raise SystemExit("FAIL: " + message)


def exact_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        fail(f"{name} must be a JSON boolean")
    return value


def exact_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fail(f"{name} must be a finite number, not bool or other type")
    if not math.isfinite(float(value)):
        fail(f"{name} must be finite")
    return float(value)


def validate_finite(value: Any, name: str) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            fail(f"{name} is non-finite")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            validate_finite(item, f"{name}[{index}]")
    elif isinstance(value, dict):
        for key, item in value.items():
            validate_finite(item, f"{name}.{key}")


def scan_private(value: Any, where: str = "root") -> None:
    if isinstance(value, str):
        upper = value.upper()
        if ":\\" in value or upper.startswith(("C:/", "D:/", "C:\\", "D:\\")):
            fail(f"private absolute path in {where}")
    elif isinstance(value, dict):
        for key, item in value.items():
            scan_private(item, f"{where}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            scan_private(item, f"{where}[{index}]")


def load_json(root: Path, name: str) -> Any:
    raw = (root / name).read_bytes()
    if raw.startswith(b"\xef\xbb\xbf") or b"\r" in raw:
        fail(f"encoding error in {name}")
    value = json.loads(raw.decode("utf-8"))
    scan_private(value, name)
    validate_finite(value, name)
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--write-result", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()

    summary = load_json(root, "stage_b_summary.json")
    strict = load_json(root, "strict_score_recompute_all.json")
    pair = load_json(root, "pair_audit.json")
    counts = load_json(root, "count_audit.json")

    groups = summary.get("groups")
    if not isinstance(groups, list) or len(groups) != len(EXPECTED_GROUPS):
        fail("summary group count")
    names = [group.get("name") for group in groups]
    if set(names) != EXPECTED_GROUPS or len(names) != len(set(names)):
        fail("summary group names must be unique and complete")
    group_by_name = {group["name"]: group for group in groups}

    for name, group in group_by_name.items():
        if group.get("denominator") != 16:
            fail(f"{name} denominator")
        score = group.get("score")
        strict_score = group.get("strict")
        if not isinstance(score, dict) or not isinstance(strict_score, dict):
            fail(f"{name} score shape")
        for key in ("both", "released", "screen"):
            if type(score.get(key)) is not int or not 0 <= score[key] <= 16:
                fail(f"{name} base score {key}")
        if type(strict_score.get("strict")) is not int or not 0 <= strict_score["strict"] <= 16:
            fail(f"{name} strict score")

    count_conditions = counts.get("conditions")
    if counts.get("status") != "COUNT_AUDIT_PASS" or not isinstance(count_conditions, list):
        fail("count audit status")
    if {item.get("name") for item in count_conditions} != EXPECTED_GROUPS:
        fail("count audit group names")
    count_by_name = {item["name"]: item for item in count_conditions}
    for name, item in count_by_name.items():
        group = group_by_name[name]
        if item.get("kind") != group.get("kind"):
            fail(f"{name} kind mismatch")
        if item.get("trace_sha256") != group.get("trace_sha256"):
            fail(f"{name} trace digest mismatch")
        if item.get("batch") != 16 or item.get("cycles") != 26 or item.get("frames") != 681:
            fail(f"{name} dimensions")
        if item.get("observed_shape") != [16, 26]:
            fail(f"{name} observed shape")
        if item.get("observed_block_trajectory_denominator") != 16:
            fail(f"{name} observed trajectory denominator")
        if item.get("state_step_trajectory_denominator") != 16:
            fail(f"{name} state trajectory denominator")
        if item.get("observed_block_pair_denominator") != 400:
            fail(f"{name} observed block denominator")
        if item.get("state_step_pair_denominator") != 10880:
            fail(f"{name} state step denominator")
        if item.get("action_step_denominator") != 10400 or item.get("cycle_denominator") != 416:
            fail(f"{name} action or cycle denominator")
        for key, denominator in (
            ("observed_block_changed_trajectories", 16),
            ("observed_block_changed_pairs", 400),
            ("state_step_changed_trajectories", 16),
            ("state_step_changed_frame_pairs", 10880),
            ("action_diff_steps", 10400),
            ("repair_trigger_cycles", 416),
            ("width_swap_trigger_cycles", 416),
        ):
            if type(item.get(key)) is not int or not 0 <= item[key] <= denominator:
                fail(f"{name} count {key}")
        if len(item.get("action_diff_dim_counts", [])) != 16:
            fail(f"{name} action dimension count")
        if item.get("kind") in ("diagnostic_model_output_adapter", "diagnostic_fixed_channel_adapter"):
            if any(item["action_diff_dim_counts"][index] for index in range(16) if index not in (7, 15)):
                fail(f"{name} non-width action difference")
        if item.get("kind") == "autonomous_frozen_policy" and item["action_diff_steps"] != 0:
            fail(f"{name} direct policy action difference")
        if item["repair_trigger_cycles"] > 0 and item["action_diff_steps"] != item["repair_trigger_cycles"] * 25:
            fail(f"{name} repair trigger and action step mismatch")
        if len(item.get("held_frames", [])) != 2 or len(item.get("held_trajectory_count", [])) != 2:
            fail(f"{name} held shape")
        if any(value > 16 for value in item["held_trajectory_count"]):
            fail(f"{name} held trajectory denominator")

    strict_conditions = strict.get("conditions")
    if strict.get("status") != "STRICT_SCORE_RECOMPUTE_ALL_PASS" or not isinstance(strict_conditions, list):
        fail("strict audit status")
    if {item.get("condition") for item in strict_conditions} != EXPECTED_STRICT:
        fail("strict condition names")
    for condition in strict_conditions:
        name = condition["condition"]
        group = group_by_name[name]
        if condition.get("batch") != 16 or condition.get("cycles") != 26 or condition.get("frames") != 681:
            fail(f"{name} strict dimensions")
        if condition.get("trace_sha256") != group.get("trace_sha256"):
            fail(f"{name} strict trace digest")
        if not condition.get("quality_inputs_present") or len(condition.get("row_checks", [])) != 16:
            fail(f"{name} strict row presence")
        screen_sum = 0
        strict_sum = 0
        for index, row in enumerate(condition["row_checks"]):
            if row.get("index") != index:
                fail(f"{name} row index")
            base_screen = exact_bool(row.get("base_screen"), f"{name} row {index} base_screen")
            inputs = row.get("quality_inputs")
            if not isinstance(inputs, dict):
                fail(f"{name} row {index} quality inputs")
            for key in CONSERVATIVE_INPUTS:
                if key not in inputs:
                    fail(f"{name} row {index} missing {key}")
            exact_bool(inputs["screen"], f"{name} row {index} screen")
            exact_bool(inputs["open_end"], f"{name} row {index} open_end")
            exact_bool(row.get("strict"), f"{name} row {index} strict")
            for key in NUMERIC_QUALITY_INPUTS:
                exact_number(inputs[key], f"{name} row {index} {key}")
            if base_screen != inputs["screen"]:
                fail(f"{name} row {index} screen mismatch")
            expected_strict = bool(
                inputs["screen"]
                and inputs["open_end"]
                and inputs["paired_iou"] >= 0.80
                and inputs["support_fraction"] >= 0.50
                and inputs["max_stretch"] <= 0.15
                and inputs["worst_below_mm"] <= 2.0
                and inputs["peak_ik_mm"] <= 2.0
                and inputs["end_speed_mm_s"] <= 1.0
            )
            if row["strict"] != expected_strict:
                fail(f"{name} row {index} strict mismatch")
            screen_sum += int(base_screen)
            strict_sum += int(row["strict"])
        if condition["recomputed_score"]["screen"] != screen_sum or condition["recomputed_score"]["strict"] != strict_sum:
            fail(f"{name} strict row sums")
        if group["score"]["screen"] != screen_sum or group["strict"]["strict"] != strict_sum:
            fail(f"{name} summary strict cross-check")

    pair_conditions = pair.get("conditions")
    if pair.get("status") != "PAIR_AUDIT_PASS" or not isinstance(pair_conditions, list):
        fail("pair audit status")
    if {item.get("condition") for item in pair_conditions} != EXPECTED_PAIR_CONDITIONS:
        fail("pair condition names")
    pair_by_name = {item["condition"]: item for item in pair_conditions}
    for name, item in pair_by_name.items():
        group = group_by_name[name]
        count = count_by_name[name]
        if item.get("kind") != group.get("kind") or item.get("trace_sha256") != group.get("trace_sha256"):
            fail(f"{name} pair metadata mismatch")
        if item.get("batch") != 16 or item.get("cycles") != 26 or item.get("frames") != 681:
            fail(f"{name} pair dimensions")
        if item.get("score") != group.get("score"):
            fail(f"{name} pair score mismatch")
        if item.get("applied_policy_prefix_difference_steps") != count.get("action_diff_steps"):
            fail(f"{name} action difference steps mismatch")
        if item.get("repair_applied_true") != count.get("repair_trigger_cycles"):
            fail(f"{name} repair trigger mismatch")
        if item.get("held_true_frames") != count.get("held_frames"):
            fail(f"{name} held frame mismatch")
        if item.get("held_trajectory_count") != count.get("held_trajectory_count"):
            fail(f"{name} held trajectory mismatch")

    for pair_item in pair.get("pairs", []):
        for key in (
            "same_scene_seed",
            "same_noise_base",
            "initial_state_equal",
            "initial_observation_equal",
            "first_policy_output_equal",
            "noise_equal",
        ):
            if not exact_bool(pair_item.get(key), f"pair {pair_item.get('pair')} {key}"):
                fail(f"pair {pair_item.get('pair')} {key} false")
        if pair_item.get("later_state_equal") or pair_item.get("later_observation_equal") or pair_item.get("later_policy_output_equal"):
            fail(f"pair {pair_item.get('pair')} feedback did not diverge")
        if pair_item.get("later_state_difference_trajectories") != 16 or pair_item.get("later_state_frame_pair_denominator") != 10880:
            fail(f"pair {pair_item.get('pair')} state units")
        if pair_item.get("later_observation_difference_trajectories") != 16 or pair_item.get("later_observation_block_denominator") != 400:
            fail(f"pair {pair_item.get('pair')} observation units")

    direct = pair_by_name["independent_baseline_same_seed"]
    repaired_new = pair_by_name["model_width_repair_independent_retry"]
    repaired_same = pair_by_name["model_width_repair_same_input"]
    if direct["applied_equals_policy_prefix"] is not True:
        fail("direct policy action provenance")
    if repaired_new["applied_equals_policy_prefix"] is not False or repaired_same["applied_equals_policy_prefix"] is not False:
        fail("adaptive action provenance")

    result = {
        "status": "PUBLIC_RECOMPUTE_PASS",
        "groups_checked": len(groups),
        "count_conditions_checked": len(count_conditions),
        "strict_conditions_checked": len(strict_conditions),
        "strict_rows_checked": sum(len(item["row_checks"]) for item in strict_conditions),
        "pairs_checked": len(pair.get("pairs", [])),
        "checks": [
            "unique group names, types and denominators",
            "trajectory, block, step, action and cycle units",
            "exact booleans, finite numeric quality inputs and non-finite rejection",
            "three conditions row-level eight-input strict sums",
            "count, pair, strict and summary cross-checks",
            "held frames and held trajectory cross-checks",
            "initial input and first policy output pairing",
            "later feedback divergence and action provenance",
        ],
    }
    if args.write_result:
        (root / "public_recompute_result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

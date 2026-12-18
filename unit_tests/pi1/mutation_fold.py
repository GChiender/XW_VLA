"""Post-hoc sensitivity checks in disposable copies. Never edits the working tree."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


MUTANTS = [
    (
        "pi1/cloth4090",
        "+ angle).sin()",
        "- angle).sin()",
        "env.FrameTests.test_mounted_yaw_and_pre_grasp_shift_use_table_axes",
    ),
    (
        "pi1/fold_env",
        "command = sample[:, :stride]",
        "command = sample[:, -stride:]",
        "loop.LoopTests.test_policy_sees_executed_state_and_only_first_two_frames_run",
    ),
    (
        "evidence/fold_page",
        "return start + int(np.argmax",
        "return 1 + start + int(np.argmax",
        "page.PageDataTests.test_frame_showing_peak_is_between_grasp_and_release",
    ),
    (
        "pi1/fold_reach",
        "-0.4 * math.pi, 0.4 * math.pi",
        "-0.5 * math.pi, 0.5 * math.pi",
        "reach.TimingTests.test_same_shoulder_branch_keeps_real_actuator_and_proposal_bounds",
    ),
    (
        "pi1/fold_reach",
        "(ahead < 0.009)",
        "(ahead < 0.0)",
        "reach.TimingTests.test_forecast_uses_only_the_same_model_call_and_preserves_motion",
    ),
    (
        "evidence/fold_transfer",
        '"noise", "friction"]',
        '"noise"]',
        "transfer.TransferTests.test_pair_requires_same_friction_state_pixels_and_first_proposal",
    ),
    (
        "evidence/fold_transfer",
        "transition = grasp & ~prior",
        "transition = grasp",
        "transfer.TransferTests.test_only_first_intent_is_a_commit_and_existing_narrowing_is_not_new",
    ),
    (
        "evidence/fold_summary",
        "result = dict(query=query)",
        "result = dict(query=query+1)",
        "transfer.TransferTests.test_black_model_camera_is_an_intervention_at_query_zero_only",
    ),
    (
        "pi1/fold_probe",
        "self.intent & ~self.suppressed",
        "self.intent",
        "probe.MissTests.test_fault_is_once_on_rising_edge_not_sustained_or_cross_hand",
    ),
    (
        "evidence/fold_recovery_summary",
        "else k + 1",
        "else k",
        "probe.ProofTests.test_check_only_diverges_after_the_inspection_query",
    ),
    (
        "pi1/fold_guard",
        "(changed >= 80)",
        "(changed >= 0)",
        "guard.ViewTests.test_detects_stuck_previous_image_with_tiny_noise_during_active_motion",
    ),
    (
        "evidence/fold_recovery_page",
        "frame=step,",
        "frame=step+1,",
        "page.PageDataTests.test_recovery_view_links_counterfactuals_to_the_correct_decision_frame",
    ),
    (
        "evidence/fold_contact",
        "sheet=norm(near - along(y))",
        "sheet=norm(near)",
        "contact.ContactTests.test_distances_to_interior_edge_and_designated_corner_under_rigid_motion",
    ),
    (
        "evidence/fold_contact",
        "eligible[:, 0] = closed[:, 0]",
        "eligible[:, 0] = False",
        "contact.ContactTests.test_initial_closure_and_later_true_edges_count_not_closed_dwell",
    ),
    (
        "pi1/fold_guard",
        "retry=proposed & ~pause[:, None]",
        "retry=proposed",
        "guard.ViewTests.test_plain_grey_spoofs_frozen_gate_and_the_check_must_withhold_both_hands",
    ),
    (
        "pi1/fold_guard",
        "~good.all(-1)",
        "~good.any(-1)",
        "guard.ViewTests.test_if_one_camera_loses_colour_the_other_must_not_be_opened",
    ),
    (
        "pi1/fold_env",
        "paired = pins.all(-1)",
        "paired = pins.any(-1)",
        "loop.LoopTests.test_no_pair_no_release_and_real_fold_are_separated",
    ),
    (
        "evidence/fold_encode",
        "if self.files !=",
        "if self.files and self.files !=",
        "page.PageDataTests.test_export_refuses_an_incomplete_or_invalid_recording",
    ),
    (
        "evidence/fold_recovery_summary",
        "~old & valid & ~flagged",
        "~old & ~flagged",
        "probe.ProofTests.test_observing_a_miss_is_distinct_from_acting_on_it",
    ),
    (
        "evidence/fold_recovery_summary",
        "redo & ~old & end",
        "redo & old & end",
        "probe.ProofTests.test_missing_hand_decision_is_compared_with_actual_pins_only_afterwards",
    ),
    (
        "pi1/fold_probe",
        'miss in ("left", "both")',
        'miss in ("none","left", "both")',
        "probe.MissTests.test_control_path_matches_original_step_when_unperturbed",
    ),
    (
        "pi1/fold_probe",
        "def evidence(q, rgb, corners):",
        "def evidence(q, rgb, corners, contact=None):",
        "probe.ProbeTests.test_detector_uses_only_present_rgb_pose_and_prior_corner_estimate",
    ),
    (
        "pi1/fold_reach",
        "or not torch.isfinite(target).all()",
        "or not torch.isfinite(target).any()",
        "reach.JointLimitTests.test_moving_the_goal_close_to_the_elbow_does_not_force_divergence",
    ),
    (
        "evidence/fold_extension",
        'mode not in ("live", "frozen")',
        "mode is None",
        "reach.TimingTests.test_refined_controllers_reject_unknown_kind_or_forecasting_for_clock",
    ),
    (
        "evidence/fold_transfer",
        '("0" if d == "0" else "shift")',
        '"shift"',
        "transfer.TransferTests.test_shifted_scene_names_do_not_collapse_with_no_disturbance",
    ),
    (
        "evidence/fold_transfer",
        'float(t["ik_original_error"][i].max() * 1000)',
        'r["peak_ik_mm"]',
        "transfer.TransferTests.test_signed_trajectory_changes_remain_separate_from_solver_error",
    ),
    (
        "evidence/fold_transfer",
        'and repeat["max_difference"] == 0.0',
        'and repeat["max_difference"] <= 0.1',
        "transfer.TransferTests.test_reject_missing_coverage_and_unverified_reinference",
    ),
]


def verify(work, tests):
    result = subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "-v", *tests],
        cwd=work,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return {"exit": result.returncode, "stderr": result.stderr, "stdout": result.stdout}


def run(dest):
    if dest.exists():
        raise FileExistsError(dest)
    results = []
    root = Path(__file__).resolve().parents[2]
    with TemporaryDirectory() as folder:
        work = Path(folder)
        for pkg in ("pi1", "tests", "evidence"):
            (work / pkg).mkdir()
            for src in (root / pkg).glob("*.py"):
                shutil.copyfile(src, work / pkg / src.name)
        for src in (root / "evidence").glob("*sources.json"):
            shutil.copyfile(src, work / "evidence" / src.name)
        for path, original, changed, name in MUTANTS:
            target = work / (path + ".py")
            src = target.read_text()
            if src.count(original) != 1:
                raise ValueError("changed fixture: " + path)
            test = "tests.test_fold_" + name
            target.write_text(src.replace(original, changed))
            try:
                rec = verify(work, [test])
            finally:
                target.write_text(src)
            caught = (
                rec["exit"] == 1
                and "FAILED (failures=1)" in rec["stderr"]
                and "AssertionError" in rec["stderr"]
            )
            print(test, "assertion failure" if caught else rec["stderr"][-200:], flush=True)
            results.append(
                dict(
                    file=path + ".py",
                    original=original,
                    changed=changed,
                    sha256=sha256(src.encode()).hexdigest(),
                    test=test,
                    caught=caught,
                    **rec,
                )
            )
        clean = verify(work, [r["test"] for r in results])
    with dest.open("x") as f:
        json.dump(dict(mutants=results, restored=clean), f, indent=2)
    if (
        not all(r["caught"] for r in results)
        or clean["exit"]
        or f"Ran {len(MUTANTS)} tests" not in clean["stderr"]
    ):
        raise ValueError("unexpected sensitivity result or baseline error")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.out)

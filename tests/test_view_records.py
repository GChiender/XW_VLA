import hashlib
import json
import math
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs/multiview"


def load(name):
    return json.loads((RUNS / name).read_text())


def digest(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


class ViewRecords(unittest.TestCase):
    def test_closed_loop_trials_obey_pairing_and_actual_trigger_counts(self):
        from evidence.replay_multiview import CASES

        count = 0
        for name in CASES:
            if not name.startswith(("main_", "faults_", "retry_", "repeat_", "timing_")):
                continue
            data = load(name)
            self.assertEqual(data["pairs"], 256)
            self.assertEqual(data["policy_hash"], digest("runs/gqa/model.pt"))
            weight = name[-7:-5] if name.startswith("repeat") else "31"
            self.assertEqual(data["memory_hash"], digest(f"runs/recall_wide/{weight}_motion.pt"))
            for scenario, conditions in data["cases"].items():
                for condition, group in conditions.items():
                    base = set(group["fixed" if "fixed" in group else "front"]["failures"])
                    for method, r in group.items():
                        if method == "delay":
                            continue
                        count += 1
                        with self.subTest(file=name, scene=scenario, condition=condition, method=method):
                            failed = set(r["failures"])
                            self.assertEqual(len(failed), len(r["failures"]))
                            self.assertTrue(failed.issubset(range(512)))
                            self.assertEqual(len(failed) + r["success"], 512)
                            self.assertEqual(r["wrong_stop"] + r["not_stopped"], len(failed))
                            self.assertEqual(r["pairs_both"], 256 - len({i % 256 for i in failed}))
                            self.assertEqual(
                                (r["fixed"], r["lost"]), (len(base - failed), len(failed - base))
                            )
                            self.assertLessEqual(len(r["attempts"]), 3)
                            for attempt in r["attempts"]:
                                self.assertLessEqual(attempt["ticks"], 24 * attempt["active"])
                            for key in ("active", "ticks", "no_touch", "wrong_touch"):
                                self.assertEqual(r[key], sum(x[key] for x in r["attempts"]))
                            self.assertEqual(r["departures"], sum(x["slipped"] for x in r["attempts"]))
                            self.assertEqual(r["departures"], sum(r["votes_per_departure"]))
                            self.assertEqual(
                                r["departures"], sum(r[k] for k in ("once", "twice", "missed", "other"))
                            )
                            self.assertEqual(
                                r["triggered"], r["departures"] + sum(x["failed"] for x in r["attempts"])
                            )
                            self.assertLessEqual(r["slip_recovered"], min(r["success"], r["departures"]))
                            if scenario == "slip":
                                self.assertEqual(r["slip_recovered"], r["recovered"])
        self.assertGreater(count, 300)

    def test_actual_misses_and_retries_are_traceable(self):
        trace = load("retry_3347519.json")["traces"]["slip/front_hidden/fuse"]["405"]
        self.assertEqual([a["ticks"] for a in trace[1:]], [24, 8, 6])
        self.assertEqual([a["slipped"] for a in trace[1:]], [False, True, False])
        self.assertEqual(trace[-1]["actual"], [1, 1])
        self.assertEqual(
            load("main_17506123.json")["cases"]["miss_return"]["clear"]["fuse"]["failures"], [459]
        )
        for k in ("blackout", "front_turn", "side_turn"):
            r = load("faults_17506123.json")["cases"]["slip"][k]["fuse"]
            self.assertEqual((r["departures"], r["unresolved"], r["success"]), (511, 512, 0))

    def test_regenerate_final_attempt_failure_without_changing_budget(self):
        from pi1.view_eval import trial
        from pi1.evaluate_packing import examples
        from pi1.recall_eval import read_model
        from pi1.train import load as policy

        memory, _ = read_model(ROOT / "runs/recall_wide/31_motion.pt")
        model, _ = policy(ROOT / "runs/gqa/model.pt")
        result = trial(
            memory, model, pairs=256, seed=17506123, scenario="miss_return", condition="clear", fusion="fuse"
        )
        row = examples(result, [459])
        self.assertEqual(row, load("return_459.json"))
        trace = row["459"]["trace"]
        self.assertEqual([t["ticks"] for t in trace], [7, 24, 5])
        self.assertEqual(trace[-1]["actual"], trace[-1]["estimated"])
        self.assertEqual(trace[-1]["actual"], [0, 1])

    def test_two_deadline_runs_and_static_followup(self):
        for seed in (7020319, 38055721):
            r = load(f"timing_{seed}.json")
            self.assertEqual(r["decision"], 5 + r["wait_ticks"])
            for lag, scores in {
                "2": [512] * 3,
                "3": [0, 512, 512],
                "6": [0, 512, 512],
                "8": [0, 512, 0],
                "9": [0] * 3,
                "reordered": [0, 512, 512],
            }.items():
                row = r["cases"]["slip"][lag]
                self.assertEqual([row[k]["slip_recovered"] for k in ("fixed", "decision", "guard")], scores)
            self.assertEqual(r["cases"]["slip"]["8"]["guard"]["once"], 512)
            self.assertEqual(r["cases"]["ordinary"]["8"]["guard"]["unresolved"], 512)

    def test_encoder_comparison_same_media_same_rows_and_frozen_weights(self):
        from evidence.openarm_replay import SOURCES
        from evidence.vision_probe import MODEL
        from pi1.openarm import CAMERAS

        for name, rec in load("openarm.json").items():
            encoded = load(f"dino_{name}.json")
            self.assertEqual(rec["policy_sha256"], digest("runs/gqa/model.pt"))
            self.assertEqual(rec["revision"], SOURCES[name]["revision"])
            self.assertEqual(rec["revision"], encoded["revision"])
            self.assertEqual(encoded["model_revision"], MODEL["revision"])
            self.assertEqual(encoded["rgb_sha256"], rec["rgb_sha256"])
            self.assertEqual(tuple(rec["cameras"]), CAMERAS[name])
            self.assertEqual(sum(v["frames"] for v in rec["videos"].values()), 3 * rec["frames"])
            for phase in ("full", "late"):
                r = rec[phase]
                for v in (r, encoded["16"][phase], encoded["224"][phase]):
                    for key in ("action_span", "queries", "query_rows", "reference_windows", "test_episodes"):
                        self.assertEqual(r[key], v[key])
                    self.assertEqual(len(set(v["query_rows"])), v["queries"])
                    for control in ("state", "clock", "hold_state", "pixels"):
                        self.assertEqual(v["scores_per_episode"][control], r["scores_per_episode"][control])
                    for matches in v["matches"].values():
                        self.assertLess(max(matches) + v["lead_ticks"], min(v["query_rows"]))
                        self.assertEqual(len(matches), v["queries"])
                    for method, errors in v["errors"].items():
                        series = v["scores_per_episode"][method]
                        self.assertEqual(len(series), v["test_episodes"])
                        self.assertTrue(all(math.isfinite(x) and x >= 0 for x in series))
                        self.assertAlmostEqual(sum(series) / len(series), errors["mean"], places=12)
                        scaled = [a / b for a, b in zip(errors["native_mae"], v["action_span"], strict=True)]
                        self.assertAlmostEqual(sum(scaled) / len(scaled), errors["mean"], places=12)

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs/multiview"


def load(name):
    return json.loads((RUNS / (name + ".json")).read_text())


class ReportTests(unittest.TestCase):
    def test_recompute_every_smol_verification_and_statistical_summary(self):
        from evidence.openarm_smol import merge
        from evidence.view_stats import matched, retrieval, DRAWS, SEED

        smol = load("smol")
        self.assertEqual(smol, merge([smol]))
        self.assertEqual(smol["queries"], 315)
        self.assertEqual(smol["protocol"]["model_parameters"], load("smol_header")["model"]["parameters"])
        self.assertEqual(smol["max_mask_error"], 0)
        controls = load("controls")
        stats = load("statistics")
        self.assertEqual(stats["seed"], SEED)
        self.assertEqual(stats["draws"], DRAWS)
        self.assertEqual(retrieval(RUNS), stats["retrieval"])
        self.assertEqual(matched(smol, controls), stats["matched"])
        self.assertEqual(controls["common_scored_actions"], 0)
        self.assertEqual(stats["matched"]["switch"]["queries"], 40)
        self.assertEqual(stats["matched"]["event_counts"], {"right": 33, "left": 25, "both": 18})
        self.assertEqual(len(controls["reference_rows"]), 84)
        self.assertEqual((controls["motion_references"], controls["motion_queries"]), (74, 275))
        self.assertEqual(controls["reference_rgb16_equal_by_camera"], [0, 0, 0])
        for i in range(3):
            errors = controls["alignment"]["mae_by_lag"]
            self.assertLess(errors["0"][i], min(v[i] for k, v in errors.items() if k != "0"))

    def test_summary_rejects_truncated_or_unpaired_data(self):
        from evidence.view_stats import matched

        smol = load("smol")
        for key in ("query_rows", "reference_rows", "switch", "query_frames", "query_episodes"):
            altered = load("controls")
            altered[key] = altered[key][1:]
            with self.subTest(key=key), self.assertRaises(ValueError):
                matched(smol, altered)
        controls = load("controls")
        for k in ("state", "normal"):
            bad = deepcopy(smol)
            bad["mean"][k] *= 2
            with self.assertRaises(ValueError):
                matched(bad, controls)
        controls["matches"]["images"][0] = controls["query_rows"][0]
        with self.assertRaises(ValueError):
            matched(smol, controls)

    def test_scoring_rejects_missing_keys_wrong_pools_and_invalid_switch_types(self):
        from evidence.view_stats import matched

        smol = load("smol")
        bad_cases = []
        for _ in range(6):
            bad_cases.append(load("controls"))
        bad_cases[0]["switch"][0][0] = "False"
        bad_cases[1]["matches"].pop("state_images")
        bad_cases[2]["matches"]["state_motion"][1] = bad_cases[2]["reference_rows"][0]
        bad_cases[3]["errors"]["state_images"]["per_query"][0] = -1
        bad_cases[4]["common_scored_actions"] = 1
        bad_cases[5]["errors"]["state"]["mean"] += 1
        for i, controls in enumerate(bad_cases):
            with self.subTest(i=i), self.assertRaises(ValueError):
                matched(smol, controls)

    def test_scoring_can_read_recomputed_inputs_in_another_directory(self):
        from evidence.view_stats import main
        from unittest.mock import patch
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as d:
            out = str(Path(d) / "stats.json")
            with patch("sys.argv", ["view_stats", "--input-dir", d, "--out", out]):
                with self.assertRaises(FileNotFoundError):
                    main()
            self.assertFalse(Path(out).exists())

    def test_per_layer_evidence_recomputes_the_separate_replay(self):
        from evidence.cache_report import report

        r = load("cache")
        self.assertEqual(report([r], load("smol")), r)
        self.assertEqual(len(r["rows"]), 80)
        worst = max(r["rows"], key=lambda row: row["max_error"])
        self.assertEqual((worst["episode"], worst["offset"]), (12, 150))
        self.assertEqual(r["paired"]["previous"]["higher"], 40)
        probe = load("batch_12")
        self.assertEqual(probe["protocol"], r["protocol"])
        self.assertEqual(len(probe["rows"]), 2)
        for row in probe["rows"]:
            checks = row.pop("batch_check")
            self.assertIn(row, r["rows"])
            self.assertEqual(checks["same_width_max"], 0)
            self.assertEqual(checks["other_rows_max"], 0)
            self.assertEqual(checks["expanded_width_max"], row["max_error"])

    def test_small_model_cases_retain_seed_budget_and_episodes(self):
        from pi1.cache_loop import SEEDS, SCHEDULES
        from evidence.step_budget import REACH, PACK, compare

        orig = load("cache_loop")
        extra = load("step_budget")
        self.assertEqual(len(set((*REACH, *PACK, *SEEDS))), 13)
        for r in (orig, extra):
            self.assertEqual(r["policy_hash"], sha256((ROOT / "runs/gqa/model.pt").read_bytes()).hexdigest())
        self.assertEqual(list(map(int, orig["cases"])), list(SEEDS))
        self.assertEqual(list(map(int, extra["reach"])), list(REACH))
        self.assertEqual(list(map(int, extra["packing"])), list(PACK))
        for results in orig["cases"].values():
            self.assertEqual(set(results), set(SCHEDULES))
            for key, row in results.items():
                self.assertEqual(row["successes"], 256 - len(set(row["failures"])))
                self.assertEqual(row["expert_forwards"] % SCHEDULES[key][0], 0)
        for results in extra["reach"].values():
            self.assertEqual(compare(results["8"], results["2"]), results["paired"])
            for k in ("2", "8"):
                self.assertEqual(results[k]["successes"] + len(results[k]["failures"]), 256)
        for trial in extra["packing"].values():
            self.assertEqual(set(trial), {"ordinary", "slip", "miss_return"})
            for results in trial.values():
                self.assertEqual(compare(results["8"], results["2"]), results["paired"])
                for k in ("2", "8"):
                    self.assertEqual(results[k]["success"] + len(results[k]["failures"]), 512)
                    self.assertLessEqual(results[k]["ticks"], results[k]["active"] * 24)

    def test_external_retrieval_cannot_hide_missing_or_wrong_reference_data(self):
        from evidence.view_stats import retrieval
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as folder:
            root = Path(folder)
            for key in ("block", "handover"):
                name = f"dino_{key}.json"
                (root / name).write_bytes((RUNS / name).read_bytes())
            for change in ("empty", "only_one", "revision", "short", "short_queries", "outside_pool"):
                original, dino = load("openarm"), load("dino_handover")
                base = original["handover"]
                if change == "revision":
                    base["revision"] = dino["revision"] = "other"
                if change in ("empty", "only_one"):
                    original.pop("block")
                    if change == "empty":
                        original.pop("handover")
                for reports in (base, dino["16"], dino["224"]):
                    r = reports["full"]
                    if change == "short":
                        for series in r["scores_per_episode"].values():
                            series.pop()
                    if change == "short_queries":
                        r["query_rows"].pop()
                        r["queries"] -= 1
                        for ids in r["matches"].values():
                            ids.pop()
                    if change == "outside_pool":
                        r["matches"]["all"][0] = r["query_rows"][0]
                (root / "openarm.json").write_text(json.dumps(original))
                (root / "dino_handover.json").write_text(json.dumps(dino))
                with self.subTest(change=change), self.assertRaises(ValueError):
                    retrieval(root)

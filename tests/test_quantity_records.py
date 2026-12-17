import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class QuantityRecords(unittest.TestCase):
    def test_all_new_experiments_have_replay_commands(self):
        from evidence.replay_quantity import RUNS

        saved = {
            p.relative_to(ROOT).as_posix()
            for section in ("quantity", "visibility", "edge")
            for p in (ROOT / "runs" / section).glob("*.json")
        }
        self.assertEqual(saved | {"runs/recall_wide/loop.json", "QUANTITY_DEMO.html"}, set(RUNS))
        for cmd in RUNS.values():
            self.assertNotIn("--out", cmd)

    def test_paired_summaries_match_each_saved_failure_set(self):
        files = list((ROOT / "runs/quantity").glob("*.json")) + [ROOT / "runs/edge/holdout.json"]
        for path in files:
            data = json.loads(path.read_text())
            for group in data.get("cases", {}).values():
                base = set(group[data["reference"]]["failures"])
                for record in group.values():
                    self.check_record(record, base)
        v = json.loads((ROOT / "runs/visibility/feedback.json").read_text())
        for condition in v["cases"].values():
            for case in condition.values():
                for result in case.values():
                    self.check_record(result, set(case[v["reference"]]["failures"]))

    def check_record(self, record, base):
        total = record["episodes"]
        pairs = total // 2
        failed = set(record["failures"])
        self.assertTrue(failed.issubset(range(total)))
        self.assertEqual(len(failed), total - record["success"])
        self.assertEqual(record["wrong_stop"] + record["not_stopped"], len(failed))
        self.assertEqual(record["pairs_both"], pairs - len({i % pairs for i in failed}))
        self.assertEqual(len(base - failed), record["fixed"])
        self.assertEqual(len(failed - base), record["lost"])
        self.assertEqual(sum(a["failed"] + a["slipped"] for a in record["attempts"]), record["triggered"])
        self.assertLessEqual(record["recovered"], min(record["triggered"], record["success"]))
        self.assertLessEqual(len(record["attempts"]), 3)
        for step in record["attempts"]:
            self.assertLessEqual(step["ticks"], step["active"] * 24)

    def test_displayed_holdout_counts_match_independent_runs(self):
        report = json.loads((ROOT / "runs/quantity/holdout.json").read_text())
        table = (ROOT / "QUANTITY.md").read_text().split("| 场景 | 有无记录", 1)[1].split("\n\n", 1)[0]
        rows = table.splitlines()[2:]
        for row, case in zip(rows, report["cases"].values(), strict=True):
            actual = [int(x) for x in row.split("|")[2:-1]]
            self.assertEqual(actual, [case[k]["success"] for k in report["methods"]], row)

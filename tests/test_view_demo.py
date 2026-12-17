from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class DemoTests(unittest.TestCase):
    def setUp(self):
        from pi1.view_demo import build_data

        if not hasattr(type(self), "data"):
            type(self).data = build_data(ROOT)

    def test_same_rgb_has_opposite_truth_in_two_branches(self):
        rows = self.data["cases"]
        a, b = rows["front_hidden"], rows["false_side"]
        self.assertEqual(a["rgb"], b["rgb"])
        self.assertEqual(a["arrival"], b["arrival"])
        self.assertEqual(a["rules"], b["rules"])
        self.assertNotEqual(a["fall"], b["fall"])

    def test_quantities_come_from_vote_trace_for_two_same_colour_objects(self):
        clear = self.data["cases"]["clear"]
        self.assertEqual(clear["rules"]["fuse"]["count"], [2, 2, 2, 1, 1, 1])
        self.assertEqual(clear["rules"]["add"]["count"], [2, 2, 2, 0, 0, 0])
        self.assertEqual(clear["rules"]["fuse"]["votes"][3], [-1, -1])
        self.assertNotEqual(*clear["rgb"])
        self.assertEqual(len(clear["arrival"]), 6)

    def test_recorded_delay_is_not_visible_to_a_rule_that_timed_out(self):
        case = self.data["cases"]["delay8"]
        self.assertEqual(case["arrival"][3], [3, 11])
        self.assertEqual(case["rules"]["fuse"]["on_time"][3], [True, False])
        self.assertEqual(case["rules"]["decision"]["on_time"][3], [True, True])
        self.assertEqual(case["rules"]["decision"]["count"][-1], 1)
        self.assertTrue(self.data["cases"]["delay9"]["rules"]["guard"]["pause"][-1])

    def test_closed_loop_scores_and_retrieval_denominators_are_independent(self):
        outcome = self.data["loops"]["front_hidden"]
        self.assertEqual(outcome["departures"], 1024)
        self.assertEqual(outcome["fuse"], 1024)
        self.assertEqual(outcome["front"], 0)
        self.assertEqual(self.data["datasets"]["block"]["full"]["queries"], 1978)
        self.assertEqual(self.data["datasets"]["handover"]["late"]["queries"], 25)

    def test_wrong_colour_cannot_hide_an_impossible_red_debit(self):
        entries = self.data["cases"]["wrong_colour"]["rules"]
        self.assertEqual(entries["side"]["pause"], [False, False, False, True, True, True])
        self.assertEqual(entries["fuse"]["colours"][3], ["blue", "red"])
        self.assertEqual(entries["side"]["count"][-1], 2)
        self.assertEqual(entries["front"]["count"][-1], 1)
        self.assertFalse(any(entries["front"]["pause"]))
        self.assertTrue(entries["fuse"]["pause"][-1])
        self.assertTrue(entries["add"]["pause"][-1])

    def test_model_panel_uses_the_verified_full_reports_only(self):
        import json

        folder = ROOT / "runs/multiview"
        panel = self.data["diagnostics"]
        self.assertEqual((panel["queries"], len(panel["counts"])), (315, 40))
        self.assertEqual(sum(panel["counts"]), 315)
        self.assertEqual(panel["cache_rows"], 80)
        self.assertAlmostEqual(
            panel["views"]["mean"]["normal"], json.loads((folder / "smol.json").read_text())["mean"]["normal"]
        )
        self.assertEqual(panel["views"]["switch"]["queries"], 40)
        self.assertEqual(panel["views"]["switch"]["episodes"], 33)
        self.assertEqual(panel["views"]["steady"]["queries"], 275)
        self.assertEqual(
            panel["views"]["by_episode"]["normal"][0],
            json.loads((folder / "smol.json").read_text())["episodes"][0]["errors"]["normal"]["mean"],
        )
        self.assertNotIn("native_mae", json.dumps(panel))
        self.assertNotIn("action_span", json.dumps(panel))

    def test_vote_comparison_uses_only_four_new_batches_and_retains_false_alarms(self):
        from evidence.gate_eval import CASES

        rows = self.data["voting"]
        self.assertEqual(set(rows), {"/".join(x) for x in CASES})
        for case in rows.values():
            for group in ("single", "vote"):
                self.assertEqual(case[group]["episodes"], 2048)
        for method, events in (("single", 2047), ("vote", 2048)):
            self.assertEqual(rows["slip/front_hidden"][method]["success"], events)
            self.assertEqual(rows["ordinary/false_side"][method]["phantom"], events)
            self.assertEqual(rows["slip/hidden"][method]["missed"], 2048)

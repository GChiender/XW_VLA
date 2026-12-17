from pathlib import Path
import unittest

import torch
from torch.nn.functional import one_hot

from pi1.inventory import crossing
from pi1.recall_eval import read_model
from pi1.gate_vote import MajorityGate, vote_counts
from evidence.gate_eval import diagnose, measure, load_members


ROOT = Path(__file__).resolve().parents[1]


class Predicted(torch.nn.Module):
    def __init__(self, labels, scale):
        super().__init__()
        self.scores = one_hot(torch.tensor(labels), 3).float() * scale

    def forward(self, pairs):
        return self.scores.expand(len(pairs), -1, -1), None


class GateVoteTests(unittest.TestCase):
    def test_majority_by_colour_does_not_follow_logit_magnitude(self):
        models = [Predicted([1, 1], 100), Predicted([2, 0], 1), Predicted([2, 2], 2)]
        gate = MajorityGate(models)
        x = torch.zeros(2, 2, 3, 16, 16)
        scores, _ = gate(x)
        self.assertEqual(scores.argmax(-1).tolist(), [[2, 0], [2, 0]])
        self.assertTrue(torch.equal(scores, gate(x)[0]))
        with self.assertRaises(ValueError):
            MajorityGate(models[:2])
        with self.assertRaises(ValueError):
            vote_counts(torch.zeros(3, 1, 2))
        with self.assertRaises(ValueError):
            vote_counts(torch.full((3, 1, 2, 3), float("nan")))

    def test_geometric_rejection_survives_unanimous_vote(self):
        gate = MajorityGate([Predicted([2, 1], 1) for _ in range(3)])
        x = torch.zeros(1, 3, 16, 16)
        before = torch.tensor([[1, -1]])
        delta, rejected = crossing(gate, x, x, before, torch.tensor([[1, 1]]))
        self.assertEqual(delta.tolist(), [[0, 1]])
        self.assertEqual(rejected.tolist(), [1])

    def test_original_misses_recreated_from_frozen_inputs(self):
        models = load_members()
        rows = diagnose(models)
        self.assertEqual([v["row"] for v in rows], [211, 60, 423])
        for row in rows:
            self.assertEqual(row["geometry"], [1, -1])
            self.assertEqual(row["labels"][0], 0)
            self.assertEqual(row["labels"][1:], [2, 2])
            self.assertEqual(row["vote"], 2)

    def test_identical_inputs_have_paired_denominators(self):
        models = [read_model(ROOT / "runs/recall_wide/31_motion.pt")[0] for _ in range(3)]
        report = measure(models, 123456789, pairs=17, batch=11)
        self.assertEqual(len(report), 7)
        for r in report.values():
            self.assertEqual(r["n"], 34)
            self.assertEqual((r["split"], r["fixed"], r["lost"]), (0, 0, 0))
            self.assertEqual(len(set(r["errors"])), 1)
            self.assertEqual(r["both_failed"], r["errors"][0])
        for name in ("outside", "stationary", "blank"):
            self.assertEqual(report[name]["errors"], [0] * 4)


class GateRecordTests(unittest.TestCase):
    def test_independent_runs_keep_all_members_scenarios_and_counterfactuals(self):
        import json
        from hashlib import sha256
        from evidence.gate_eval import WEIGHTS, POLICY, PAIRS, DEVELOPMENT, HOLDOUT, CASES
        from evidence.step_budget import compare
        from evidence.replay_multiview import CASES as REPLAY

        folder = ROOT / "runs/multiview"
        record = json.loads((folder / "gates.json").read_text())
        budget = json.loads((folder / "step_budget.json").read_text())
        self.assertEqual(REPLAY["gates.json"], "evidence.gate_eval")
        self.assertEqual(
            (REPLAY["cache_loop.json"], REPLAY["step_budget.json"]),
            ("pi1.cache_loop", "evidence.step_budget"),
        )
        self.assertEqual(record["order"], ["31", "47", "79", "vote"])
        for path in (*WEIGHTS, POLICY):
            self.assertEqual(record["sha256"][path.name], sha256(path.read_bytes()).hexdigest())
        self.assertEqual(record["rows"], diagnose(load_members()))
        self.assertEqual(list(map(int, record["pairs"])), list(PAIRS))
        for case in record["pairs"].values():
            self.assertEqual(
                set(case), {"entry", "return", "front", "side", "outside", "stationary", "blank"}
            )
            for row in case.values():
                self.assertEqual(row["n"], 8192)
                self.assertEqual(row["errors"][0], row["both_failed"] + row["fixed"])
                self.assertEqual(row["errors"][3], row["both_failed"] + row["lost"])
                self.assertEqual(row["lost"], len(set(row["losses"])))
                self.assertLessEqual(row["fixed"] + row["lost"], row["split"])
        for group, seeds in [("development", DEVELOPMENT), ("holdout", HOLDOUT)]:
            self.assertEqual(list(map(int, record[group])), list(seeds))
            for seed, runs in record[group].items():
                active = CASES[:2] if group == "development" else CASES
                self.assertEqual(list(runs), ["/".join(x) for x in active])
                for case, data in runs.items():
                    self.assertEqual(data["paired"], compare(data["single"], data["vote"]))
                    self.assertEqual(data["single"]["episodes"], 512)
                    self.assertEqual(data["vote"]["episodes"], 512)
                    if group == "development":
                        scenario = case.split("/")[0]
                        self.assertEqual(data["single"], budget["packing"][seed][scenario]["8"])
                if group == "holdout":
                    for gate in ("single", "vote"):
                        slip = runs["slip/front_hidden"][gate]
                        phantom = runs["ordinary/false_side"][gate]
                        self.assertEqual(
                            (slip["once"], slip["unresolved"]), (phantom["phantom"], phantom["unresolved"])
                        )
                        self.assertEqual(runs["slip/hidden"][gate]["missed"], 512)
                        self.assertEqual(phantom["success"], 0)

import unittest
import torch
from pi1.packing import transfer


class PackingTests(unittest.TestCase):
    def test_transfer_depends_on_contact_not_request(self):
        actual = torch.tensor([[1, 2], [1, 2], [0, 2], [1, 2], [1, 2], [1, 2], [1, 2]])
        op = torch.tensor([-1, -1, -1, -1, -1, 0, 1])
        touch = torch.tensor([1, 1, 0, 0, -1, 0, 1])
        failed = torch.tensor([False, True, False, False, False, False, False])
        new, drawn = transfer(actual, op, touch, failed)
        self.assertEqual(new.tolist(), [[1, 1], [1, 2], [0, 2], [0, 2], [1, 2], [1, 2], [1, 3]])
        self.assertEqual(drawn.tolist(), [1, -1, -1, 0, -1, -1, 1])
        self.assertEqual(actual[0].tolist(), [1, 2])

    def test_geometric_precheck_uses_current_observation(self):
        from pi1 import data
        from pi1.action_check import check_path

        # At x=-0.5 move towards blue at +0.8. Row 0 would cross red, row 1 is clear.
        state = torch.tensor([[-0.5, 0.0]] * 4)
        objects = torch.tensor([[[-0.25, 0.0], [0.8, 0.0]], [[0.0, -0.7], [0.8, 0.0]]] * 2)
        rgb = data.render(objects, state[:, None])[:, 0]
        rgb[2] = 0
        rgb[3, 2, 0, 0] = torch.nan
        command = torch.tensor([[1.0, 0.0]] * 4)
        target = torch.ones(4, dtype=torch.long)
        self.assertEqual(
            check_path(rgb, state, command, target).tolist(), [[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
        )

    def test_held_item_check_refuses_missing_ambiguous_and_wrong(self):
        from pi1.action_check import verify_item

        rgb = torch.zeros(6, 3, 16, 16)
        rgb[0, 0, 5, 5] = 1
        rgb[1, 2, 5, 5] = 1
        rgb[2, [0, 2], 5, 5] = 1
        rgb[4, 0, 5, 5] = torch.nan
        rgb[5, 2, 5, 5] = 1
        target = torch.tensor([0, 0, 1, 0, 0, 1])
        self.assertEqual(verify_item(rgb, target).tolist(), [True, False, False, False, False, True])

    def test_blocked_move_has_a_checked_alternative_without_privileged_coordinates(self):
        from pi1 import data
        from pi1.action_check import detour, check_path

        state = torch.tensor([[-0.5, 0.0]] * 3)
        objects = torch.tensor(
            [[[-0.25, 0.0], [0.8, 0.0]], [[0.0, -0.7], [0.8, 0.0]], [[0.0, -0.7], [0.8, 0.0]]]
        )
        rgb = data.render(objects, state[:, None])[:, 0]
        rgb[2] = 0
        target = torch.ones(3, dtype=torch.long)
        proposal = torch.tensor([[1.0, 0.0]] * 3)
        choice = detour(rgb, state, proposal, target)
        self.assertGreater(abs(choice[0, 1].item()), 0.1)
        self.assertTrue(torch.equal(choice[1], proposal[1]))
        self.assertFalse(choice[2].any())
        self.assertTrue(torch.equal(choice, check_path(rgb, state, choice, target)))


class FeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pathlib import Path
        from pi1.recall_eval import read_model
        from pi1.train import load

        root = Path(__file__).resolve().parents[1]
        cls.memory, _ = read_model(root / "runs/recall_wide/31_motion.pt")
        cls.policy, _ = load(root / "runs/gqa/model.pt")

    def test_no_observation_no_credit_for_recovery(self):
        from pi1.packing import Method, simulate

        kw = dict(pairs=16, seed=26121973, ideal=True)
        normal = simulate(self.memory, None, Method(), **kw)
        hidden = simulate(self.memory, None, Method(), scenario="hidden_slip", **kw)
        self.assertEqual(normal[2]["success"].sum().item(), 32)
        self.assertEqual(hidden[2]["success"].sum().item(), 0)
        self.assertEqual(hidden[2]["wrong_stop"].sum().item(), 32)
        self.assertTrue(torch.equal(normal[1][0]["estimated"], hidden[1][0]["estimated"]))
        self.assertFalse(torch.equal(normal[1][0]["actual"], hidden[1][0]["actual"]))

    def test_take_must_wait_for_an_observed_exit(self):
        from pi1.packing import Method, simulate

        start, trace, score = simulate(
            self.memory, None, Method(), pairs=16, seed=26121973, scenario="miss_return", ideal=True
        )
        self.assertTrue((trace[0]["operation"] == -1).all())
        self.assertTrue((trace[0]["drawn"] == -1).all())
        self.assertTrue(torch.equal(trace[0]["estimated"], start["estimated"]))
        self.assertTrue((trace[1]["operation"] == -1).all())
        self.assertTrue((trace[1]["estimated"].sum(1) == 1).all())
        self.assertTrue((trace[2]["operation"] == 1).all())
        self.assertTrue(score["success"].all())

    def test_hand_check_uses_rgb_without_contact_labels(self):
        from pi1.packing import Method, simulate

        for view in ("hidden", "swapped"):
            start, trace, score = simulate(
                self.memory, None, Method(verify=True), pairs=16, seed=26121973, ideal=True, hand_view=view
            )
            self.assertTrue((trace[0]["touched"] >= 0).all())
            self.assertFalse(trace[0]["approved"].any())
            self.assertTrue(torch.equal(start["actual"], trace[-1]["actual"]))
            self.assertFalse(score["success"].any())

    def test_repeated_quota_cannot_be_solved_by_presence_alone(self):
        from pi1.packing import Method, simulate

        for method, expected in ((Method("binary", False), 0), (Method(), 32)):
            _, trace, score = simulate(
                self.memory, None, method, pairs=16, seed=26121973, scenario="quota", ideal=True
            )
            self.assertEqual(int(score["success"].sum()), expected)

    def test_legacy_adapter_matches_existing_seed(self):
        from pi1.packing import Method, simulate
        from pi1.recall_loop import simulate as legacy

        for case in ("ordinary", "slip", "miss_grasp"):
            kw = dict(scenario=case, pairs=8, seed=26121973)
            _, _, score = simulate(self.memory, self.policy, Method("binary", False), **kw)
            old = legacy(self.memory, self.policy, **kw)
            for field in ("success", "duplicate", "triggered", "recovered", "not_stopped"):
                self.assertEqual(int(score[field].sum()), old[field])

    def test_naturally_empty_return_is_not_a_fault_injection(self):
        from pi1.packing import Method, simulate

        start, rows, score = simulate(
            self.memory, self.policy, Method(), pairs=8, seed=26121973, scenario="miss_return"
        )
        self.assertEqual(start["actual"][6].tolist(), [0, 2])
        self.assertEqual(int(rows[0]["touched"][6]), 0)
        self.assertFalse(rows[0]["failed"][6])
        self.assertFalse(score["triggered"][6])
        self.assertEqual(int(score["triggered"].sum()), 15)
        self.assertEqual(int(rows[0]["drawn"][6]), -1)

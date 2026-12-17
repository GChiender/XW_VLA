from pathlib import Path
import unittest

import torch
from torch.nn.functional import one_hot

from pi1.recall_eval import paired_cases, read_model


class ViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.memory, _ = read_model(Path(__file__).resolve().parents[1] / "runs/recall_wide/31_motion.pt")
        cls.scene, cls.colour, _, cls.opening, _ = paired_cases(8, 26121973, 0)
        cls.unit = one_hot(cls.colour, 2)
        cls.fall = cls.scene.clip(cls.colour, reverse=True)
        cls.visible = torch.ones(16, dtype=torch.bool)

    def reader(self, fusion="fuse", copies=2):
        from pi1.multiview import StereoInventory

        inst = StereoInventory(self.memory, 16, fusion=fusion)
        for _ in range(copies):
            inst.read(self.opening)
        self.assertTrue(torch.equal(inst.counts, self.unit * copies))
        return inst

    def rig(self, condition, *, visible=True):
        from pi1.view_rig import render_exit

        return render_exit(
            self.scene, self.colour, self.visible & visible, self.visible, 0, condition=condition
        )

    def test_both_eyes_vote_once_and_a_second_exit_is_real(self):
        view = self.rig("clear")
        self.assertFalse(torch.equal(view.rgb[:, :, 0], view.rgb[:, :, 1]))
        reader = self.reader()
        trace = reader.read_views(view)
        self.assertTrue(torch.equal(trace["votes"][:, 2], -self.unit[:, None].expand(-1, 2, -1)))
        self.assertTrue(torch.equal(reader.counts, self.unit))
        self.assertFalse(reader.blocked.any())
        reader.read_views(view)
        self.assertFalse(reader.counts.any())
        self.assertFalse(reader.blocked.any())
        naive = self.reader("add")
        naive.read_views(view)
        self.assertFalse(naive.counts.any())
        self.assertFalse(naive.conflict.any())

    def test_same_duration_both_hidden_camera_and_copied_view_are_uninformative(self):
        for condition in ("hidden", "copy_hidden"):
            fall, ordinary = self.rig(condition), self.rig(condition, visible=False)
            self.assertTrue(torch.equal(fall.rgb, ordinary.rgb))
            self.assertTrue(torch.equal(fall.arrival, ordinary.arrival))
            reader = self.reader()
            reader.read_views(fall)
            self.assertTrue(torch.equal(reader.counts, self.unit * 2))
            self.assertFalse(reader.blocked.any())

    def test_view_exchange_black_dropout_and_mixed_visibility(self):
        for condition in ("front_hidden", "side_hidden", "mixed", "front_black", "front_offline"):
            with self.subTest(condition=condition):
                view = self.rig(condition)
                reader = self.reader()
                reader.read_views(view)
                self.assertTrue(torch.equal(reader.counts, self.unit))
                self.assertFalse(reader.blocked.any())

    def test_capture_time_not_arrival_and_deadline_is_inclusive(self):
        for delay in [0, 1, 2, 3]:
            view = self.rig("front_hidden")
            view.arrival[:, :, 1] += delay
            reader = self.reader()
            trace = reader.read_views(view)
            self.assertEqual(int(trace["on_time"][:, :, 1].sum()), 96 if delay <= 2 else 0)
            self.assertTrue(torch.equal(reader.counts, self.unit * (1 if delay <= 2 else 2)))
        late = self.rig("clear")
        late.arrival[:, 3, 1] += 1
        reader = self.reader()
        reader.read_views(late)
        self.assertTrue(torch.equal(reader.counts, self.unit))

    def test_late_frame_content_cannot_change_a_vote_or_a_conflict(self):
        a = self.rig("clear")
        b = self.rig("clear")
        for v in (a, b):
            v.arrival[:, 3, 0] += 3
        b.rgb[:, 3, 0] = b.rgb[:, 3, 0].flip(1)
        left = self.reader().read_views(a)
        right = self.reader().read_views(b)
        for key in left:
            self.assertTrue(torch.equal(left[key], right[key]))

    def test_conflicting_images_are_identical_in_worlds_with_opposite_truth(self):
        for c in ("front_turn", "side_turn"):
            a, b = self.rig(c), self.rig(c, visible=False)
            self.assertTrue(torch.equal(a.rgb, b.rgb))
            self.assertTrue(torch.equal(a.arrival, b.arrival))
            reader = self.reader()
            reader.read_views(a)
            self.assertTrue(reader.blocked.all())
            self.assertFalse(reader.conflict.any())
            self.assertTrue(torch.equal(reader.counts, self.unit * 2))

    def test_different_colours_split_evidence_and_blackout_do_not_authorize_repair(self):
        for condition in ("wrong_colour", "split", "blackout"):
            with self.subTest(condition=condition):
                reader = self.reader()
                reader.read_views(self.rig(condition))
                self.assertTrue(reader.blocked.all())
                self.assertTrue(torch.equal(reader.counts, self.unit * 2))

    def test_off_aperture_motion_and_retreat_are_not_exits(self):
        for condition in ("outside", "retreat"):
            reader = self.reader()
            reader.read_views(self.rig(condition, visible=False))
            self.assertTrue(torch.equal(reader.counts, self.unit * 2))
            self.assertFalse(reader.blocked.any())

    def test_suffix_cannot_change_prefix_and_bad_clock_is_rejected(self):
        a, b = self.rig("clear"), self.rig("clear")
        b.rgb[:, 4:] = 0
        u, v = self.reader().read_views(a), self.reader().read_views(b)
        for key in ("votes", "delta", "unresolved"):
            self.assertTrue(torch.equal(u[key][:, :3], v[key][:, :3]))
        a.arrival[:, 3, 0] = 2
        with self.assertRaises(ValueError):
            self.reader().read_views(a)


class ViewLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.memory, _ = read_model(Path(__file__).resolve().parents[1] / "runs/recall_wide/31_motion.pt")

    def run_case(self, scenario, condition, fusion="fuse"):
        from pi1.view_eval import trial

        return trial(
            self.memory,
            None,
            pairs=8,
            seed=26121973,
            ideal=True,
            scenario=scenario,
            condition=condition,
            fusion=fusion,
        )

    def test_slip_recovery_needs_an_independent_visible_view(self):
        for condition, expected in (("front_hidden", True), ("hidden", False), ("copy_hidden", False)):
            _, rows, score = self.run_case("slip", condition)
            self.assertTrue(score["triggered"].all())
            self.assertEqual(score["recovered"].sum().item(), 16 if expected else 0)
            self.assertEqual(score["wrong_stop"].sum().item(), 0 if expected else 16)
            self.assertEqual(len(rows), 2 if expected else 1)
            self.assertEqual(int(rows[0]["exit_delta"].sum()), -16 if expected else 0)
            if expected:
                self.assertEqual(int(rows[1]["exit_delta"].sum()), 0)
        _, _, score = self.run_case("slip", "front_hidden", "front")
        self.assertFalse(score["success"].any())

    def test_unresolved_conflict_stops_further_actions_and_cannot_be_success(self):
        for case in ("ordinary", "slip"):
            _, rows, score = self.run_case(case, "side_turn")
            self.assertEqual(len(rows), 1)
            self.assertTrue(score["unresolved"].all())
            self.assertFalse(score["success"].any())
            self.assertFalse(score["wrong_stop"].any())

    def test_image_substitution_can_still_trick_a_single_available_view(self):
        _, rows, score = self.run_case("ordinary", "false_side")
        self.assertFalse(score["triggered"].any())
        self.assertTrue((rows[1]["operation"] == 1).all())
        self.assertTrue(score["duplicate"].all())
        self.assertFalse(score["success"].any())

    def test_load_return_and_quota_never_count_as_secondary_exit(self):
        for case in ("ordinary", "duplicate", "miss_grasp", "miss_return", "quota"):
            _, rows, score = self.run_case(case, "clear")
            self.assertTrue(score["success"].all())
            for row in rows:
                self.assertFalse(row["exit_delta"].any())


class ViewScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.memory, _ = read_model(Path(__file__).resolve().parents[1] / "runs/recall_wide/31_motion.pt")

    def get_trial(self, scenario, condition, fusion):
        from pi1.view_eval import trial

        return trial(
            self.memory,
            None,
            scenario=scenario,
            condition=condition,
            fusion=fusion,
            pairs=8,
            seed=26121973,
            ideal=True,
        )

    def test_one_witness_rule_and_two_witness_rule_face_identical_inputs(self):
        from pi1.view_rig import render_exit

        scene, colour, *_ = paired_cases(8, 26121973, 0)
        active = torch.ones_like(colour, dtype=torch.bool)
        true = render_exit(scene, colour, active, active, 0, condition="front_hidden")
        false = render_exit(scene, colour, ~active, active, 0, condition="false_side")
        self.assertTrue(torch.equal(true.rgb, false.rgb))
        self.assertTrue(torch.equal(true.arrival, false.arrival))
        for scenario, condition in (("slip", "front_hidden"), ("ordinary", "false_side")):
            _, _, result = self.get_trial(scenario, condition, "agree")
            self.assertTrue(result["unresolved"].all())
            self.assertFalse(result["duplicate"].any())
        self.assertTrue(self.get_trial("slip", "clear", "agree")[-1]["success"].all())

    def test_distinguish_unmarked_clock_skew_from_known_late_delivery(self):
        _, _, skewed = self.get_trial("slip", "skew", "fuse")
        self.assertTrue(skewed["unresolved"].all())
        _, _, delivered = self.get_trial("slip", "late_clear", "fuse")
        self.assertTrue(delivered["recovered"].all())

    def test_auditing_uses_physical_events_before_clipping_at_zero(self):
        from pi1.view_eval import score

        for condition, fusion, field in [
            ("front_hidden", "front", "missed"),
            ("clear", "add", "twice"),
            ("mixed", "fuse", "once"),
        ]:
            outcome = score(self.get_trial("slip", condition, fusion))
            self.assertEqual(outcome["departures"], 16)
            self.assertEqual(outcome[field], 16)
        false = score(self.get_trial("ordinary", "false_front", "fuse"))
        self.assertEqual(false["phantom"], 16)
        self.assertEqual(false["departures"], 0)

    def test_oscillation_cannot_pass_as_one_debit(self):
        from pi1.view_eval import score

        trial = self.get_trial("slip", "clear", "fuse")
        row = trial[1][0]
        row["exit_delta"][:, 1] = -trial[0]["actual"]
        row["exit_delta"][:, 3] = trial[0]["actual"]
        self.assertEqual(score(trial)["once"], 0)
        self.assertEqual(score(trial)["other"], 16)

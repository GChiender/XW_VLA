from pathlib import Path
import unittest

import torch
from torch.nn import functional as F

from pi1.recall_eval import paired_cases, read_model
from pi1.train import load

ROOT = Path(__file__).resolve().parents[1]


class VisibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.memory, _ = read_model(ROOT / "runs/recall_wide/31_motion.pt")
        cls.policy, _ = load(ROOT / "runs/gqa/model.pt")
        cls.scene, cls.colour, _, cls.entry, _ = paired_cases(8, 26121973, 0)
        cls.unit = F.one_hot(cls.colour, 2)

    def test_no_interpolation_before_same_colour_reappears(self):
        from pi1.visibility import GapInventory, obscure

        cam = GapInventory(self.memory, 16)
        altered = obscure(self.entry, "black", (2, 3))[:, 1:]
        before = cam.read(torch.cat((self.entry[:, :1], altered[:, :3]), 1))
        self.assertFalse(before.any())
        self.assertTrue(cam.blocked.all())
        after = cam.read(altered[:, 3:])
        self.assertTrue(torch.equal(after[:, 0], self.unit))
        self.assertFalse(cam.blocked.any())
        self.assertTrue((cam.bridges == 1).all())
        whole = GapInventory(self.memory, 16)
        stream = whole.read(torch.cat((self.entry[:, :1], altered), 1))
        self.assertTrue(torch.equal(stream, torch.cat((before, after), 1)))

    def test_consecutive_entries_must_not_generate_a_return(self):
        from pi1.visibility import GapInventory

        double = torch.cat([self.entry, self.entry[:, 1:]], 1)
        for kind, expected in (("carry", 1), ("black", 2)):
            cam = GapInventory(self.memory, 16, strategy=kind)
            self.assertTrue(torch.equal(cam.read(double)[:, -1], self.unit * expected))
            self.assertTrue((cam.bridges == (kind == "carry")).all())

    def test_lost_track_is_not_completion_or_automatic_subtraction(self):
        from pi1.visibility import GapInventory, obscure

        wrong = self.scene.clip(1 - self.colour, reverse=True)
        for frames, mask in ((wrong, (2, 3)), (self.entry.flip(1), (1, 2, 3, 4))):
            cam = GapInventory(self.memory, 16)
            cam.read(self.entry)
            gap = obscure(frames, "black", mask)[:, 1:]
            if len(mask) == 2:
                gap[:, 0] = self.entry[:, -2]
            cam.read(gap)
            self.assertTrue(cam.blocked.all())
            self.assertTrue(torch.equal(cam.counts, self.unit))
            self.assertFalse(cam.bridges.any())

    def test_hidden_object_and_empty_footage_share_the_same_rgb(self):
        from pi1.visibility import obscure

        fall = self.entry.flip(1)
        empty = self.entry[:, :1].expand_as(fall)
        for mode in ("black", "object", "hold"):
            a = obscure(fall, mode, (1, 2, 3, 4))
            b = obscure(empty, mode, (1, 2, 3, 4))
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(obscure(fall, "hold", (2, 3))[:, 3], fall[:, 1]))
        with self.assertRaises(ValueError):
            obscure(fall, "black", (0,))

    def test_equal_duration_control_and_physical_outcome(self):
        from pi1.packing import Method, simulate
        from pi1.visibility import GapInventory, obscure

        def paired(case, mask, mode, repeat=False):
            observed = []

            def camera(clip, step):
                pixels = obscure(clip, mode, mask) if step == 0 or repeat else clip
                observed.append(pixels)
                return pixels

            trial = simulate(
                self.memory,
                None,
                Method(),
                pairs=8,
                seed=26121973,
                ideal=True,
                scenario=case,
                inventory=GapInventory,
                post_camera=camera,
            )
            return torch.cat(observed, 1), trial

        for mode in ("black", "object", "hold"):
            a, x = paired("ordinary", (1, 2, 3, 4), mode)
            b, y = paired("slip", (1, 2, 3, 4), mode)
            self.assertTrue(torch.equal(a, b))
            self.assertTrue(torch.equal(x[1][0]["estimated"], y[1][0]["estimated"]))
            self.assertFalse(torch.equal(x[1][0]["actual"], y[1][0]["actual"]))
            self.assertFalse(y[2]["success"].any())
            if mode == "black":
                self.assertTrue(y[2]["not_stopped"].all())
                self.assertTrue(x[2]["not_stopped"].all())
            else:
                self.assertTrue(x[2]["success"].all())
                self.assertTrue(y[2]["wrong_stop"].all())
        _, partial = paired("slip", (2, 3), "black")
        self.assertTrue(partial[2]["success"].all())
        _, repeated = paired("slip", (2, 3), "black", repeat=True)
        self.assertTrue(repeated[2]["memory_exact"].all())
        self.assertTrue(repeated[2]["unresolved"].all())
        self.assertFalse(repeated[2]["success"].any())

    def test_mask_matrix_includes_identical_counterfactuals(self):
        from pi1.visibility_eval import probe_matrix

        result = probe_matrix(self.memory, pairs=4, seed=26121973)
        self.assertEqual(len(result["masks"]), 16)
        self.assertEqual(sum(v["support"] == "both" for v in result["masks"].values()), 9)
        for item in result["masks"].values():
            for view in item["camera"].values():
                self.assertEqual(view["matched_rgb"], 0 if item["support"] == "both" else 8)
                for r in view["readers"].values():
                    for outcome in ("slip", "no_slip"):
                        score = r[outcome]
                        self.assertEqual(score["correct"] + score["wrong"] + score["unresolved"], 8)
        mid = result["masks"]["23"]["camera"]["black"]["readers"]
        self.assertEqual(mid["adjacent"]["slip"]["wrong"], 8)
        self.assertEqual(mid["black"]["slip"]["correct"], 8)
        self.assertEqual(mid["black"]["no_slip"]["correct"], 8)
        self.assertEqual(result["switch"]["matched_rgb"], 8)
        self.assertEqual(result["switch"]["readers"]["black"]["wrong"], 8)

    def test_off_aperture_and_static_blackouts_have_no_crossing_anchor(self):
        from pi1.visibility import GapInventory, obscure

        for clip in (self.scene.clip(self.colour, outside=1), self.entry[:, :1].expand_as(self.entry)):
            reader = GapInventory(self.memory, 16)
            reader.read(self.entry)
            reader.read(obscure(clip, "black", (2, 3))[:, 1:])
            self.assertTrue(reader.uncertain.all())
            self.assertFalse(reader.bridges.any())
            self.assertTrue(torch.equal(reader.counts, self.unit))

    def test_complete_reader_streams_agree_when_departure_is_fully_hidden(self):
        from pi1.inventory import Inventory
        from pi1.packing import Method, simulate
        from pi1.visibility import obscure

        for mode in ("hold", "object", "black"):
            streams = []
            targets = []
            for case in ("ordinary", "slip"):
                observations = []

                class RecordingInventory(Inventory):
                    def read(self, frames):
                        observations.append(frames.clone())
                        return super().read(frames)

                _, trace, _ = simulate(
                    self.memory,
                    self.policy,
                    Method(precheck="detour"),
                    pairs=8,
                    seed=26121973,
                    scenario=case,
                    inventory=RecordingInventory,
                    post_camera=lambda clip, step: obscure(clip, mode, (1, 2, 3, 4)),
                )
                streams.append(torch.cat(observations, 1))
                targets.append(torch.stack([r["target"] for r in trace]))
            self.assertTrue(torch.equal(*streams))
            self.assertTrue(torch.equal(*targets))

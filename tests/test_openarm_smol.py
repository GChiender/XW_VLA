import unittest

import torch

from pi1.openarm import Recording, STATE


class SmolReplayTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(31)
        rows = {k: torch.rand(50 * 76, 16, generator=rng) for k in (STATE, "action")}
        episodes = [
            dict(dataset_from_index=i * 76, dataset_to_index=(i + 1) * 76, episode_index=i) for i in range(50)
        ]
        self.all = Recording(episodes, rows, None, dict(fps=30, task="handover"))
        self.small = Recording(
            [dict(e) for e in episodes[:10]],
            {k: v[:760].clone() for k, v in rows.items()},
            None,
            dict(fps=30, task="handover"),
        )

    def test_first_ten_episodes_are_verified_then_excluded(self):
        from evidence.openarm_smol import overlap, windows

        self.assertEqual(overlap(self.small, self.all)["common_states"], 0)
        slots = windows(self.all, 10, 50)
        self.assertEqual(slots[:3], [(10, 760, 0), (10, 790, 30), (10, 820, 60)])
        self.assertEqual(len(slots), 120)
        self.assertTrue(all(t + 15 < self.all.episodes[e]["dataset_to_index"] for e, t, _ in slots))
        self.small.rows["action"][20, 0] += 1
        with self.assertRaises(ValueError):
            overlap(self.small, self.all)
        with self.assertRaises(ValueError):
            windows(self.all, 9, 50)

    def test_training_overlap_and_changed_boundaries_are_detected(self):
        from evidence.openarm_smol import overlap

        self.all.rows[STATE][760] = self.small.rows[STATE][0]
        with self.assertRaises(ValueError):
            overlap(self.small, self.all)
        self.all.rows[STATE][760] += 0.5
        self.all.episodes[0]["dataset_to_index"] -= 1
        with self.assertRaises(ValueError):
            overlap(self.small, self.all)

    def test_view_masks_keep_camera_identity_and_state_has_sixteen_axes(self):
        from evidence.openarm_smol import variants, MODES

        prepared = {
            STATE: torch.arange(16)[None].float(),
            "observation.language.tokens": torch.tensor([[9, 8]]),
            "observation.language.attention_mask": torch.ones(1, 2, dtype=torch.bool),
        }
        for slot in (1, 2, 3):
            prepared[f"observation.images.camera{slot}"] = torch.full((1, 3, 4, 4), float(slot))
        empty = {**prepared, "observation.language.tokens": torch.tensor([[2, 0]])}
        prepared["action"] = None
        prepared["next.reward"] = 99.0
        batch = variants(prepared, empty)
        self.assertNotIn("action", batch)
        self.assertNotIn("next.reward", batch)
        for slot, role in enumerate(("right", "left", "body"), 1):
            name = f"observation.images.camera{slot}"
            self.assertEqual(
                batch[name + "_padding_mask"].tolist(), [m not in ("no_" + role, "no_images") for m in MODES]
            )
            self.assertTrue((batch[name] == slot).all())
        self.assertTrue(torch.equal(batch[STATE][0], torch.arange(16)))
        self.assertFalse(batch[STATE][MODES.index("mean_state")].any())
        self.assertEqual(batch["observation.language.tokens"][MODES.index("empty_prompt")].tolist(), [2, 0])
        for bad in ({**prepared, "action": torch.zeros(1, 16)}, {**prepared, STATE: torch.zeros(1, 6)}):
            with self.assertRaises(ValueError):
                variants(bad, empty)

    def test_each_episode_has_equal_weight_and_units_are_scaled_by_axis(self):
        from evidence.openarm_smol import summarize

        scale = torch.tensor([10.0, 2.0])
        truth = torch.zeros(3, 2)
        predictions = {"normal": torch.tensor([[10.0, 0.0], [10.0, 0.0], [0.0, 0.0]])}
        summary = summarize([10, 10, 11], predictions, truth, scale)
        self.assertEqual(summary["normal"]["mean"], 0.25)
        self.assertEqual(summary["normal"]["native_mae"], [5.0, 0.0])
        with self.assertRaises(ValueError):
            summarize([10, 10, 11], predictions, truth, torch.tensor([1.0, 0.0]))

    def test_test_actions_cannot_change_neighbor_ids_and_no_forecast_crosses_episodes(self):
        from evidence.openarm_smol import references, windows

        selected = windows(self.all, 10, 50)
        baseline = references(self.small, self.all.rows[STATE], selected)
        self.all.rows["action"][760:] = 200
        changed = references(self.small, self.all.rows[STATE], selected)
        for k, v in baseline.items():
            self.assertTrue(torch.equal(v, changed[k]))
        self.assertEqual(baseline["hold_state"].shape, (120, 16))

    def test_merge_requires_complete_disjoint_episodes_and_matching_model(self):
        from evidence.openarm_smol import merge, MODES, SOURCES
        from copy import deepcopy

        def part(a, b, version):
            records = []
            for i in range(a, b):
                frames = list(range(0, SOURCES["extra"]["episode_lengths"][i] - 15, 30))
                errors = {
                    m: dict(
                        mean=i / 100,
                        native_mae=[i / 100] * 16,
                        per_episode=[i / 100],
                        per_query=[i / 100] * len(frames),
                    )
                    for m in (*MODES, "hold_state", "clock", "state")
                }
                records.append(
                    dict(
                        index=i,
                        frames=frames,
                        mask_error=0 if i == a else None,
                        errors=errors,
                        changes={m: i / 200 for m in MODES},
                    )
                )
            return dict(protocol=dict(version=version, action_span=[1.0] * 16), episodes=records)

        left, right = part(10, 30, 1), part(30, 50, 1)
        for parts in [[left], [left, left, right], [left, part(30, 50, 2)]]:
            with self.assertRaises(ValueError):
                merge(parts)
        for key, wrong in (
            ("frames", []),
            ("frames", [0, 0]),
            ("frames", [1, 5, 16]),
            ("per_query", []),
            ("mean", 0.321),
            ("mean", float("nan")),
            ("native_mae", [0.1] * 15),
        ):
            bad = deepcopy(right)
            e = bad["episodes"][0]
            target = e if key == "frames" else e["errors"]["normal"]
            target[key] = wrong
            with self.subTest(key=key, wrong=wrong), self.assertRaises(ValueError):
                merge([left, bad])
        report = merge([right, left])
        self.assertAlmostEqual(report["mean"]["normal"], 0.295)
        self.assertEqual(report["queries"], 315)
        self.assertEqual(report["episodes"][0]["index"], 10)
        extra_check = deepcopy(left)
        extra_check["episodes"][1]["mask_error"] = 0
        unchecked = deepcopy(right)
        unchecked["episodes"][0]["mask_error"] = None
        for parts in ([], [extra_check, unchecked], [part(10, 10, 1), extra_check, right]):
            with self.subTest(reports=len(parts)), self.assertRaises(ValueError):
                merge(parts)

    def test_interruption_before_replace_keeps_the_last_complete_report(self):
        from evidence.openarm_smol import write_report
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from pathlib import Path

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "part.json"
            write_report(path, {"episodes": [1]})
            with patch("os.replace", side_effect=OSError("interrupted")), self.assertRaises(OSError):
                write_report(path, {"episodes": [1, 2]})
            self.assertEqual(path.read_text(), '{"episodes":[1]}\n')
            self.assertEqual(list(path.parent.iterdir()), [path])

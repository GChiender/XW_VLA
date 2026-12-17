from pathlib import Path
import unittest

import torch

from pi1.openarm import Recording
from pi1.train import load


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        policy, _ = load(Path(__file__).resolve().parents[1] / "runs/gqa/model.pt")
        cls.vision = policy.backbone.vision

    def setUp(self):
        self.n, self.length, self.fps = 5, 14, 2
        n = self.n * self.length
        rng = torch.Generator().manual_seed(395)
        rows = {
            "action": torch.rand(n, 2, generator=rng),
            "observation.state": torch.rand(n, 2, generator=rng),
        }
        rgb = torch.randint(256, (n, 3, 3, 16, 16), dtype=torch.uint8, generator=rng)
        eps = [
            dict(dataset_from_index=i * 14, dataset_to_index=(i + 1) * 14, episode_index=i)
            for i in range(self.n)
        ]
        self.rec = Recording(eps, rows, rgb, dict(fps=self.fps, cameras=["a", "b", "c"]))

    def test_six_positions_match_backbone_and_do_not_depend_on_later_frames(self):
        from pi1.retrieval import encode

        idx = torch.tensor([[42, 44, 46, 48, 50, 52]])
        features = encode(self.vision, self.rec.rgb, idx)
        expected, _ = self.vision(self.rec.rgb[idx].float() / 255)
        self.assertEqual(features.shape, (1, 6, 3, 256))
        torch.testing.assert_close(features, expected.flatten(-2))
        self.assertFalse(features.requires_grad)
        self.rec.rgb[53:] = 0
        torch.testing.assert_close(encode(self.vision, self.rec.rgb, idx), features)

    def test_split_has_disjoint_episodes_and_exact_endpoint(self):
        from pi1.retrieval import split

        bank, query = split(self.rec, history=6)
        self.assertEqual(bank[:, -1].tolist(), [10, 11, 12, 24, 25, 26, 38, 39, 40])
        self.assertEqual(query[:, -1].tolist(), [52, 53, 54, 66, 67, 68])
        self.assertTrue(bank.max() + 1 < query.min())
        with self.assertRaises(ValueError):
            split(self.rec, history=2)

    def test_held_out_actions_are_used_only_by_scorer(self):
        from pi1.retrieval import retrieve

        before = retrieve(self.vision, self.rec, 6)
        self.rec.rows["action"][42:] = -100
        after = retrieve(self.vision, self.rec, 6)
        self.assertEqual(before["matches"], after["matches"])
        self.assertNotEqual(before["errors"], after["errors"])
        for key in ("a", "b", "c", "all", "history", "state", "pixels", "stale"):
            self.assertLess(max(before["matches"][key]), 41)

    def test_reference_action_is_from_half_second_later_not_current(self):
        from pi1.retrieval import retrieve

        self.rec.rgb[42:56] = self.rec.rgb[:14]
        self.rec.rgb[56:] = self.rec.rgb[14:28]
        self.rec.rows["action"][42:] = self.rec.rows["action"][:28]
        for history in (1, 6):
            report = retrieve(self.vision, self.rec, history)
            self.assertEqual(report["errors"]["all"]["mean"], 0)
            self.assertEqual(report["scores_per_episode"]["all"], [0.0, 0.0])

    def test_short_episode_raises_instead_of_crossing_boundary(self):
        from pi1.retrieval import split

        self.rec.episodes[-1]["dataset_to_index"] = 67
        with self.assertRaises(ValueError):
            split(self.rec, history=6)

    def test_subset_lookup_is_exact_and_never_substitutes_next_frame(self):
        from evidence.vision_probe import lookup

        rows = torch.tensor([0, 2, 4, 6, 8, 10, 12])
        features = rows[:, None, None].expand(-1, 3, 4)
        wanted = torch.tensor([[0, 2, 4, 6, 8, 10]])
        self.assertTrue(torch.equal(lookup(rows, features, wanted)[..., 0, 0], wanted))
        for bad in [3, 13, -1]:
            with self.assertRaises(ValueError):
                lookup(rows, features, torch.tensor([[bad]]))

    def test_cached_features_reproduce_original_retrieval(self):
        from pi1.retrieval import encode, retrieve, score_retrieval, split

        b, q = split(self.rec, 6)
        keys = encode(self.vision, self.rec.rgb, torch.cat([b, q]))
        self.assertEqual(score_retrieval(self.rec, b, q, keys), retrieve(self.vision, self.rec, 6))
        with self.assertRaises(ValueError):
            score_retrieval(self.rec, b, q, keys[:-1])

    def test_overlap_and_out_of_range_forecast_are_rejected(self):
        from pi1.retrieval import encode, score_retrieval, split

        b, q = split(self.rec, 6)
        features = encode(self.vision, self.rec.rgb, torch.cat([b, q]))
        for wrong in [q - 42, q + 1, q.roll(1, dims=1)]:
            with self.assertRaises(ValueError):
                score_retrieval(self.rec, b, wrong, features)

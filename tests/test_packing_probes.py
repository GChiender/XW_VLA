from pathlib import Path
import unittest

from pi1.recall_eval import read_model
from pi1.train import load

ROOT = Path(__file__).resolve().parents[1]


class InterventionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.memory, _ = read_model(ROOT / "runs/recall_wide/31_motion.pt")
        cls.policy, _ = load(ROOT / "runs/gqa/model.pt")

    def test_count_invariance_and_bit_counterexample(self):
        from pi1.packing_probes import count_probe

        out = count_probe(self.memory, pairs=8, seed=26121973)
        for mode in ("binary", "confirmed"):
            self.assertEqual(out[mode]["first"], 16)
            self.assertEqual(out[mode]["stationary_changes"], 0)
            self.assertEqual(out[mode]["outside_changes"], 0)
        self.assertEqual(out["binary"]["second"], 0)
        self.assertEqual(out["binary"]["after_exit"], 0)
        self.assertEqual(out["confirmed"]["second"], 16)
        self.assertEqual(out["confirmed"]["after_exit"], 16)
        self.assertEqual(out["confirmed"]["every_frame"], 16)

    def test_verifier_camera_is_the_only_intervention_on_first_attempt(self):
        from pi1.packing_probes import hand_probe

        out = hand_probe(self.memory, self.policy, pairs=16, seed=26121973)
        normal, hidden, swap = (out[k] for k in ("normal", "hidden", "swapped"))
        self.assertGreater(normal["right_item"], 0)
        self.assertEqual(normal["right_refused"], 0)
        self.assertEqual(normal["wrong_passed"], 0)
        for altered in (hidden, swap):
            self.assertEqual(normal["right_item"], altered["right_refused"])
            self.assertEqual(normal["wrong_item"], altered["wrong_item"])
        self.assertEqual(hidden["wrong_passed"], 0)
        self.assertEqual(swap["wrong_passed"], normal["wrong_item"])

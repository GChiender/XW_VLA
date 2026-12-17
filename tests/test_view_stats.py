import math
import unittest


class ViewStatisticsTests(unittest.TestCase):
    def test_pair_by_episode_never_by_query(self):
        from evidence.view_stats import paired

        first = paired([0.11] * 40, [0.09] * 40)
        self.assertEqual(first, paired([0.11] * 40, [0.09] * 40))
        self.assertAlmostEqual(first["delta"], -0.02)
        self.assertEqual(first["lower"], 40)
        self.assertEqual(first["higher"], 0)
        for v in first["ci95"]:
            self.assertAlmostEqual(v, -0.02)
        tiny = paired([1, 2, 1, 1], [2, 1, 1, 1])
        self.assertEqual((tiny["higher"], tiny["lower"], tiny["tied"]), (1, 1, 2))
        self.assertIsNone(tiny["ci95"])
        for bad in [[], [0.1] * 2, [0.2, math.nan, 0.1], [1, 1, -0.3]]:
            with self.assertRaises(ValueError):
                paired([1, 1, 1], bad)

    def test_event_windows_have_equal_episode_weight_and_no_empty_groups(self):
        from evidence.view_stats import subset

        result = subset(
            [10, 10, 10, 11, 12], [True, True, False, True, False], {"example": [0, 0, 99, 1, 88]}
        )
        self.assertEqual((result["episodes"], result["queries"]), (2, 3))
        self.assertEqual(result["mean"]["example"], 0.5)
        with self.assertRaises(ValueError):
            subset([10], [False], {"example": [2]})
        with self.assertRaises(ValueError):
            subset([10, 11], [True, True], {"example": [2]})

    def test_channel_balancing_preserves_joint_and_gripper_units(self):
        from evidence.view_stats import axes

        result = axes([1] * 14 + [0.3, 2.0], [2] * 14 + [0.6, 8.0])
        self.assertEqual(result, {"arm": 0.5, "right": 0.5, "left": 0.25, "grippers": 0.375})
        with self.assertRaises(ValueError):
            axes([1] * 16, [0] * 16)
        with self.assertRaises(ValueError):
            axes([1] * 15, [2] * 15)

from copy import deepcopy
import unittest


def capture():
    return {
        f"can{bus}{motor}": [
            [0.001, 1, 20, 20, 2048, 2000, 31111],
            [0.10, 1, 20, 20, 2048, 2000, 32222],
            [0.21, 1, 20, 20, 2048, 2000, 33333],
        ]
        for bus in (0, 1)
        for motor in range(1, 9)
    }


class MotorLogTests(unittest.TestCase):
    def test_each_tick_uses_the_last_received_sample_not_the_nearest_one(self):
        from evidence.openarm_offline import align

        raw = capture()
        raw["can11"][1][0] += 0.0001
        frames = list(align(raw, 10))
        self.assertEqual([x[0] for x in frames], [0.1, 0.2])
        self.assertEqual(frames[0][1]["can11"][-1], 31111)
        self.assertEqual(frames[0][1]["can01"][-1], 32222)
        self.assertEqual(frames[1][1]["can11"][-1], 32222)
        changed = deepcopy(raw)
        changed["can11"][1][-1] = 123
        self.assertEqual(frames[0], next(align(changed, 10)))

    def test_missing_or_invalid_channels_are_reported(self):
        from evidence.openarm_offline import align

        for kind in ("missing", "empty", "reverse", "nan", "bounds", "layout"):
            raw = capture()
            stream = raw["can01"]
            if kind == "missing":
                del raw["can01"]
            if kind == "empty":
                stream.clear()
            if kind == "reverse":
                stream[1][0] = 1.0
            if kind == "nan":
                stream[1][0] = float("nan")
            if kind == "bounds":
                stream[1][6] = 65536
            if kind == "layout":
                stream[0].pop()
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                list(align(raw, 10))

    def test_coverage_reports_stale_and_disjoint_without_faking_an_action(self):
        from evidence.openarm_offline import summarize

        raw = capture()
        stats = summarize(raw, 10)
        self.assertEqual(stats["ticks"], 2)
        self.assertEqual(stats["worst_age_ms"], 100.0)
        self.assertEqual(stats["worst_spread_ms"], 0.0)
        self.assertNotIn("action", stats)
        raw["can02"] = [[0.25, 1, 20, 20, 2048, 2000, 33333]]
        with self.assertRaises(ValueError):
            summarize(raw, 10)

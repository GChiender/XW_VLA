import unittest
from evidence.appearance_result import compare_sets


class ComparisonTest(unittest.TestCase):
    def test_boolean_false_and_frame_zero_are_distinct(self):
        a = dict(
            group="M",
            index=0,
            strict=False,
            screen=False,
            both=False,
            left_held=False,
            right_held=False,
            left_open=0,
            left_close=None,
            right_open=2,
            right_close=3,
            two_close=False,
        )
        b = dict(a, left_close=4, two_close=True)
        pairs = compare_sets([a], [b])
        self.assertEqual(pairs["two_close"], dict(pairs=1, off=0, on=1, gained=1, lost=0))
        self.assertEqual(pairs["left_open"]["off"], 1)
        self.assertEqual(pairs["left_close"]["gained"], 1)
        self.assertEqual(pairs["both"]["on"], 0)
        self.assertEqual(compare_sets([b], [a])["two_close"]["lost"], 1)

    def test_limits_outside_original_duration(self):
        import numpy as np
        from evidence.appearance_result import demo_commands

        t = {k: np.zeros((1, 35), bool) for k in ("invalid", "range", "slew")}
        t["raw"] = np.zeros((1, 5, 16), np.float32)
        t["state"] = np.zeros((1, 35, 16), np.float32)
        t["count"] = np.array([3])
        t["raw"][0, 2:, 0] = 4
        t["range"][0, 2:5] = True
        t["command"] = t["state"].copy()
        t["command"][:, 1:5] = t["raw"][:, 1:]
        row = dict(range_frames=3, raw_range_frames=3, joint_correction_rad=12 / 56)
        demo_commands(t, 0, row)
        self.assertEqual(row["range_frames"], 1)
        self.assertEqual(row["raw_range_frames"], 1)
        self.assertAlmostEqual(row["joint_correction_rad"], 4 / 28)
        self.assertEqual(row["padding"]["range_frames"], 2)
        self.assertEqual(row["padding"]["steps"], 2)
        self.assertEqual(row["stop"]["steps"], 30)
        self.assertEqual(row["stop"]["range_frames"], 0)

    def test_reject_unattached_screen_override(self):
        import numpy as np
        from pi1.fold_env import fold_scores
        from evidence.appearance_result import augment

        frames = 33
        s = np.zeros((1, frames, 16), np.float32)
        y, x = np.mgrid[:3, :3].astype(np.float32) * 0.1
        mesh = np.tile(np.stack((x, y, np.zeros_like(y)), -1), (1, frames, 1, 1, 1))
        t = dict(
            state=s,
            mesh=mesh,
            held=np.zeros((1, frames, 2), bool),
            closed=np.ones((1, frames, 2), bool),
            tip=np.ones((1, frames, 2, 3), np.float32),
            jaw=np.ones((1, frames, 2, 3), np.float32),
            raw=s[:, :3],
            count=np.array([3]),
        )
        for k in ("invalid", "range", "slew"):
            t[k] = np.zeros((1, frames), bool)
        r = dict(config=dict(kind="demo", scene=dict(width=0.2, length=0.2)), rows=fold_scores(t, 0.2, 0.2))
        r["rows"][0]["screen"] = True
        with self.assertRaisesRegex(ValueError, "score mismatch"):
            augment(t, r, "demo")

    def test_reject_copied_condition_for_entire_population(self):
        import numpy as np
        from evidence.appearance_integrity import distinct_views

        h = np.array([[["a", "b"], ["a", "b"]], [["a", "c"], ["a", "d"]]])
        distinct_views(h)
        h[1, 1] = h[1, 0]
        with self.assertRaisesRegex(ValueError, "identical"):
            distinct_views(h)

    def test_shift_requires_visible_change_with_and_without_live_input(self):
        import numpy as np
        from evidence.appearance_result import shifts

        a = dict(
            command=np.zeros((2, 51, 16)),
            held=np.zeros((2, 51, 2), bool),
            state=np.zeros((2, 51, 16)),
            noise=np.zeros((2, 2)),
            mesh=np.zeros((2, 51, 1, 1, 3)),
            tip=np.zeros((2, 51, 2, 3)),
            observed=np.zeros((2, 2)),
            provided=np.zeros((2, 2)),
            tokens=np.zeros((2, 2)),
            sample=np.zeros((2, 2, 50, 16)),
        )
        b = {k: v.copy() for k, v in a.items()}
        b["mesh"][:, 25:, ..., 0] = 0.03
        b["observed"][0, 1] = 1
        for frozen in (True, False):
            b["provided"][0, 1] = 0 if frozen else 1
            with self.subTest(frozen=frozen), self.assertRaisesRegex(ValueError, "invisible"):
                shifts(a, b, frozen)
        b["observed"][1, 1] = 1
        with self.assertRaisesRegex(ValueError, "live image"):
            shifts(a, b, False)
        b["provided"][:, 1] = 0
        self.assertEqual(shifts(a, b, True)["provided"], 0)
        b["provided"][:, 1] = 1
        self.assertEqual(shifts(a, b, False)["observed"], 2)

    def test_demo_cannot_substitute_commands_at_any_phase(self):
        import numpy as np
        from evidence.appearance_result import demo_commands

        t = {k: np.zeros((1, 35), bool) for k in ("invalid", "range", "slew")}
        t["state"] = np.zeros((1, 35, 16), np.float32)
        t["raw"] = np.zeros((1, 5, 16), np.float32)
        t["raw"][0, 0, 7] = -0.001
        t["count"] = np.array([3])
        t["command"] = t["state"].copy()
        demo_commands(t, 0, {})
        for key, at in (("state", 0), ("command", 0), ("command", 1), ("command", 4), ("command", 34)):
            changed = t[key].copy()
            changed[0, at, 7] = 0.002
            with self.subTest(key=key, at=at), self.assertRaisesRegex(ValueError, "demo"):
                demo_commands({**t, key: changed}, 0, {})

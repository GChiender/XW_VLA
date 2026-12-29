import unittest
import numpy as np
from evidence.appearance_ledger import identical


class LedgerTest(unittest.TestCase):
    def test_same_numeric_value_must_not_hide_unequal_bytes_or_extra_field(self):
        x = dict(t=np.array([0.0], np.float32))
        identical(x, dict(t=np.zeros(1, np.float32)))
        for y in (
            dict(t=np.array([-0.0], np.float32)),
            dict(t=np.zeros(1, np.float64)),
            dict(t=x["t"], other=np.ones(1)),
            dict(t=x["t"].reshape(1, 1)),
        ):
            with self.subTest(y=y), self.assertRaises(ValueError):
                identical(x, y)

    def test_timeline_does_not_treat_single_hold_as_pair(self):
        from evidence.appearance_ledger import timeline

        # Only the second double grasp is continuous for three steps.
        a = np.array([[0, 0], [0, 1], [0, 0], [1, 1], [1, 0], [0, 0], [1, 1], [1, 1], [1, 1], [0, 0]], bool)
        r = timeline(a, 1)
        self.assertEqual(r.get("initial"), "right")
        self.assertEqual(r["first_new_pair"], 3)
        self.assertEqual(r["first_free"], 5)
        self.assertEqual(r["released_at_end"], 9)
        self.assertTrue(r["repin"])
        self.assertEqual(r["held_both_steps"], 4)
        self.assertEqual(r["retention"], 0)
        inherited = timeline(a, 6)
        self.assertEqual(inherited["initial"], "both")
        self.assertEqual(inherited["retention"], 2)
        self.assertIsNone(inherited["first_new_pair"])
        self.assertFalse(inherited["repin"])

    def test_trailing_missing_or_out_of_order_rows_rejected_before_replay(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from evidence.appearance_ledger import handover

        cases = (
            "ready.live",
            "right.live",
            "right.flat",
            "right.blank",
            "carry.live",
            "carry.flat",
            "release.live",
            "release.flat",
            "release.blank",
            "release.hold",
        )
        ordered = [{"group": g, "index": i} for g in "OP" for i in range(16)]
        keys = [size + "." + k for size in ("vary", "large") for k in cases]
        with TemporaryDirectory() as folder:
            for bad in (ordered + ordered[:1], ordered[:-1], ordered[::-1]):
                rows = {k: ordered for k in keys}
                rows["large.release.hold"] = bad
                (Path(folder) / "handover.json").write_text(
                    json.dumps({"rows": rows, "summary": dict.fromkeys(keys)})
                )
                with self.subTest(length=len(bad)):
                    try:
                        with self.assertRaises(ValueError):
                            handover(Path(folder))
                    except FileNotFoundError:
                        self.fail("tried to replay a report with incorrect scene IDs")

    def test_constant_grip_checks_entry_and_final_state_even_without_edges(self):
        import copy
        from evidence.appearance_ledger import row_audit

        t = dict(
            held=np.ones((1, 4, 2), bool),
            closed=np.ones((1, 4, 2), bool),
            state=np.zeros((1, 4, 16)),
            command=np.zeros((1, 4, 16)),
        )
        d = dict(
            carried=[True, True],
            closed_start=[True, True],
            end_held=[True, True],
            end_closed=[True, True],
            first_new_pair=None,
            first_free=None,
            opened=[None, None],
            closed=[None, None],
            new_pins=[None, None],
            first_loss=[None, None],
        )
        entry = dict(
            delta=d,
            simultaneous_after=2,
            repinned_after_release=False,
            release_at=None,
            first_2_command_mm=[[0, 0], [0, 0]],
            first_2_state_mm=[[0, 0], [0, 0]],
            first_2_raw_mm=None,
            group="O",
            screen=False,
            strict=False,
            released=False,
            open_end=False,
            both_before=True,
            gap_at_mm=8,
            pair_mm=8,
        )
        self.assertEqual(row_audit(t, 0, entry, 1, True)["initial"], "both")
        for key in ("carried", "closed_start", "end_held", "end_closed", "both_before"):
            bad = copy.deepcopy(entry)
            if key == "both_before":
                bad[key] = False
            else:
                bad["delta"][key][0] = False
            with self.subTest(key=key), self.assertRaises(ValueError):
                row_audit(t, 0, bad, 1, True)

    def test_entrance_counts_do_not_turn_separate_holds_into_one_pair(self):
        from evidence.appearance_ledger import by_entry

        single = dict(
            screen=False,
            strict=False,
            released=False,
            open_end=False,
            new_pair=False,
            before_right_loss=False,
            regained=False,
            left_open=False,
            left_pin=False,
            first_free=None,
            free_by_two=False,
            release_two_open=False,
            retention=0,
            held_both_steps=0,
            gap_start=6,
            gap_end=6,
            gap_reduction=0,
        )
        stats = by_entry([dict(single, initial=v) for v in ("left", "right", "right", "both", "free")])
        self.assertEqual(stats.get("both_at"), 1)
        self.assertEqual(stats.get("carried"), [2, 3])

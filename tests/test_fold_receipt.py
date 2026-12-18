import unittest
from evidence.fold_receipt import reconcile


class Receipts(unittest.TestCase):
    def test_later_grid_replay_and_unrelated_checks_do_not_change_the_main_receipt(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from evidence import fold_receipt as audit

        with (
            TemporaryDirectory() as directory,
            patch.object(audit, "trace_count", return_value={"total": {}}),
            patch.object(audit, "rescore", return_value={}),
            patch.object(audit, "offline", return_value={}),
            patch("builtins.print"),
        ):
            root = Path(directory)
            keep = {
                "holdout-repeat.json",
                "baseline-audit.json",
                "guard.json",
                "contact.json",
                "dev1-audit.json",
            }
            for name in keep | {"other-audit.json", "grid-repeat.json", "pilot-repeat.json"}:
                (root / name).write_text("{}")
            self.assertEqual(set(audit.verify(root)["evidence_sha256"]), keep)

    def test_paired_metadata_and_layout_must_match_before_scoring(self):
        from pathlib import Path
        from unittest.mock import patch
        import numpy as np
        from evidence import fold_receipt as audit

        model = {"weights": 813, "python": "3.12.14", "lerobot": "0.7.1"}
        a = dict(
            ids=np.zeros((40, 4), np.int64),
            target=np.zeros((40, 25, 16), np.float32),
            state=np.zeros((40, 16), np.float32),
            seeds=np.zeros((40, 4), np.int64),
            views=np.full((40, 4, 2), b"a" * 64, dtype="S64"),
            tokens=np.zeros((40, 200), np.int64),
            prediction=np.zeros((40, 4, 4, 50, 16), np.float32),
        )
        first = dict(model=model, n=640, modes=list(audit.fold_wrists.MODES), sha256="w", digests={})
        second = dict(
            first, modes=list(audit.fold_regions.LABELS), sha256="r", source_sha256="w", anchor_queries=320
        )

        def read(file):
            if file.name == "guard.json":
                raise StopIteration
            return {"config": {"model": model}}

        def rejected(slot=None, meta=None, fields=None):
            pairs = []
            for row in (first, second):
                pairs.extend([(row, a), (dict(row, matches_archive=row["sha256"]), a)])
            if slot is not None:
                pairs[slot] = ({**pairs[slot][0], **(meta or {})}, {**a, **(fields or {})})
            with (
                patch.object(audit, "read", side_effect=read),
                patch.object(audit.fold_regions, "prior", side_effect=pairs),
                patch.object(audit.fold_wrists, "score", return_value={}),
                patch.object(audit.fold_regions, "reductions", return_value={}),
            ):
                try:
                    audit.offline(Path("trial"))
                except StopIteration:
                    return False
                except ValueError:
                    return True
            self.fail("did not reach the expected boundary")

        self.assertFalse(rejected())
        for slot in range(4):
            with self.subTest(slot=slot):
                self.assertTrue(rejected(slot, {"modes": ["renamed"] * 4}))
                self.assertTrue(rejected(slot, {"model": dict(model, weights=0)}))
                self.assertTrue(rejected(slot, fields={"state": a["state"].astype(np.float64)}))
                self.assertTrue(rejected(slot, fields={"views": a["views"][:, :3]}))
        self.assertTrue(rejected(2, {"anchor_queries": 319}))
        self.assertTrue(rejected(3, {"source_sha256": "other"}))

    def test_numerators_exclude_unlearned_controls_and_reject_lost_proofs(self):
        model = dict(n=16, cycles=26, sha256="r", helper=True, model=True, actions_sha256="x")
        control = dict(model, model=False, helper=False, sha256="c")
        model_audit = dict(n=16, sha256="r", resimulated=True, cameras=True, controller=True)
        control_audit = dict(model_audit, sha256="c", controller=False)
        original = dict(
            sha256="r", queries=416, exact_queries=416, original="x", recomputed="x", max_difference=0.0
        )
        trials = {"a": model, "b": control}
        audit = {"a": model_audit, "b": control_audit}
        result = reconcile(trials, audit, {"a": original})
        self.assertEqual(
            result, dict(archives=2, rollouts=32, observations=832, model_batches=1, exact_queries=416)
        )
        for forged in (
            {},
            {"a": original, "b": original},
            {"a": dict(original, exact_queries=415)},
            {"a": dict(original, original="y", recomputed="y")},
        ):
            with self.assertRaises(ValueError):
                reconcile(trials, audit, forged)
        for forged in (
            {"a": model_audit},
            {**audit, "a": dict(model_audit, cameras=False)},
            {**audit, "b": dict(control_audit, n=15)},
        ):
            with self.assertRaises(ValueError):
                reconcile(trials, forged, {"a": original})
        with self.assertRaises(ValueError):
            reconcile({}, {}, {})

    def test_validation_uses_its_own_proofs_not_development_repeats(self):
        from unittest.mock import patch
        from pathlib import Path
        from evidence import fold_receipt as module

        with (
            patch.object(module, "read", return_value={}),
            patch.object(module, "checksum", return_value="hash"),
            patch.object(module.fold_summary, "summarize", return_value={}),
            patch.object(module.fold_transfer, "summarize", side_effect=[{}, RuntimeError("stop")]) as score,
        ):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                module.rescore(Path("new"))
        self.assertEqual(score.call_args.args[1], ["validate"])

    def test_incomplete_coverage_must_fail_before_local_counts(self):
        from evidence.fold_receipt import coverage

        for removed in ("guard", "case", "contact", "source"):
            variants = "black grey white yellow freeze freeze1 desaturate occlude dim other".split()
            conditions = ["clean", "swap"] + [s + "." + v for s in ["left", "right"] for v in variants]
            g = {
                s + "/large.select." + k: dict(cases=dict.fromkeys(conditions))
                for s in "EF"
                for k in ("none", "left", "right")
            }
            c = {
                layout: dict(
                    proof={s + "/" + layout + ".pi05.base.live.live." + d: 1 for s, d in zip("CD", shifts)}
                )
                for layout, shifts in [("large", ("0", "0")), ("vary", ("30", "-30"))]
            }
            coverage(g, c)
            if removed == "guard":
                g.popitem()
            if removed == "case":
                next(iter(g.values()))["cases"].popitem()
            if removed == "contact":
                c.popitem()
            if removed == "source":
                c["vary"]["proof"].popitem()
            with self.assertRaises(ValueError):
                coverage(g, c)

    def test_paired_boolean_arrays_decide_counts_even_when_aggregate_is_also_forged(self):
        from evidence.fold_receipt import count_guard
        import numpy as np

        pins = np.array([[True, False], [True, True]])
        expected = ~pins
        row = dict(
            n=2,
            base_reopens=2,
            base_wrong_reopens=1,
            after_wrong_reopens=0,
            before_different=1,
            accepted_different=0,
            paused=1,
            single_view_accepts_different=0,
            accepted_reopens=1,
            accepted_needed=1,
            missing=1,
            candidate=[[False, True], [False, True]],
            retry=[[False, True], [False, False]],
            pause=[False, True],
            good=[[True, True], [True, False]],
            duplicate=[False, False],
            crossed=[False, False],
        )
        count_guard(row, pins, expected)
        for field in ("n", "base_reopens", "after_wrong_reopens", "accepted_different", "paused", "missing"):
            with self.assertRaises(ValueError):
                count_guard({**row, field: 99}, pins, expected)
        with self.assertRaises(ValueError):
            count_guard({**row, "pause": [False, False]}, pins, expected)

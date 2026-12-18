import unittest

import numpy as np
from evidence import fold_supplement as study


class Supplement(unittest.TestCase):
    def test_only_actual_paired_direct_traces_contribute(self):
        def sample(n):
            return dict(
                queries=n,
                actions="hash",
                matches="other",
                verified_fields=["mesh", "sample", "tokens", "state", "observed"],
            )

        records = {"x": sample(416), "y": sample(1040)}
        self.assertEqual(study.queries(records, {"x": 26, "y": 65}), 1456)
        for change in ({"queries": 415}, {"actions": ""}, {"verified_fields": ["sample"]}, {"matches": ""}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                study.queries(dict(records, x=dict(records["x"], **change)), {"x": 26, "y": 65})
        with self.assertRaises(ValueError):
            study.queries(dict(records, z=sample(416)), {"x": 26, "y": 65})
        with self.assertRaises(ValueError):
            study.queries({"x": sample(416)}, {"x": 26, "y": 65})

    def test_replay_anchors_all_ten_starts_in_order(self):
        q = np.arange(20 * 16, dtype=np.float32).reshape(20, 16)
        a = dict(state=q, query=np.array([[e, t] for e in range(10) for t in (0, 30)]))
        study.check_initial(a, q[::2])
        for changed in (q[::2][::-1], q[1::2], q[::2].astype(np.float64)):
            with self.assertRaises(ValueError):
                study.check_initial(a, changed)
        with self.assertRaises(ValueError):
            study.check_initial(dict(a, query=np.zeros((20, 2), int)), q[::2])

    def test_shared_appearance_anchors_include_view_names_and_motion(self):
        fields = {k: np.zeros((2, 3)) for k in ("ids", "tokens", "state", "target", "seeds")}
        a = dict(
            fields, views=np.zeros((2, 4, 2), dtype="S64"), prediction=np.zeros((2, 4, 4, 50, 16), np.float32)
        )
        report = dict(
            modes=["base", "fingers", "shade", "both"], source_sha256="original", n=640, anchor_queries=160
        )
        study.check_anchor(a, a, report, "original")
        for key in ("views", "prediction", "ids"):
            b = {k: x.copy() for k, x in a.items()}
            b[key].flat[0] = 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                study.check_anchor(a, b, report, "original")
        for change in (
            dict(modes=list(reversed(report["modes"]))),
            dict(source_sha256="stale"),
            dict(anchor_queries=159),
        ):
            with self.assertRaises(ValueError):
                study.check_anchor(a, a, dict(report, **change), "original")

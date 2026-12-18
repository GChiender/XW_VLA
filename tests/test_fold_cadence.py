import unittest
import numpy as np
from evidence import fold_cadence as study


class Cadence(unittest.TestCase):
    def test_only_chosen_first_states_are_used_and_never_already_holding(self):
        self.assertEqual(study.starts("common", 16), [0] * 16)
        self.assertEqual(study.starts("varied", 16), [8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5])
        for args in (("unknown", 16), ("varied", -1), ("common", 15)):
            with self.assertRaises(ValueError):
                study.starts(*args)
        q = np.arange(32, dtype=np.float32).reshape(2, 16)
        t = dict(state=q[:, None, :].copy(), held=np.zeros((2, 1, 2), bool))
        study.check_start(t, q)
        t["held"][0, 0, 1] = True
        with self.assertRaises(ValueError):
            study.check_start(t, q)
        t["held"].fill(False)
        with self.assertRaises(ValueError):
            study.check_start(t, q[::-1])

    def test_agree_through_frame_ten_and_the_full_first_prediction_only(self):
        def create(n):
            m = {k: np.zeros((2, 12)) for k in ("mesh", "held", "state", "command", "closed", "tip", "jaw")}
            m.update({k: np.zeros((2, n, 50)) for k in ("sample", "observed", "provided", "tokens")})
            return dict(m, friction=np.ones(2), noise=np.arange(2 * n).reshape(n, 2).T)

        slow, fast = create(26), create(65)
        fast["mesh"][0, 11] = 1
        fast["sample"][1, 1, 0] = 1
        study.paired(slow, fast)
        for key, idx in (
            ("noise", (0, 25)),
            ("state", (1, 10)),
            ("command", (0, 10)),
            ("sample", (0, 0, 49)),
            ("observed", (0, 0, 2)),
            ("friction", (1,)),
            ("mesh", (0, 10)),
        ):
            other = create(65)
            other[key][idx] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                study.paired(slow, other)
        with self.assertRaises(ValueError):
            study.paired(fast, slow)

    def test_release_and_reclose_are_events_not_an_initial_closed_state(self):
        closed = np.array([[1, 0], [1, 1], [0, 1], [1, 0], [0, 1]], bool)
        self.assertEqual(
            study.events(closed),
            dict(
                left_opens=2,
                left_closures=1,
                right_opens=1,
                right_closures=2,
                left_ever_open=True,
                right_ever_open=True,
            ),
        )
        s = study.events(np.ones((18, 2), bool))
        self.assertEqual(s["left_closures"], 0)
        self.assertFalse(s["right_ever_open"])
        with self.assertRaises(ValueError):
            study.events(closed.astype(float))
        with self.assertRaises(ValueError):
            study.events(closed[:, :1])

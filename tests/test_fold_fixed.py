import unittest

import numpy as np
from evidence.fold_fixed import Fixed, verify_signal


class ConstantControl(unittest.TestCase):
    def setUp(self):
        self.q = np.arange(16, dtype=np.float32) * 0.01
        self.expected = np.tile(self.q, (3, 2, 50, 1))
        self.expected[:, :, :12, [7, 15]] = 0.030
        self.expected[:, :, 12:, [7, 15]] = 0.0

    def test_identical_packet_at_every_call_independent_of_inputs(self):
        initial = self.q.copy()
        worker = Fixed(initial)
        initial.fill(0.0)
        for x in [0, 1]:
            out = worker.predict(np.full((3, 16), x, np.float32), None, None, None)
            np.testing.assert_array_equal(out["actions"], self.expected[:, x])
            self.assertEqual(out["actions"].dtype, np.float32)
            self.assertEqual(out["tokens"].shape, (3, 0))
            self.assertEqual(worker.meta["weights"], 0)
            out["actions"].fill(0.0)
        for bad in [self.q[:-1], self.q.astype(np.float64), np.full(16, np.nan, np.float32)]:
            with self.assertRaises(ValueError):
                Fixed(bad)

    def test_every_block_is_checked_against_initial_pose_and_clock(self):
        t = dict(
            state=np.tile(self.q, (3, 81, 1)),
            sample=self.expected.copy(),
            tokens=np.empty((3, 2, 0), np.int64),
            peak_bytes=np.zeros((3, 2)),
            ms=np.zeros((3, 2)),
        )
        cfg = dict(batch=3, cycles=2, model=Fixed(self.q).meta)
        verify_signal(t, cfg)
        for name, index in [
            ("sample", (1, 1, 49, 3)),
            ("sample", (0, 1, 12, 7)),
            ("state", (2, 0, 0)),
            ("peak_bytes", (1, 0)),
            ("ms", (2, 0)),
        ]:
            other = {**t, name: t[name].copy()}
            other[name][index] += 0.001
            with self.assertRaises(ValueError):
                verify_signal(other, cfg)
        with self.assertRaises(ValueError):
            verify_signal({**t, "tokens": np.zeros((3, 2, 1), np.int64)}, cfg)
        with self.assertRaises(ValueError):
            verify_signal(t, {**cfg, "model": {**cfg["model"], "weights": 813}})

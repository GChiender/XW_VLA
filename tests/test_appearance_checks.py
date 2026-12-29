import unittest
import numpy as np
from pi1.fold_env import _digests
from evidence import appearance_checks as checks


class FrameChecks(unittest.TestCase):
    def test_rejects_false_frozen_or_swapped_view(self):
        frames = np.arange(2 * 2 * 2 * 4 * 3, dtype=np.uint8).reshape(2, 2, 2, 4, 3)
        first = frames + 1
        observed = _digests(frames)
        for mode, expected in (
            ("live", frames),
            ("blank", frames),
            ("black", np.zeros_like(frames)),
            ("swap", frames[:, ::-1]),
            ("frozen", first),
        ):
            checks.verify_view(frames, first, observed, _digests(expected), mode)
            with self.assertRaisesRegex(ValueError, "provided", msg=mode):
                checks.verify_view(frames, first, observed, _digests(expected[:, ::-1] + 2), mode)
            with self.assertRaisesRegex(ValueError, "image", msg=mode):
                checks.verify_view(frames[:, ::-1], first, observed, _digests(expected), mode)
        with self.assertRaisesRegex(ValueError, "provided"):
            checks.verify_view(frames, first, observed, observed, "frozen")

    def test_disjoint_scene_and_noise(self):
        a = dict(seed=80, noise=0)
        checks.distinct([a, dict(seed=81, noise=26)])
        for b in (dict(seed=80, noise=100000), dict(seed=82, noise=25), dict(seed=82, noise=15025)):
            with self.assertRaisesRegex(ValueError, "reused"):
                checks.distinct([a, b])

    def test_first_crossing_and_prefix(self):
        # The 26th prediction is outside the applied prefix, even for the early test.
        a = np.zeros((4, 4, 2, 50, 16), np.float32)
        a[2:, :, :, :, [7, 15]] = 0.03
        for i, step in enumerate([7, 8, 18, 19, 25, 26, 0, 1]):
            if step:
                a[:2, i // 2, i % 2, step - 1, 7] = 0.012
                a[2, i // 2, i % 2, step - 1, 7] = 0.007
                a[3, i // 2, i % 2, step - 1, 15] = 0.007
        ids = np.array([[0, 0, 50, 13, 30], [0, 0, 31, 32, 30], [0, 1, 70, 13, 30], [0, 2, 20, 13, 30]])
        got = checks.measure(dict(prediction=a, ids=ids))
        for k in ("left_open", "left_close", "right_close", "early_open"):
            steps, ok = got[k]
            self.assertEqual(steps.ravel().tolist(), [7, 8, 18, 19, 25, 26, 0, 1])
            self.assertEqual(np.flatnonzero(ok).tolist(), [0, 1, 2, 3, 4, 7] if k == "early_open" else [1, 2])

    def test_open_before_close(self):
        self.assertEqual(checks.first_cycle(np.array([1, 1, 0, 0, 1, 0], bool)), (2, 4))
        self.assertEqual(checks.first_cycle(np.array([1, 1, 0, 0, 0, 0], bool)), (2, None))
        self.assertEqual(checks.first_cycle(np.array([0, 0, 1, 1, 0, 1], bool)), (0, 2))
        self.assertEqual(checks.first_cycle(np.array([1, 1], bool)), (None, None))

    def test_instruction_constant_state_may_change(self):
        # The pinned processor joins instruction and discretized state.
        from evidence.appearance_offline import validate

        labels = ["a", "b"]
        report = dict(modes=labels, n=16, batch_ms=[1])
        a = dict(
            ids=np.array([[0, 0, 35, 13, 1], [0, 0, 16, 32, 1]]),
            state=np.zeros((2, 16)),
            target=np.zeros((2, 25, 16)),
            seeds=np.arange(8).reshape(2, 4),
            clock=np.ones((2, 14)),
            pts=np.zeros((2, 2, 2)),
            views=np.zeros((2, 2, 2)),
            tokens=np.zeros((2, 200), np.int64),
            prediction=np.zeros((2, 4, 2, 50, 16)),
            mask=np.ones((2, 96, 96)),
        )
        a["target"][0, 12:, 7] = 0.012
        a["state"][1, 0] = 0.35
        a["tokens"][:, :11] = [2, 7071, 235292, 45912, 573, 8123, 34393, 235269, 3040, 235292, 235248]
        a["tokens"][:, 11] = [235274, 235284]
        try:
            validate(a, report, 1, labels, 2)
        except ValueError as exc:
            self.fail(f"Rejected two states under the same task: {exc}")
        a["tokens"][0, 3] = 1688
        with self.assertRaisesRegex(ValueError, "token"):
            validate(a, report, 1, labels, 2)

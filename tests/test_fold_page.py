"""Verify that offline rendering is a view of the same numerical trace."""

from importlib.util import find_spec
import base64
import unittest

import numpy as np


class PageDataTests(unittest.TestCase):
    def test_recovery_view_links_counterfactuals_to_the_correct_decision_frame(self):
        from evidence.fold_recovery_page import described

        t = dict(
            probe_inspect=np.array([[0, 0, 1, 0]], bool),
            retry=np.zeros((1, 4, 2), bool),
            extra_pixels=np.zeros((1, 4, 2), int),
            held=np.zeros((1, 105, 2), bool),
        )
        t["retry"][0, 2, 0] = True
        t["held"][0, 50, 1] = True
        t["held"][0, 75] = True
        t["extra_pixels"][0, 2] = [61, 153]
        d = described(t, 25)
        self.assertEqual(
            d,
            dict(
                frame=50,
                after=75,
                pixels=[61, 153],
                action=[True, False],
                before=[False, True],
                actual=[True, True],
            ),
        )
        t["probe_inspect"][0, 1] = True
        with self.assertRaises(ValueError):
            described(t, 25)

    def test_export_refuses_an_incomplete_or_invalid_recording(self):
        import tempfile
        from pathlib import Path
        from evidence.fold_encode import Frames

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                Frames(root)
            for i in range(681):
                (root / f"{i:04d}.jpg").touch()
            frames = Frames(root)
            self.assertEqual(len(frames), 681)
            with self.assertRaises(ValueError):
                next(iter(frames))

    def test_pack_is_little_endian_tenth_millimetres_and_never_wraps(self):
        self.assertIsNotNone(find_spec("evidence.fold_page"))
        from evidence.fold_page import pack

        x = np.array([[-0.21543, 0.04755, 0.23287], [0.01701, 0.21349, 0.10544]])
        y = np.frombuffer(base64.b64decode(pack(x)), dtype="<i2").reshape(2, 3) / 10000
        np.testing.assert_allclose(x, y, rtol=0, atol=0.000051)
        with self.assertRaises(ValueError):
            pack(x * 20)
        with self.assertRaises(ValueError):
            pack(x * np.nan)

    def test_frame_showing_peak_is_between_grasp_and_release(self):
        from evidence.fold_page import keyframe

        p = np.zeros((12, 5, 5, 3))
        p[0, ..., 2] = 0.3
        p[7, 0, 0, 2] = 0.08
        self.assertEqual(keyframe(p, 5, 10), 7)
        with self.assertRaises(ValueError):
            keyframe(p, 10, 5)

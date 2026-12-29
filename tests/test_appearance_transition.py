import unittest

import numpy as np
from evidence.appearance_transition import commands, prefix


class HandoverTest(unittest.TestCase):
    def test_left_does_not_inherit_right_prefix_or_geometry_after_switch(self):
        q = np.zeros((1, 7, 16))
        q[:, 0, :8] = 1
        q[:, 1:, :8] = 3
        q[:, 1:, 8:] = 4
        ref = dict(command=q, state=q.copy())
        out = prefix(ref, True, 2)
        self.assertEqual(out.shape, (1, 2, 16))
        self.assertEqual(out[0, 1].tolist(), [1] * 8 + [4] * 8)
        self.assertEqual(prefix(ref, False, 2)[0, 1].tolist(), [3] * 8 + [4] * 8)
        proposals = np.full((1, 1, 4, 16), 5.0)
        proposals[:, :, 2:] = 7
        actual = np.concatenate([q[:, :1], out, proposals[:, 0, :2], np.full((1, 2, 16), 6.0)], axis=1)
        state = actual.copy()
        state[:, 4] = 6.0
        t = dict(command=actual, state=state, sample=proposals)
        commands(t, ref, True, 2, False, stride=2, settle=2)
        for j in (1, 2, 3, 4, 6):
            altered = actual.copy()
            altered[0, j, 0] = 3
            with self.subTest(step=j), self.assertRaisesRegex(ValueError, "command"):
                commands(dict(t, command=altered), ref, True, 2, False, stride=2, settle=2)

    def test_inherited_grasp_never_counts_as_new(self):
        from evidence.appearance_transition import events

        p = np.array([[0, 0], [0, 1], [0, 1], [1, 1], [1, 0], [1, 1], [0, 1], [0, 0]], bool)
        a = events(p, p, 2)
        self.assertEqual(a.get("first_new_pair"), 3)
        self.assertEqual(a["new_pins"], [3, 5])
        self.assertEqual(a["first_loss"], [6, 4])
        self.assertEqual(a["first_free"], 7)
        b = events(p, p, 3)
        self.assertIsNone(b["first_new_pair"])
        self.assertEqual(b["new_pins"], [None, 5])
        self.assertEqual(b["first_loss"], [6, 4])
        self.assertEqual(b["end_held"], [False, False])
        self.assertEqual(b["carried"], [True, True])
        self.assertEqual(b["opened"], [6, 4])
        self.assertEqual(b["closed"], [None, 5])
        self.assertIsNone(events(p[:6], p[:6], 3)["first_free"])

    def test_branch_credits_only_changes_after_identical_states(self):
        from evidence.appearance_transition import response

        t = {k: np.zeros((2, 31, 1)) for k in ("state", "mesh", "held", "command", "closed", "jaw", "tip")}
        t.update(
            provided=np.full((2, 2), "a"),
            observed=np.full((2, 2), "a"),
            tokens=np.ones((2, 2, 1)),
            sample=np.ones((2, 2, 50, 16)),
            noise=np.zeros((2, 2)),
            friction=np.ones(2),
        )
        u = {k: v.copy() for k, v in t.items()}
        u["provided"][1, 0] = "b"
        u["sample"][1, 0, 27, 0] = 2
        r = response(t, u, 3, "flat")
        self.assertEqual(r.get("changed_images"), [False, True])
        self.assertEqual(r["changed_chunks"], [False, True])
        self.assertEqual(r["changed_prefix"], [False, False])
        u["state"][0, 3] = 3
        with self.assertRaisesRegex(ValueError, "prefix"):
            response(t, u, 3, "flat")
        u["state"][0, 3] = 0
        u["provided"][1, 0] = "a"
        with self.assertRaisesRegex(ValueError, "identical"):
            response(t, u, 3, "flat")
        u["tokens"][:, 0] = 3
        self.assertEqual(response(t, u, 3, "blank")["changed_tokens"], [True, True])
        u["tokens"][0, 0] = 1
        with self.assertRaisesRegex(ValueError, "text"):
            response(t, u, 3, "blank")

    def test_release_must_follow_pair_and_include_later_regrasp(self):
        from evidence.appearance_transition import events

        for rows, free, again in [
            ([[0, 0], [1, 1], [0, 0], [1, 1]], 2, True),
            ([[0, 1], [0, 0], [0, 1], [1, 1], [0, 0]], 4, False),
            ([[0, 1], [0, 0], [0, 1]], None, False),
            ([[1, 1], [0, 1], [0, 0], [0, 1]], 2, True),
        ]:
            h = np.array(rows, bool)
            record = events(h, h, 0)
            with self.subTest(history=rows):
                self.assertEqual(record["first_free"], free)
                self.assertIs(record.get("repinned_after_release"), again)

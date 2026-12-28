import unittest

import torch

from evidence.wrist_timing import interventions


class TimingTest(unittest.TestCase):
    def test_wrist_interventions(self):
        def pair(n):
            x = torch.full((2, 240, 320, 3), n, dtype=torch.uint8)
            x[1] += 1
            return x

        real, donor, sim = (pair(n) for n in (10, 20, 30))
        for s in (0, 1):
            ref = real.repeat(12, 1, 1, 1, 1)
            ref[1, s], ref[2, 1 - s], ref[3] = donor[s], donor[1 - s], donor
            ref[7, s], ref[8, 1 - s], ref[9:] = sim[s], sim[1 - s], sim
            for j, hand, frame in [
                (4, s, donor),
                (5, 1 - s, donor),
                (6, s, sim),
                (10, s, real),
                (11, 1 - s, real),
            ]:
                ref[j, hand, 72:168, 112:208] = frame[hand, 72:168, 112:208]
            out = interventions(real, donor, sim, s)
            self.assertEqual(out.shape, ref.shape)
            self.assertTrue(torch.equal(out, ref))

    def test_first_event(self):
        import numpy as np
        from evidence.wrist_score import crossing, on_time

        for opening in (True, False):
            x = np.full((7, 50), 0.006 if opening else 0.015, dtype=np.float32)
            for j, frame in enumerate([7, 8, 18, 19, 25, 26]):
                x[j, frame - 1 :] = 0.012 if opening else 0.007
            x[0, 7] = 0.010
            first = crossing(x, opening)
            self.assertEqual(first.tolist(), [7, 8, 18, 19, 25, 26, 0])
            self.assertEqual(on_time(first, 13).tolist(), [False, True, True, False, False, False, False])

    def test_paired_counts_by_episode_and_draw(self):
        import numpy as np
        from evidence.wrist_score import summarize

        first = np.zeros((3, 4, 12), dtype=int)
        first[:, :, 0] = [[13, 13, 13, 13], [0, 0, 26, 19], [13, 0, 0, 0]]
        first[:, :, 1] = [[13, 13, 19, 26], [13, 13, 0, 0], [0, 13, 0, 0]]
        width = np.zeros((*first.shape, 50))
        late = summarize(first, width, 13)
        self.assertEqual((late["n"], late["draws"]), (3, 12))
        base = late["results"]["recorded"]
        self.assertEqual((base["count"], base["all_four"], base["any"]), (5, 1, 2))
        trial = late["results"]["time_target"]
        self.assertEqual((trial["count"], trial["all_four"], trial["any"]), (5, 0, 3))
        self.assertEqual((trial["lost"], trial["gained"]), (3, 3))
        self.assertEqual((trial["segments_down"], trial["segments_up"]), (1, 1))
        early = summarize(first, width, 32)
        self.assertEqual(early["metric"], "premature")
        trial = early["results"]["time_target"]
        self.assertEqual((trial["count"], trial["first_in_tail"], trial["no_cross_50"]), (6, 1, 5))
        self.assertEqual((trial["lost"], trial["gained"]), (3, 3))

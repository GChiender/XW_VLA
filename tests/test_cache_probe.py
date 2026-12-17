import unittest
import torch


class CacheProbeTests(unittest.TestCase):
    def test_every_pair_uses_the_same_noise_and_only_the_selected_layers_change(self):
        from evidence.cache_probe import cache_variants, LABELS

        source = torch.tensor([[[[5.0]]], [[[9.0]]]])
        keys = [(source + i, source + i + 1) for i in range(16)]
        mixed = cache_variants(keys)
        self.assertEqual(len(mixed), 16)
        for i, (k, v) in enumerate(mixed):
            self.assertEqual(k.shape, (len(LABELS), 1, 1, 1))
            self.assertTrue(torch.equal(v, k + 1))
            for j, name in enumerate(LABELS):
                stale = name == "previous" or name == f"band_{i // 4}"
                self.assertEqual(k[j].item(), i + (9 if stale else 5))
        self.assertEqual(source.flatten().tolist(), [5, 9])
        for bad in (keys[:10], [(source[:1], source)] * 16):
            with self.assertRaises(ValueError):
                cache_variants(bad)

    def test_noise_to_action_direction_and_step_times(self):
        from evidence.cache_probe import integrate

        probes = []

        def velocity(x, t):
            probes.append(t.tolist())
            return torch.ones_like(x) * 2

        after = integrate(torch.ones(2, 3, 4), 4, velocity)
        torch.testing.assert_close(after, torch.full_like(after, -1.0))
        self.assertEqual(probes, [[t, t] for t in (1, 0.75, 0.5, 0.25)])
        with self.assertRaises(ValueError):
            integrate(torch.ones(2, 3, 4), 0, velocity)
        with self.assertRaises(ValueError):
            integrate(torch.zeros(1, 2, 3), 1, lambda x, t: x * float("nan"))

    def test_no_missing_duplicate_or_unpaired_times_can_pass(self):
        from evidence.cache_probe import selected_pairs

        rows = selected_pairs(10, 50)
        self.assertEqual(len(rows), 80)
        self.assertTrue(
            all(current - previous == 30 and off in (90, 150) for ep, off, current, previous in rows)
        )
        self.assertEqual([ep for ep, _, _, _ in rows], [i for i in range(10, 50) for _ in range(2)])
        with self.assertRaises(ValueError):
            selected_pairs(9, 50)

    def test_cache_report_rejects_missing_duplicate_and_incompatible_evidence(self):
        from evidence.cache_report import collect
        from evidence.cache_probe import selected_pairs, LABELS, SHORT
        from copy import deepcopy

        modes = [*LABELS, *(f"steps_{n}" for n in SHORT)]
        records = [
            dict(
                episode=e,
                offset=o,
                index=t,
                kv_bytes=9871360,
                valid_tokens=212,
                dtype="torch.float32",
                shape=[5, 241, 64],
                steps=[i / 10 for i in range(10, 0, -1)],
                max_error=0.0,
                official_sha256="a" * 64,
                scores={k: {"error": 0.2, "change": 0.0, "chunk_change": 0.0} for k in modes},
            )
            for e, o, t, prev in selected_pairs(10, 50)
        ]
        p = dict(protocol={"layers": 16}, rows=records)
        self.assertEqual(len(collect([p])[1]), 80)
        for parts in [
            [],
            [p, p],
            [dict(p, rows=records[:-1])],
            [dict(p, rows=records[:2]), dict(p, rows=records[2:], protocol={})],
        ]:
            with self.assertRaises(ValueError):
                collect(parts)
        for k, v in [
            ("index", -1),
            ("shape", [4, 241, 64]),
            ("max_error", 1.0),
            ("steps", [1, 0]),
            ("scores", {}),
            ("valid_tokens", 0),
            ("official_sha256", ""),
        ]:
            wrong = deepcopy(p)
            wrong["rows"][0][k] = v
            with self.subTest(field=k), self.assertRaises(ValueError):
                collect([wrong])

    def test_batch_check_isolates_width_from_other_rows(self):
        from evidence.cache_probe import check_batch

        source = [(torch.ones(2, 1, 1, 1), torch.ones(2, 1, 1, 1))] * 16
        start = torch.zeros(1, 2, 1)
        reference = torch.tensor([[0, 1], [2, 3]], dtype=torch.float32)
        mixed = reference.clone() + 1e-6

        def replay(layers, z, steps):
            self.assertEqual(steps, 10)
            self.assertEqual(len(layers[0][0]), len(z))
            return reference if len(z) == 2 else torch.cat([mixed, torch.zeros(len(z) - 2, 2)])

        result = check_batch(source, start, reference, mixed, replay)
        self.assertEqual(result["same_width_max"], 0)
        self.assertEqual(result["other_rows_max"], 0)
        self.assertGreater(result["expanded_width_max"], 0)
        with self.assertRaises(ValueError):
            check_batch(source, start, reference, mixed + 1, replay)

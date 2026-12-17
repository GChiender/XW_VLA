from hashlib import sha256
import json
from pathlib import Path
import unittest


class SmolHeaderTests(unittest.TestCase):
    def test_offsets_dimensions_types_and_digest_must_agree(self):
        from copy import deepcopy
        from evidence.smol_header import audit

        raw = json.dumps({"x": {"dtype": "BF16", "shape": [4, 2], "data_offsets": [0, 16]}}).encode()
        header = len(raw).to_bytes(8, "little") + raw
        item = dict(
            name="x",
            shape=["4", "2"],
            type="BF16",
            file_offset=len(header),
            byte_length=16,
            parameter_count="8",
        )
        report = {
            "artifact": dict(
                bytes_read=len(header),
                read_scope="header",
                header_sha256=sha256(header).hexdigest(),
                file_size=len(header) + 16,
            ),
            "tensors": [item],
        }
        self.assertEqual(audit(header, report), {"x": [4, 2]})
        for key, val in [
            ("shape", [2, 4]),
            ("file_offset", 4),
            ("byte_length", 8),
            ("type", "F32"),
            ("parameter_count", 4),
        ]:
            changed = deepcopy(report)
            changed["tensors"][0][key] = val
            with self.subTest(field=key), self.assertRaises(ValueError):
                audit(header, changed)
        for tensors in ([], [item, item]):
            with self.assertRaises(ValueError):
                audit(header, dict(report, tensors=tensors))
        with self.assertRaises(ValueError):
            audit(header, dict(report, artifact={**report["artifact"], "header_sha256": "0" * 64}))

    def test_shape_ledger_matches_policy_inputs_and_interleaved_attention(self):
        root = Path(__file__).resolve().parents[1]
        r = json.loads((root / "runs/multiview/smol_header.json").read_text())
        self.assertEqual((r["model"]["tensors"], r["model"]["parameters"]), (500, 450046176))
        self.assertEqual(r["projections"]["state"], [960, 32])
        self.assertEqual(r["projections"]["action_in"], [720, 32])
        self.assertEqual(r["projections"]["action_out"], [32, 720])
        self.assertEqual(r["expert_key_shapes"], [[320, 720], [320, 320]] * 8)
        self.assertEqual(r["normalizer_widths"], [16, 16])
        self.assertEqual(
            r["statistic_shape_differences"],
            {f"observation.images.camera{slot}.count": [[1, 1, 1], [1]] for slot in (1, 2, 3)},
        )

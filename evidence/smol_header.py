"""Independently cross-check REA 7.2.0 and safetensors declarations for the frozen public policy."""

import argparse
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import subprocess

from evidence.inspect_public import inspect
from evidence.openarm_replay import ensure_file


def audit(header, result):
    info = result["artifact"]
    if (
        info["bytes_read"] != len(header)
        or info["read_scope"] != "header"
        or info["header_sha256"] != sha256(header).hexdigest()
        or int.from_bytes(header[:8], "little") != len(header) - 8
    ):
        raise ValueError("header scope or identity mismatch")
    raw = json.loads(header[8:])
    raw.pop("__metadata__", None)
    shapes = {}
    for item in result["tensors"]:
        key = item["name"]
        if key not in raw:
            raise ValueError("unknown or duplicate key")
        src = raw.pop(key)
        a, b = src["data_offsets"]
        shape = src["shape"]
        if (
            list(map(int, item["shape"])) != shape
            or prod(shape) != int(item["parameter_count"])
            or item["type"] != src["dtype"]
            or not 0 <= a <= b <= info["file_size"] - len(header)
            or item["file_offset"] != len(header) + a
            or item["byte_length"] != b - a
        ):
            raise ValueError(f"mismatched declaration: {key}")
        shapes[key] = shape
    if raw:
        raise ValueError("incomplete tensor inventory")
    return shapes


def run(root, rea):
    source = json.loads(Path(__file__).with_name("openarm_smol_sources.json").read_text())["policy"]
    base = root / source["repo"].split("/")[-1]
    version = subprocess.check_output([rea, "--version"], text=True).strip()
    if version != "7.2.0":
        raise ValueError("use REA 7.2.0 for this record")
    output = dict(rea=version, revision=source["revision"])
    ledgers = {}
    for label, name in [
        ("model", "model.safetensors"),
        ("pre", "policy_preprocessor_step_5_normalizer_processor.safetensors"),
        ("post", "policy_postprocessor_step_0_unnormalizer_processor.safetensors"),
    ]:
        path = base / name
        spec = source["files"][name]
        ensure_file(path, spec)
        with path.open("rb") as f:
            prefix = f.read(8)
            header = prefix + f.read(int.from_bytes(prefix, "little"))
        result = inspect(rea, "inspect-model-artifact", path, "--hash", "header")
        ledger = audit(header, result)
        ledgers[label] = ledger
        total = sum(prod(shape) for shape in ledger.values())
        if (
            total != int(result["totals"]["parameter_count"])
            or result["artifact"]["file_size"] != spec["size"]
        ):
            raise ValueError("different total length or parameter count")
        output[label] = dict(
            file=name,
            sha256=spec["sha256"],
            header_bytes=len(header),
            header_sha256=sha256(header).hexdigest(),
            bytes=spec["size"],
            tensors=len(ledger),
            parameters=total,
            by_type=result["totals"]["by_type"],
        )
    model = ledgers["model"]
    output["projections"] = {k: model[f"model.{k}_proj.weight"] for k in ("state", "action_in", "action_out")}
    prefix = "model.vlm_with_expert.lm_expert.layers."
    output["expert_key_shapes"] = [model[f"{prefix}{i}.self_attn.k_proj.weight"] for i in range(16)]
    output["normalizer_widths"] = [
        ledgers["pre"][name + ".mean"][0] for name in ("observation.state", "action")
    ]
    pre, post = ledgers["pre"], ledgers["post"]
    diffs = {
        k: [pre.get(k), post.get(k)] for k in sorted(pre.keys() | post.keys()) if pre.get(k) != post.get(k)
    }
    # The exported preprocessor broadcasts the scalar image sample count. The postprocessor does not.
    expected = {f"observation.images.camera{i}.count": [[1, 1, 1], [1]] for i in (1, 2, 3)}
    if diffs != expected:
        raise ValueError("unexpected mismatch between pre/post statistic schemas")
    output["statistic_shape_differences"] = diffs
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--rea", default="rea")
    args = p.parse_args()
    print(json.dumps(run(args.root, args.rea), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()

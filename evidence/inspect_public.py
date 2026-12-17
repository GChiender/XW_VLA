"""Recheck public declarations only. Never request the bodies of weight shards."""

import argparse
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen


QWEN = "https://huggingface.co/Qwen/Qwen3-8B/resolve/b968826d9c46dd6066d109eabc6255188de91218/"
PI05 = "https://storage.googleapis.com/openpi-assets/checkpoints/pi05_base/params/_METADATA?generation=1757354310086139"


def fetch_small(url):
    with urlopen(url, timeout=40) as response:
        data = response.read(65537)
        if len(data) > 65536:
            raise ValueError("Unexpectedly large metadata")
        return data


def prefix(url, length):
    span = f"bytes=0-{length - 1}"
    with urlopen(Request(url, headers={"Range": span}), timeout=40) as response:
        extent, _, size = response.headers.get("Content-Range", "").partition("/")
        if response.status != 206 or extent != span.replace("=", " ") or not (length <= int(size) <= 2**32):
            raise ValueError(f"Expected a bounded HTTP range for {url}")
        data = response.read(length + 1)
        if len(data) != length:
            raise ValueError("Wrong number of bytes returned")
        return data, int(size)


def inspect(rea, command, path, *options):
    args = [rea, command, path, *options, "--no-retain", "--json", "--detail", "complete"]
    return json.loads(subprocess.check_output(args, timeout=30))["normalized_result"]


def qwen(rea, work):
    raw = fetch_small(QWEN + "config.json")
    config = json.loads(raw)
    headers, shapes = [], {}
    for i in range(1, 6):
        name = f"model-{i:05d}-of-00005.safetensors"
        n, size = prefix(QWEN + name, 8)
        length = int.from_bytes(n, "little") + 8
        if not 8 < length <= 65536:
            raise ValueError("Unexpected safetensors header length")
        header, size2 = prefix(QWEN + name, length)
        if size != size2 or header[:8] != n:
            raise ValueError("Inconsistent shard identity")
        # REA checks tensor extents against file length. Only the original header
        # is populated. The remaining extent is a sparse hole, never inspected.
        path = work / name
        with path.open("wb") as stream:
            stream.write(header)
            stream.truncate(size)
        result = inspect(rea, "inspect-model-artifact", path, "--hash", "header")
        path.unlink()
        info = result["artifact"]
        digest = sha256(header).hexdigest()
        if info["header_sha256"] != digest or info["bytes_read"] != length or info["read_scope"] != "header":
            raise ValueError("REA read scope or header hash mismatch")
        declarations = json.loads(header[8:])
        declarations.pop("__metadata__", None)
        for item in result["tensors"]:
            key = item["name"]
            shape = list(map(int, item["shape"]))
            src = declarations.pop(key)
            if (
                key in shapes
                or shape != src["shape"]
                or item["type"] != src["dtype"]
                or item["type"] != "BF16"
            ):
                raise ValueError(f"Inconsistent tensor {key}")
            shapes[key] = shape
        if declarations:
            raise ValueError("Incomplete tensor inventory")
        headers.append(
            dict(
                file=name,
                remote_bytes=size,
                header_bytes=length,
                header_sha256=digest,
                tensor_count=len(result["tensors"]),
            )
        )
    width = config["hidden_size"]
    for layer in range(config["num_hidden_layers"]):
        for proj in "qkv":
            heads = config["num_attention_heads" if proj == "q" else "num_key_value_heads"]
            key = f"model.layers.{layer}.self_attn.{proj}_proj.weight"
            if shapes[key] != [heads * config["head_dim"], width]:
                raise ValueError(f"Projection does not match config: {key}")
    fields = ("num_hidden_layers", "hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim")
    return dict(
        source=QWEN,
        config_sha256=sha256(raw).hexdigest(),
        config={k: config[k] for k in fields},
        headers=headers,
        bf16_tensors=len(shapes),
        declared_elements=sum(map(prod, shapes.values())),
        layer_0={k: v for k, v in shapes.items() if k.startswith("model.layers.0.self_attn.")},
    )


def pi05(rea, work):
    raw = fetch_small(PI05)
    path = work / "_METADATA"
    path.write_bytes(raw)
    result = inspect(rea, "inspect-file-strings", path, "--encodings", "utf-8")
    digest = sha256(raw).hexdigest()
    if result["artifact"]["sha256"] != digest:
        raise ValueError("Orbax metadata hash mismatch")
    # REA's string preview is truncated. Parse the original JSON, never the preview.
    arrays = {}
    for item in json.loads(raw)["tree_metadata"].values():
        key = "/".join(part["key"] for part in item["key_metadata"])
        arrays[key] = item["value_metadata"]["write_shape"]
    selected = {
        key: value
        for key, value in arrays.items()
        if key.endswith("/kernel") and key.startswith(("params/action_", "params/time_mlp_"))
    }
    return dict(source=PI05, bytes=len(raw), sha256=digest, arrays=len(arrays), write_shapes=selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rea", default="rea", help="path to the REA CLI")
    binary = parser.parse_args().rea
    version = subprocess.check_output([binary, "--version"], text=True, timeout=15).strip()
    with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
        report = {"rea": version, "qwen3_8b": qwen(binary, Path(tmp)), "pi05_base": pi05(binary, Path(tmp))}
    print(json.dumps(report, indent=2))

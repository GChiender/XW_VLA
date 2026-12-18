"""Inspect two local artifacts on CPU. Never execute a model or load an unpinned pickle.

Use --benchmark to contrast separate inventory/projection queries with one CLI
read per file. This is a comparison of two client invocation patterns only.
"""

import argparse
import hashlib
import json
import platform
import subprocess
import threading
import time
import zipfile
from pathlib import Path

import torch

from evidence.inspect_public import inspect
from evidence.smol_header import audit
from pi1.train import load

WEIGHTS_SHA = "8cb98fe61ee28ffc9ef580a539a79492738087948ab31789518a8bc034bfa566"
WEIGHTS = Path("runs/gqa/model.pt")
DEMO = Path("runs/vla4090/towel/demos.safetensors")


def check_rows(tensors):
    state, target = tensors["state"], tensors["target"]
    valid, attached, pos = tensors["valid"], tensors["attached"], tensors["positions"]
    if state.ndim != 3 or state.shape[2] != 8 or state.dtype != torch.float32:
        raise ValueError("invalid state")
    b, t, _ = state.shape
    if (
        not b
        or t < 2
        or valid.shape != (b, t)
        or valid.dtype != torch.bool
        or valid[:, -1].any()
        or not valid[:, :-1].all()
    ):
        raise ValueError("invalid per-episode mask")
    if (
        target.shape != state.shape
        or target.dtype != state.dtype
        or target[:, -1].any()
        or not torch.isfinite(state).all()
        or not torch.equal(target[:, :-1], state[:, 1:])
    ):
        raise ValueError("target must be next state without cross-episode labels")
    closed = state[:, :, 3::4]
    if (
        attached.shape != (b, t, 2)
        or attached.dtype != torch.bool
        or ((closed != 0) & (closed != 1)).any()
        or (attached & (closed == 0)).any()
    ):
        raise ValueError("inconsistent grip")
    if (
        pos.ndim != 5
        or pos.shape[:2] != (b, t)
        or pos.shape[2] != pos.shape[3]
        or pos.shape[-1] != 3
        or pos.shape[2] < 3
        or pos.dtype != torch.float32
        or not torch.isfinite(pos).all()
    ):
        raise ValueError("invalid geometry")
    return int(valid.sum())


def model_facts(path, result):
    # load() uses weights_only=True, called only after pinning the file digest.
    policy, step = load(path)
    native = policy.state_dict()
    expected = {"model." + k: list(t.shape) for k, t in native.items()}
    got = {r["name"]: list(map(int, r["shape"])) for r in result["tensors"]}
    with zipfile.ZipFile(path) as z:
        if (
            result["format"] != "pytorch-zip"
            or result["artifact"]["header_sha256"] != hashlib.sha256(z.read("model/data.pkl")).hexdigest()
        ):
            raise ValueError("model pickle header mismatch")
        for s in result["pytorch"]["storages"]:
            if s["validation"] != "consistent" or s["record_bytes"] != z.getinfo(s["record"]).file_size:
                raise ValueError("model storage mismatch")
    if len(got) != len(result["tensors"]) or got != expected:
        raise ValueError("incomplete model inventory")
    for r in result["tensors"]:
        x = native[r["name"].removeprefix("model.")]
        if (
            r["type"] != str(x.dtype).removeprefix("torch.")
            or int(r["parameter_count"]) != x.numel()
            or r["byte_length"] != x.nbytes
            or r["storage_validation"] != "consistent"
        ):
            raise ValueError("unexpected model dtype or extent")
    return dict(
        step=step,
        parameters=sum(x.numel() for x in policy.parameters()),
        buffers=sum(x.numel() for x in policy.buffers()),
        projections={
            k: v
            for k, v in got.items()
            if k.startswith("model.generator.") and k.endswith(("_in.weight", "_out.weight"))
        },
    )


def demo_facts(path, result, digest):
    from safetensors.torch import load_file

    index = json.loads(path.with_name("index.json").read_text())
    if not index["complete"] or digest != index["sha256"]:
        raise ValueError("unsealed or modified demonstrations")
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if not 0 < size <= 1024**2:
            raise ValueError("unexpected header size")
        f.seek(0)
        shapes = audit(f.read(8 + size), result)
    loaded = load_file(path, device="cpu")
    if shapes != {k: list(x.shape) for k, x in loaded.items()}:
        raise ValueError("native shape mismatch")
    rows = check_rows(loaded)
    b, t, _ = shapes["state"]
    if (
        len(index["episodes"]) != b
        or index["target_rows"] != rows
        or any(e["index"] != i or e["frames"] != t for i, e in enumerate(index["episodes"]))
    ):
        raise ValueError("episode index mismatch")
    return dict(shapes=shapes, valid_targets=rows, episodes=b, frames_per_episode=t)


def examine(path, rea, repeat):
    s = path.stat()
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if path == WEIGHTS and digest != WEIGHTS_SHA:
        raise ValueError("unrecognized local checkpoint")

    def read():
        return inspect(rea, "inspect-model-artifact", path, "--hash", "header")

    start = time.perf_counter()
    inventory = read()
    details = read() if repeat else inventory
    cli_ms = (time.perf_counter() - start) * 1000
    if repeat and inventory != details:
        raise ValueError("inconsistent repeated REA facts")
    artifact = inventory["artifact"]
    if (
        artifact["file_size"] != s.st_size
        or artifact["read_scope"] != "header"
        or inventory["coverage"]["header"] != "complete"
        or inventory["coverage"]["tensor_ranges"] != "complete"
        or inventory["coverage"]["storage_sizes"] != "complete"
        or inventory["coverage"]["tensor_data"] != "not-interpreted"
        or sum(int(r["parameter_count"]) for r in inventory["tensors"])
        != int(inventory["totals"]["parameter_count"])
    ):
        raise ValueError("incomplete or inconsistent declarations")
    facts = model_facts(path, details) if path == WEIGHTS else demo_facts(path, details, digest)
    end = path.stat()
    if (s.st_dev, s.st_ino, s.st_size, s.st_ctime_ns) != (
        end.st_dev,
        end.st_ino,
        end.st_size,
        end.st_ctime_ns,
    ):
        raise ValueError("input changed during inspection")
    return dict(
        file=path.name,
        sha256=digest,
        format=inventory["format"],
        file_bytes=s.st_size,
        header_sha256=artifact["header_sha256"],
        rea_bytes_per_call=artifact["bytes_read"],
        tensors=len(inventory["tensors"]),
        coverage=inventory["coverage"],
        totals=inventory["totals"],
        **facts,
    ), cli_ms


def compare(demo, rea, benchmark):
    import resource
    import psutil

    version = subprocess.check_output([rea, "--version"], text=True, timeout=10).strip()
    if version != "7.2.0":
        raise ValueError("use rea 7.2.0")
    proc = psutil.Process()

    def cpu():
        kids = resource.getrusage(resource.RUSAGE_CHILDREN)
        return time.process_time() + kids.ru_utime + kids.ru_stime

    report = dict(
        rea=version,
        system=platform.system(),
        machine=platform.machine(),
        torch=str(torch.__version__),
        command="inspect-model-artifact --hash header --no-retain --json --detail complete",
        scope="Fresh CLI per read; same Python host; OS caches uncontrolled. Includes digest, CLI, native checks. "
        "No timed imports of torch, version check or report write. Sampled RSS sum includes shared pages per process and can miss short peaks.",
        runs=[],
    )
    for repeat in [True, False, False, True] if benchmark else [False]:
        peak = 0
        done = threading.Event()

        def sample():
            nonlocal peak
            while True:
                try:
                    peak = max(peak, sum(p.memory_info().rss for p in [proc, *proc.children(recursive=True)]))
                except psutil.NoSuchProcess:
                    pass
                if done.wait(0.02):
                    return

        start = time.perf_counter()
        cpu_start = cpu()
        worker = threading.Thread(target=sample)
        worker.start()
        try:
            model, t1 = examine(WEIGHTS, rea, repeat)
            data, t2 = examine(demo, rea, repeat)
        finally:
            done.set()
            worker.join()
        facts = dict(model=model, demos=data)
        if report.setdefault("facts", facts) != facts:
            raise ValueError("investigation changed")
        report["runs"].append(
            dict(
                calls_per_file=2 if repeat else 1,
                wall_s=time.perf_counter() - start,
                cpu_s=cpu() - cpu_start,
                peak_rss_sum_bytes=peak,
                cli_including_decode_ms=[t1, t2],
            )
        )
    return report


def write_report(path, report):
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with path.open("x") as stream:
        stream.write(payload)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", type=Path, default=DEMO)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rea", default="rea")
    ap.add_argument("--benchmark", action="store_true")
    opts = ap.parse_args()
    report = compare(opts.demo, opts.rea, opts.benchmark)
    write_report(opts.out, report)
    print(opts.out, "verified", report["facts"]["demos"]["valid_targets"], "targets")

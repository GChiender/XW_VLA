"""Frozen 4090 OpenArm replay. Requires torch, tokenizers, safetensors, PyAV and PyArrow."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import statistics
from time import perf_counter

import torch
from torch.nn import functional as F

from evidence import openarm_smol as cpu
from pi1.openarm import STATE, read_recording
from pi1.smol4090 import Smol4090, resize_rgb


REFERENCE = Path(__file__).resolve().parents[1] / "runs/multiview/smol.json"
REFERENCE_SHA256 = "ebe1b85df94dd83bb3385a53586fa73eeac425d59f7968ad0c9b65a4f440ccab"
CAMERAS = tuple("observation.images." + role for role in ("right_wrist_cam", "wrist_cam", "body_cam"))


@dataclass
class Bundle:
    policy: Smol4090
    tokenizer: object
    stats: dict


def load_bundle(root, device="cuda:0"):
    """Load local pinned weights and tokenizer. Never falls back to CPU or downloads."""
    from safetensors.torch import load_file
    from tokenizers import Tokenizer

    path = cpu.source_root(Path(root).expanduser(), "policy", False)
    stats = load_file(path / "policy_preprocessor_step_5_normalizer_processor.safetensors")
    post = load_file(path / "policy_postprocessor_step_0_unnormalizer_processor.safetensors")
    for k in ("action.std", "action.mean"):
        if not torch.equal(post[k], stats[k]):
            raise ValueError("incompatible action statistics")
    tokenizer = Tokenizer.from_file(str(path / "tokenizer/tokenizer.json"))
    tokenizer.enable_truncation(max_length=48, direction="left")
    tokenizer.enable_padding(length=48, direction="right", pad_id=2, pad_token="<|im_end|>")
    model = Smol4090(load_file(path / "model.safetensors"), device)
    return Bundle(model, tokenizer, stats)


def prepare(bundle, images, state, task, row, modes):
    """CPU preprocessing matches the camera order and right-padded text of LeRobot 0.7.1."""
    if not modes or len(modes) != len(set(modes)) or not set(modes) <= set(cpu.MODES):
        raise ValueError("invalid interventions")
    if not isinstance(row, int) or row < 0 or not isinstance(task, str) or not task.strip():
        raise ValueError("expected a nonempty task and a global frame number")
    if (
        state.device.type != "cpu"
        or state.dtype != torch.float32
        or state.shape != (16,)
        or not torch.isfinite(state).all()
    ):
        raise ValueError("expected finite float32 CPU state of length 16")
    if set(images) != set(CAMERAS):
        raise ValueError("expected exactly the three OpenArm RGB cameras")
    views = []
    for key in CAMERAS:
        tensor = images[key]
        if (
            tensor.device.type != "cpu"
            or tensor.dtype != torch.float32
            or tensor.ndim != 4
            or tensor.shape[:2] != (1, 3)
            or not tensor.numel()
            or not ((tensor >= 0) & (tensor <= 1)).all()
        ):
            raise ValueError("expected [1,3,H,W] float32 CPU RGB in [0,1]")
        views.append(resize_rgb(tensor))
    prompt = task if task.endswith("\n") else task + "\n"
    text = bundle.tokenizer.encode(prompt)
    empty = bundle.tokenizer.encode("\n")
    if len(text.ids) != 48 or len(empty.ids) != 48 or text.ids == empty.ids:
        raise ValueError("unexpected tokenizer behavior")
    toks = [empty if m == "empty_prompt" else text for m in modes]
    stats = bundle.stats
    z = (state - stats[STATE + ".mean"]) / (stats[STATE + ".std"] + 1e-8)
    padded = F.pad(z, (0, 16)).repeat(len(modes), 1)
    if "mean_state" in modes:
        padded[modes.index("mean_state")] = 0
    visible = [[m not in ("no_images", "no_" + role) for role in cpu.ROLES] for m in modes]
    rng = torch.Generator(device="cpu").manual_seed(cpu.NOISE_SEED + row)
    noise = torch.randn(1, 50, 32, generator=rng).repeat(len(modes), 1, 1)
    return (
        torch.cat(views),
        torch.tensor(visible),
        torch.tensor([t.ids for t in toks]),
        torch.tensor([t.attention_mask for t in toks], dtype=torch.bool),
        padded,
        noise,
    )


@torch.inference_mode()
def infer_rgb(bundle, images, state, task, row, modes=("normal",)):
    """Return CPU [conditions,50,16] unnormalized commands and synchronized model-only milliseconds."""
    device = bundle.policy.device
    inputs = tuple(t.to(device) for t in prepare(bundle, images, state, task, row, modes))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    result = bundle.policy(*inputs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = 1000 * (perf_counter() - start)
    if result.shape != (len(modes), 50, 32) or result.device != inputs[0].device:
        raise ValueError("bad policy output shape or device")
    scale = bundle.stats
    chunk = result[:, :, :16].cpu() * scale["action.std"] + scale["action.mean"]
    if not torch.isfinite(chunk).all():
        raise ValueError("nonfinite action")
    return chunk, elapsed


def reference_report():
    content = REFERENCE.read_bytes()
    if sha256(content).hexdigest() != REFERENCE_SHA256:
        raise ValueError("changed CPU baseline")
    report = json.loads(content)
    protocol = report["protocol"]
    if (
        protocol["noise_base"] != cpu.NOISE_SEED
        or protocol["step"] != cpu.LEAD
        or tuple(protocol["modes"]) != cpu.MODES
        or protocol["revisions"] != {k: v["revision"] for k, v in cpu.SOURCES.items()}
        or protocol["reference_revision"] != cpu.DATA["handover"]["revision"]
    ):
        raise ValueError("model, split or sampling protocol no longer matches the CPU report")
    return report


def timings(samples):
    p = torch.tensor(samples, dtype=torch.float64)
    if not len(samples) or not p.isfinite().all() or (p <= 0).any():
        raise ValueError("missing or invalid latency samples")
    return dict(
        n=len(samples),
        mean_ms=float(p.mean()),
        p50_ms=float(p.quantile(0.5)),
        p95_ms=float(p.quantile(0.95)),
        max_ms=float(p.max()),
    )


def aggregate(episodes, reference):
    """Compare recorded per-query *errors*, since the CPU report has no raw action arrays."""
    means = {}
    for mode in cpu.MODES:
        actual, original, gaps = [], [], []
        for entry in episodes:
            ref = reference["episodes"][entry["index"] - 10]
            if entry["index"] != ref["index"] or entry["frames"] != ref["frames"]:
                raise ValueError("GPU and CPU query schedules differ")
            a = entry["errors"][mode]
            b = ref["errors"][mode]
            actual.append(a["mean"])
            original.append(b["mean"])
            gaps.extend(abs(x - y) for x, y in zip(a["per_query"], b["per_query"], strict=True))
        means[mode] = dict(
            gpu=statistics.fmean(actual),
            reference_cpu=statistics.fmean(original),
            max_abs_query_error_delta=max(gaps),
            mean_abs_query_error_delta=statistics.fmean(gaps),
        )
    return means


def replay(root, first, stop, out):
    import av
    import pyarrow
    import safetensors
    import tokenizers

    if not 10 <= first < stop <= 50:
        raise ValueError("expected an episode range within [10,50)")
    if out.exists():
        raise FileExistsError(f"choose a fresh report path: {out}")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")
    name = torch.cuda.get_device_name(device)
    if "RTX 4090" not in name:
        raise ValueError("this benchmark targets RTX 4090 at cuda:0")
    recorded = reference_report()
    protocol = recorded["protocol"]
    print("Validating pinned RGB, dataset overlap and weights...", flush=True)
    ref = read_recording(cpu.verified_root(root, "handover", False), "handover")
    folder = cpu.source_root(root, "extra", False)
    full = read_recording(folder, "handover")
    scale = ref.rows["action"].amax(0) - ref.rows["action"].amin(0)
    if (
        cpu.overlap(ref, full) != protocol["source_check"]
        or full.report["rgb_sha256"] != protocol["extra_recording"]["rgb_sha256"]
        or scale.tolist() != protocol["action_span"]
    ):
        raise ValueError("source rows, decoded RGB checks or scale changed")
    bundle = load_bundle(root, device)
    for key in (STATE, "action"):
        values = ref.rows[key]
        for label, value in (("mean", values.mean(0)), ("std", values.std(0, correction=0))):
            torch.testing.assert_close(bundle.stats[key + "." + label], value, atol=1e-5, rtol=1e-5)
        if bundle.stats[key + ".count"].item() != len(values):
            raise ValueError("wrong training statistics")
    schedule = cpu.windows(full, first, stop)
    images = cpu.original_rgb(folder, full, schedule)
    report = dict(
        protocol=dict(
            device=name,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            av=av.__version__,
            pyarrow=pyarrow.__version__,
            tokenizers=tokenizers.__version__,
            safetensors=safetensors.__version__,
            tf32=False,
            dtype="float32",
            model_parameters=protocol["model_parameters"],
            noise_base=cpu.NOISE_SEED,
            step=cpu.LEAD,
            modes=cpu.MODES,
            action_span=scale.tolist(),
            task=full.report["task"],
            cameras=CAMERAS,
            revisions=protocol["revisions"],
            reference_revision=protocol["reference_revision"],
            cpu_report_sha256=REFERENCE_SHA256,
            decoded_rgb_sha256=full.report["rgb_sha256"],
            source_check=protocol["source_check"],
            timing="Synchronized forward only. Three images shared across 7 conditions. Excludes I/O, CPU preprocessing and transfers.",
            first=first,
            stop=stop,
            expected_queries=len(schedule),
        ),
        episodes=[],
        complete=False,
    )
    all_ms = []
    for episode in range(first, stop):
        selected = [r for r in schedule if r[0] == episode]
        chunks, durations = [], []
        for _, row, offset in selected:
            frame, rgb = next(images)
            if frame != row:
                raise ValueError("unexpected RGB frame")
            obs = (rgb, full.rows[STATE][row], full.report["task"], row)
            if not all_ms:
                # Exclude the cold run, standalone timings and same-implementation CPU control.
                print(f"Warmup and direct CPU comparison at row {row}...", flush=True)
                warm, cold = infer_rgb(bundle, *obs, cpu.MODES)
                cpu_chunk, cpu_ms = infer_rgb(load_bundle(root, "cpu"), *obs, cpu.MODES)
                diff = (warm - cpu_chunk).abs()
                report["anchor"] = dict(
                    row=row,
                    max_abs_action_delta=float(diff.max()),
                    mean_abs_action_delta=float(diff.mean()),
                    cpu_ms=cpu_ms,
                    cold_gpu_ms=cold,
                )
                infer_rgb(bundle, *obs)
                single = [infer_rgb(bundle, *obs) for _ in range(10)]
                report["standalone"] = dict(
                    row=row,
                    normal_only=timings([ms for _, ms in single]),
                    max_abs_vs_batched=float((single[0][0][0] - warm[0]).abs().max()),
                    repeat_max_abs=max(float((y - single[0][0]).abs().max()) for y, _ in single),
                )
                torch.cuda.reset_peak_memory_stats(device)
            chunk, ms = infer_rgb(bundle, *obs, cpu.MODES)
            chunks.append(chunk)
            durations.append(ms)
            all_ms.append(ms)
        y = torch.stack(chunks)
        targets = full.rows["action"][[row + cpu.LEAD for _, row, _ in selected]]
        pred = {label: y[:, i, cpu.LEAD] for i, label in enumerate(cpu.MODES)}
        scores = cpu.summarize([episode] * len(selected), pred, targets, scale)
        report["episodes"].append(
            dict(
                index=episode,
                frames=[r[2] for r in selected],
                rows=[r[1] for r in selected],
                errors=scores,
                chunk_sha256=sha256(y.numpy().tobytes()).hexdigest(),
                model_ms=durations,
                normal_at_lead=pred["normal"].tolist(),
            )
        )
        print(f"episode {episode}, {len(all_ms)}/{len(schedule)} queries", flush=True)
        cpu.write_report(out, report)
    if len(all_ms) != len(schedule):
        raise ValueError("incomplete replay")
    report.update(
        complete=True,
        queries=len(all_ms),
        means=aggregate(report["episodes"], recorded),
        batched=timings(all_ms),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
    )
    cpu.write_report(out, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("protocol", "episodes")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first", type=int, default=10)
    parser.add_argument("--stop", type=int, default=50)
    args = parser.parse_args()
    replay(args.root.expanduser(), args.first, args.stop, args.out)

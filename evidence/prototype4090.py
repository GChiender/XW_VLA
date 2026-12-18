"""Paired CPU/CUDA evaluation of the local 3200-step miniature policy, never a robot."""

from hashlib import sha256
from pathlib import Path
import argparse
import json
import time

import torch
from pi1 import data
from pi1.evaluate import rollout
from pi1.train import load


class HostScene:
    """Run the existing CPU scene and RNG unmodified. Transfer only the inference request."""

    def __init__(self, policy):
        self.policy = policy

    def predict(self, obs, **kwargs):
        cfg = self.policy.cfg
        noise = torch.randn(len(obs["state"]), cfg.horizon, cfg.action_dim)
        inputs = {k: v.cuda() for k, v in obs.items()}
        opts = {k: v.cuda() if torch.is_tensor(v) else v for k, v in kwargs.items()}
        out = self.policy.predict(inputs, noise=noise.cuda(), **opts)
        return {k: out[k].cpu() for k in ("actions", "task", "motion")}


def metrics(out, labels):
    a = out["actions"].cpu()
    if not torch.isfinite(a).all() or a.shape != labels.shape:
        raise ValueError("invalid action chunk")
    return float((a - labels).square().mean())


@torch.inference_mode()
def run(seed, n, cpu, gpu):
    torch.manual_seed(seed)
    batch = data.batch(n, clean=True)
    obs, labels = batch["obs"], batch["actions"]
    noise = torch.randn_like(labels)
    inputs = {k: v.cuda() for k, v in obs.items()}
    z = noise.cuda()
    results = {}
    for mode, changes in (
        ("full", {}),
        ("zero_rgb", {"images": torch.zeros_like(obs["images"])}),
        ("flip_goal", {"goal": 1 - obs["goal"]}),
    ):
        x = {**obs, **changes}
        x_gpu = {**inputs, **{k: v.cuda() for k, v in changes.items()}}
        ref = cpu.predict(x, q=0.5, noise=noise)
        candidate = gpu.predict(x_gpu, q=0.5, noise=z)
        a = candidate["actions"].cpu()
        item = dict(
            cpu_mse=metrics(ref, labels),
            cuda_mse=metrics(candidate, labels),
            max_abs=float((a - ref["actions"]).abs().max()),
            changed_task=int((ref["task"] != candidate["task"].cpu()).sum()),
            changed_motion=int((ref["motion"] != candidate["motion"].cpu()).sum()),
        )
        if mode == "flip_goal":
            targets = data.goal_xy(batch["points"][:, [0, 2]], x["goal"], x["memory"])
            item["cuda_mse_swapped_target"] = float(
                (a - ((targets - x["state"]) / 2)[:, None]).square().mean()
            )
        if mode == "full":
            joint = gpu.predict(x_gpu, q=0.5, noise=z, video_frames=2)
            if not torch.isfinite(joint["video"]).all():
                raise ValueError("invalid future")
            item["with_video_max_abs"] = float((a - joint["actions"].cpu()).abs().max())
        results[mode] = item
    for mode, blank in (("full", False), ("zero_rgb", True)):
        for label, policy in (("cpu", cpu), ("cuda", HostScene(gpu))):
            torch.manual_seed(seed + 1)
            stats, _ = rollout(policy, n, 0.5, blank=blank, include_outcomes=True)
            results[mode][label + "_rollout"] = stats
    return results


@torch.inference_mode()
def latency(gpu, n):
    torch.manual_seed(817391)
    batch = data.batch(n, clean=True)
    inputs = {k: v.cuda() for k, v in batch["obs"].items()}
    z = torch.randn_like(batch["actions"]).cuda()
    times = []
    for i in range(35):
        torch.cuda.synchronize()
        start = time.perf_counter()
        y = gpu.predict(inputs, noise=z)
        torch.cuda.synchronize()
        if i >= 5:
            times.append((time.perf_counter() - start) * 1e3)
    metrics(y, batch["actions"])
    p = torch.tensor(times).quantile(torch.tensor([0.5, 0.95])).tolist()
    return dict(batch=n, warmup=5, p50_ms=p[0], p95_ms=p[1], samples_ms=times)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("runs/vla4090/prototype.json"))
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError("choose a new report path")
    torch.set_num_threads(3)
    torch.cuda.init()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ckpt = Path("runs/gqa/model.pt")
    cpu, step = load(ckpt)
    gpu, _ = load(ckpt, "cuda:0")
    torch.cuda.reset_peak_memory_stats()
    report = dict(
        step=step,
        sha256=sha256(ckpt.read_bytes()).hexdigest(),
        gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        dtype="float32",
        n=256,
        noise="same host samples",
        q=0.5,
        seeds={seed: run(seed, 256, cpu, gpu) for seed in (261216, 409017)},
        latency=[latency(gpu, n) for n in (1, 32)],
    )
    report["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    ref = json.loads((ckpt.parent / "evaluation.json").read_text())
    for mode, key in [("full", "policy"), ("zero_rgb", "blind")]:
        stats = report["seeds"][261216][mode]["cpu_rollout"]
        if any(stats[k] != v for k, v in ref[key].items()):
            raise ValueError("CPU rollout drift")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as sink:
        json.dump(report, sink, indent=2, allow_nan=False)
    print(args.out, report["gpu"], report["peak_allocated_mib"])


if __name__ == "__main__":
    main()

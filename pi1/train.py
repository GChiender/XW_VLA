"""Train the codec, freeze it, then train backbone and experts together."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from . import data
from .model import Policy, Config


def save(folder, model, step):
    path = folder / "model.pt"
    torch.save(dict(config=asdict(model.cfg), step=step, model=model.state_dict()), path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


def load(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    cfg.setdefault("kv_heads", cfg["heads"])  # First prototype used full multi-head attention.
    model = Policy(Config(**cfg))
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), checkpoint["step"]


@torch.no_grad()
def validation(model, device, q, size=128):
    with torch.random.fork_rng(devices=[] if device == "cpu" else None):
        torch.manual_seed(14521)
        b = data.batch(size, device, clean=True)
        out = model.predict(b["obs"], q=q)
        return dict(
            action_mse=F.mse_loss(out["actions"], b["actions"]).item(),
            point_mse=F.mse_loss(out["points"], b["points"]).item(),
            task_acc=(out["task"] == b["task"]).float().mean().item(),
            motion_acc=(out["motion"] == b["motion"]).float().mean().item(),
        )


def fit(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = args.device
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    model = Policy(Config(kv_heads=args.kv_heads)).to(device)
    stream = (folder / "training.jsonl").open("w")

    def record(**event):
        event.update(seconds=round(time.monotonic() - start, 3))
        line = json.dumps(event, ensure_ascii=False, allow_nan=False)
        print(line, flush=True)
        print(line, file=stream, flush=True)

    record(
        args=vars(args),
        config=asdict(model.cfg),
        torch=torch.__version__,
        parameters=sum(p.numel() for p in model.parameters()),
    )
    model.codec.train().requires_grad_(True)
    optimizer = torch.optim.AdamW(model.codec.parameters(), lr=0.004)
    for _ in range(args.codec_steps):
        frames = data.batch(args.batch, device)["future"]
        optimizer.zero_grad(set_to_none=True)
        model.codec.loss(frames).backward()
        optimizer.step()
    model.codec.zero_grad(set_to_none=True)
    model.codec.freeze()
    frames = data.batch(128, device)["future"]
    mse = F.mse_loss(model.codec.decode(model.codec.encode(frames)), frames)
    record(step=0, codec_mse=mse.item(), val=validation(model, device, args.val_q))

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    for step in range(1, args.steps + 1):
        lr = args.lr * min(step / 50, 1) * (0.6 + 0.4 * math.cos(math.pi * step / args.steps))
        optimizer.param_groups[0]["lr"] = lr
        sample = data.batch(args.batch, device)
        optimizer.zero_grad(set_to_none=True)
        parts = model.losses(sample)
        weights = dict(ground=10, delta=2, video=0.3, td=0.3, discrete=0.5)
        total = sum(weights.get(k, 1) * v for k, v in parts.items())
        total.backward()
        for module in (model.backbone, model.generator, model.critic):
            torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 200 == 0 or step == args.steps:
            record(
                step=step,
                val=validation(model, device, args.val_q),
                train={k: v.item() for k, v in parts.items()},
            )
            save(folder, model, step)
    stream.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--out", default="runs/local")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--codec-steps", type=int, default=600)
    parser.add_argument("--kv-heads", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--val-q", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 <= args.val_q <= 1:
        parser.error("val-q must be in [0,1]")
    if min(args.threads, args.steps, args.batch, args.codec_steps) < 1 or args.lr <= 0:
        parser.error("training counts and learning rate must be positive")
    fit(args)

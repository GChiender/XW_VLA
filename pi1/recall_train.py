"""Paired from-scratch CPU runs. Does not train or load the existing policy."""

import argparse
import json
import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F

from .recall import VisualMemory
from .recall_data import train_batch


def loss(model, batch, weight):
    frames, targets, motion, visible = batch
    logits, pred = model(frames)
    # For prior=0 only WRITE yields a one. For prior=1 only ERASE yields a zero.
    _keep, write, erase = logits.softmax(-1).unbind(-1)
    probs = torch.stack((write, 1 - erase), dim=-1)
    memory = F.binary_cross_entropy(probs, targets)
    move = ((pred - motion).abs().mean(-1) * visible).sum() / visible.sum().clamp_min(1)
    return memory + weight * move, memory.item(), move.item()


def train(out, seed, weight, steps, batch_size, vertical_range):
    torch.manual_seed(seed)
    model = VisualMemory()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    rng = torch.Generator().manual_seed(seed + 1000)
    digest = hashlib.sha256()
    initial = hashlib.sha256(b"".join(x.detach().numpy().tobytes() for x in model.parameters()))
    log = []
    for step in range(1, steps + 1):
        batch = train_batch(batch_size, rng, vertical_range)
        if step == 1 or step % 100 == 0 or step == steps:
            for tensor in batch:
                digest.update(tensor.numpy().tobytes())
        total, bce, l1 = loss(model, batch, weight)
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == steps:
            log.append(dict(step=step, memory_bce=bce, motion_l1=l1))
    info = dict(
        seed=seed,
        aux_weight=weight,
        steps=steps,
        batch_size=batch_size,
        torch=str(torch.__version__),
        sampled_batches_sha256=digest.hexdigest(),
        initial_sha256=initial.hexdigest(),
        parameters=sum(p.numel() for p in model.parameters()),
    )
    info["vertical_range"] = vertical_range
    torch.save(dict(config=info, state=model.state_dict()), out.with_suffix(".pt"))
    out.with_suffix(".json").write_text(json.dumps(dict(**info, log=log), indent=2, allow_nan=False) + "\n")
    print(out, log[-1], flush=True)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--vertical-range", type=float, default=0.65)
    p.add_argument("--seeds", type=int, nargs="+", default=[31, 47, 79])
    args = p.parse_args()
    if min(args.steps, args.batch) < 1 or len(set(args.seeds)) != len(args.seeds):
        p.error("need positive batch and steps and distinct seeds")
    if not 0 < args.vertical_range <= 3:
        p.error("choose a vertical range in (0,3] pixels")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    for seed in args.seeds:
        configs = [
            train(args.out / f"{seed}_{name}", seed, weight, args.steps, args.batch, args.vertical_range)
            for name, weight in (("plain", 0.0), ("motion", 0.25))
        ]
        for key in ("initial_sha256", "sampled_batches_sha256"):
            if configs[0][key] != configs[1][key]:
                raise RuntimeError("unmatched comparison: " + key)


if __name__ == "__main__":
    main()

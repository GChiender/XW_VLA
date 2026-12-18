"""Recheck archived demonstrations. These training episodes do not test transfer."""

import argparse
from hashlib import sha256
from pathlib import Path
from math import prod
import json
import subprocess

import torch
import numpy as np

from evidence.fold_data import TASK, SOURCES, source, episodes, paired_frames
from evidence.fold_policy import Client
from pi1.fold_arm import FoldArm
from evidence.inspect_public import inspect
from evidence.smol_header import audit


def score(pred, target):
    if pred.shape != target.shape or pred.shape[-1] != 16 or not torch.isfinite(pred - target).all():
        raise ValueError("invalid predicted/reference actions")
    delta = (pred - target).abs().reshape(*pred.shape[:-1], 2, 8)
    arm = FoldArm()
    tip = (arm.forward(pred)[0] - arm.forward(target)[0]).norm(dim=-1)
    return dict(
        tip_mm=tip.mean(-1) * 1000,
        joint_rad=delta[..., :7].mean((-1, -2)),
        width_mm=delta[..., 7].mean(-1) * 1000,
    )


def inspect_model(root):
    folder = source(root, "policy")
    checks = {}
    for name in (
        "model.safetensors",
        "policy_preprocessor_step_3_normalizer_processor.safetensors",
        "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
    ):
        p = folder / name
        result = inspect("rea", "inspect-model-artifact", p, "--hash", "header")
        with p.open("rb") as f:
            n = f.read(8)
            header = n + f.read(int.from_bytes(n, "little"))
        shapes = audit(header, result)
        checks[name] = dict(
            file_sha256=SOURCES["policy"]["files"][name]["sha256"],
            header_sha256=sha256(header).hexdigest(),
            header_bytes=len(header),
            tensors=len(shapes),
            elements=sum(prod(v) for v in shapes.values()),
            coverage=result["coverage"],
            projection={
                k: v
                for k, v in shapes.items()
                if k.startswith("model.action_") or k.endswith(".q01") or k.endswith(".q99")
            },
        )
    return dict(rea=subprocess.check_output(["rea", "--version"], text=True).strip(), artifacts=checks)


def reduce_scores(errors, ids):
    result = {}
    for k, field in errors.items():
        by_episode = [field[ids == n].mean().item() for n in ids.unique()]
        result[k] = dict(per_episode=by_episode, mean=float(np.mean(by_episode)))
    return result


def replay(root, out):
    if out.exists():
        raise FileExistsError(out)
    proof = inspect_model(root)
    folder = source(root, "data")
    rec = episodes(folder)
    indices = [(i, t) for i, (s, _, _) in enumerate(rec) for t in range(0, len(s) - 49, 30)]
    rgb = paired_frames(folder, rec, indices)
    state = torch.stack([rec[i][0][t] for i, t in indices])
    targets = torch.stack([rec[i][1][t : t + 50] for i, t in indices])
    ids = torch.tensor([i for i, _ in indices])
    variant = ["normal", "black", "empty_prompt", "swap"]
    predictions = []
    times = []
    seeds = [1801200 + int(rec[i][2]["dataset_from_index"]) + t for i, t in indices]
    with Client(root) as client:
        for n in range(len(indices)):
            img = rgb[n]
            images = torch.stack([img, torch.zeros_like(img), img, img.flip(0)])
            outp = client.predict(
                state[n].expand(4, 16).numpy(), images.numpy(), [TASK, TASK, "", TASK], [seeds[n]] * 4
            )
            predictions.append(torch.from_numpy(outp["actions"]))
            times.append(float(outp["ms"]))
            if n % 20 == 0:
                print(n, indices[n], times[-1], flush=True)
        peak = int(outp["peak_bytes"])
        meta = client.meta
    predicted = torch.stack(predictions)
    result = dict(
        complete=True,
        scope="training episodes, in-distribution only",
        model=meta,
        inspection=proof,
        query=indices,
        seeds=seeds,
        n=len(indices),
        modes=variant,
        rgb_sha256=sha256(rgb.numpy()).hexdigest(),
        metrics={},
        model_ms=times,
        p50_ms=float(np.median(times[1:])),
        peak_bytes=peak,
    )
    for i, name in enumerate(variant + ["hold"]):
        y = predicted[:, i] if i < len(variant) else state[:, None].expand_as(targets)
        result["metrics"][name] = {
            str(offset): reduce_scores(score(y[:, offset - 1], targets[:, offset - 1]), ids)
            for offset in (1, 15, 25, 50)
        }
    out.mkdir(parents=True, exist_ok=False)
    file = out / "actions.npz"
    np.savez_compressed(
        file,
        prediction=predicted.numpy(),
        state=state.numpy(),
        target=targets.numpy(),
        query=np.array(indices),
    )
    result["sha256"] = sha256(file.read_bytes()).hexdigest()
    (out / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print({k: v["25"]["tip_mm"]["mean"] for k, v in result["metrics"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    replay(args.root, args.out)

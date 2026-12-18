"""Generate an independent small-scale rectangular fold task, offline only."""

import argparse
import json
import time
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import torch
from pi1.cloth4090 import metrics, simulate, DT
from pi1.cloth_view import render, VIEWS
from pi1.sim4090 import commands, initial_camera, miss, plan, sightline

SEEDS = (409017, 409117)
TASK = "Fold the near edge of the towel onto its far edge."


def load_demos(path):
    """Establish the same verified episode ordering for both independent probes."""
    from safetensors.torch import load_file

    meta = json.loads((path / "index.json").read_text())
    file = path / "demos.safetensors"
    n, side = meta["batch_per_seed"], meta["side"]
    if (
        meta["complete"] is not True
        or meta["task"] != TASK
        or tuple(meta["views"]) != VIEWS
        or meta["dt"] != DT
        or meta["seeds"] != list(SEEDS)
        or not 1 <= n <= 100
        or not 96 <= side <= 384
        or side % 2
        or len(meta["episodes"]) != n * len(SEEDS)
        or sha256(file.read_bytes()).hexdigest() != meta["sha256"]
    ):
        raise ValueError("wrong simulation artifacts")
    for i, spec in enumerate(meta["episodes"]):
        if (spec["index"], spec["seed"], spec["scene"], spec["frames"]) != (i, SEEDS[i // n], i % n, 80):
            raise ValueError(f"wrong episode metadata at index {i}")
    data = load_file(str(file))
    image = data["initial_rgb"]
    if image.dtype != torch.uint8 or image.shape != (n * len(SEEDS), side, side, 3):
        raise ValueError("invalid initial camera images")
    return meta, data


def stats(scene):
    p = scene["positions"]
    q = metrics(scene)
    q["far_edge_drift_m"] = (p[:, -1, -1] - p[:, 0, -1]).norm(dim=-1).mean(1)
    q["moved_to_initial_far_edge_m"] = (p[:, -1, 0] - p[:, 0, -1]).norm(dim=-1).mean(1)
    q["both_pinned"] = scene["attached"].all(2).any(1).float()
    q["single_only"] = (scene["attached"].any(1).sum(1) == 1).float()
    if not torch.isfinite(p).all() or scene["attached"][:, -1].any():
        raise ValueError("nonfinite state or missing release")
    return {
        k: dict(mean=v.double().mean().item(), max=v.max().item(), per_episode=v.tolist())
        for k, v in q.items()
    }


def part(s, i, j):
    return {k: s[k][i:j] for k in ("positions", "grippers", "closed")}


def write_video(path, frames):
    """One MP4 per episode, spatially packed cameras, decoded PTS must match simulation time."""
    import av

    tmp = path.with_suffix(".pending.mp4")
    with av.open(str(tmp), mode="w") as output:
        stream = output.add_stream("libx264", rate=round(1 / DT))
        stream.width = frames.shape[2]
        stream.height = frames.shape[1]
        stream.pix_fmt = "yuv420p"
        stream.thread_count = 3
        stream.options = {"crf": "15", "preset": "veryfast"}
        for t, arr in enumerate(frames):
            f = av.VideoFrame.from_ndarray(arr, format="rgb24")
            f.pts = t
            f.time_base = Fraction(1, round(1 / DT))
            for packet in stream.encode(f):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    with av.open(str(tmp)) as video:
        pts = [frame.pts * frame.time_base for frame in video.decode(video=0)]
    if pts != [Fraction(i, round(1 / DT)) for i in range(len(frames))]:
        raise ValueError("decoded video timestamps changed")
    tmp.replace(path)
    return sha256(path.read_bytes()).hexdigest()


def packed(rgb):
    t, v, h, w, c = rgb.shape
    return rgb.permute(0, 2, 1, 3, 4).reshape(t, h, v * w, c).contiguous().cpu().numpy()


@torch.no_grad()
def generate(out, batch=100, side=192):
    import av
    import warp as wp
    from safetensors.torch import load_file, save_file

    if not 1 <= batch <= 100 or not 96 <= side <= 384 or side % 2:
        raise ValueError("batch per seed 1..100, side 96..384 even")
    if out.exists():
        raise FileExistsError("choose a new output directory")
    device = "cuda:0"
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats()
    out.mkdir(parents=True)
    (out / "rgb").mkdir()
    config = dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        warp=wp.__version__,
        av=av.__version__,
        task=TASK,
        dt=DT,
        side=side,
        views=VIEWS,
        seeds=SEEDS,
        batch_per_seed=batch,
        distribution="known rectangle; random xy, yaw, friction, cloth colour, light and gain",
        demo_policy="oracle near adjacent corners; position schedule, no VLA",
        state_format="two ideal point grippers L then R, XYZ metres + closed; target=next state; mask final",
        complete=False,
        groups=[],
        episodes=[],
    )
    start = time.perf_counter()
    tensors = []
    for seed in SEEDS:
        print("start", seed, flush=True)
        args = dict(batch=batch, seed=seed, device=device)
        torch.cuda.synchronize()
        tic = time.perf_counter()
        demo = simulate(**args)
        torch.cuda.synchronize()
        duration = time.perf_counter() - tic
        group = dict(seed=seed, physics_seconds=duration, conditions={"demo": stats(demo)})
        state, target, valid = commands(demo)
        # Replay the exported commands, including both gripper closure bits.
        decoded = torch.cat((state[:, :1], target[:, :-1]), 1).view(batch, -1, 2, 4)
        replay = simulate(
            **args, replay=dict(grippers=decoded[..., :3].contiguous(), closed=decoded[..., 3].bool())
        )
        group["replay_max_abs_m"] = (replay["positions"] - demo["positions"]).abs().max().item()
        if group["replay_max_abs_m"] != 0 or not torch.equal(replay["attached"], demo["attached"]):
            raise ValueError("positions or pin history changed during command replay")
        # Park the jaws well outside the camera before estimating the rectangle.
        init = render(initial_camera(demo), side=side, seed=seed + 83)[:, 0, 0]
        poses = [sightline(x) for x in init.cpu().numpy()]
        ok = torch.tensor([p is not None for p in poses], device=device)
        estimate = torch.tensor([p if p is not None else [0.0, 0.0, 0.0] for p in poses], device=device)
        rgb_action = plan(estimate, state.size(1))
        rgb_action["closed"][~ok] = False
        group["vision_abstained"] = torch.where(~ok)[0].tolist()
        group["vision_start_error_m"] = (
            (demo["grippers"][:, 0] - rgb_action["grippers"][:, 0]).norm(dim=-1).tolist()
        )
        conditions = {
            "vision": rgb_action,
            "fixed": plan(torch.zeros_like(estimate), state.size(1)),
            "left_only": miss(demo),
            "open": dict(grippers=demo["grippers"], closed=torch.zeros_like(demo["closed"])),
        }
        for name, action in conditions.items():
            alt = simulate(**args, replay=action)
            group["conditions"][name] = stats(alt)
            if seed == SEEDS[0] and name in ("vision", "left_only", "open"):
                preview = render(part(alt, 0, 1), side=side, seed=seed + 83)
                write_video(out / (name + ".mp4"), packed(preview[0]))
        group["render_seed"] = seed + 83
        config["groups"].append(group)
        fields = dict(
            state=state,
            target=target,
            valid=valid,
            initial_rgb=init,
            estimated_pose_xyyaw=estimate,
            estimated_valid=ok,
            **{k: demo[k] for k in ["positions", "attached", "center_xy", "yaw", "friction"]},
        )
        tensors.append({k: v.contiguous().cpu() for k, v in fields.items()})
        # One independent style per episode. Match the RNG used at initial capture.
        for i in range(batch):
            rgb = render(part(demo, i, i + 1), side=side, seed=seed + 83, style_index=i)[0]
            ep = len(config["episodes"])
            name = f"rgb/{ep:04d}.mp4"
            digest = write_video(out / name, packed(rgb))
            config["episodes"].append(
                dict(index=ep, file=name, seed=seed, scene=i, frames=len(rgb), sha256=digest)
            )
            if ep % 20 == 0:
                print("decoded & verified", ep + 1, "episodes", flush=True)
    all_data = {k: torch.cat([s[k] for s in tensors]) for k in tensors[0]}
    file = out / "demos.safetensors"
    save_file(
        all_data, str(file), metadata={"task": TASK, "fps": str(round(1 / DT)), "views": ",".join(VIEWS)}
    )
    readback = load_file(str(file))
    if not all(torch.equal(v, readback[k]) for k, v in all_data.items()):
        raise ValueError("dataset tensor roundtrip failed")
    config.update(
        sha256=sha256(file.read_bytes()).hexdigest(),
        elapsed_s=time.perf_counter() - start,
        peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
        target_rows=int(readback["valid"].sum()),
        complete=True,
    )
    (out / "index.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")
    print(out, config["elapsed_s"], "seconds", config["target_rows"], "labels")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=100, help="episodes per seed")
    ap.add_argument("--side", type=int, default=192)
    opts = ap.parse_args()
    generate(opts.out, opts.batch, opts.side)

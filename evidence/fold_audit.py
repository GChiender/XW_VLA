"""Offline verification from raw traces. Never called to select commands."""

from hashlib import sha256
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pi1.fold_arm import FoldArm
from pi1.cloth4090 import CAPTURE, LiveCloth, simulate
from pi1.fold_env import fold_scores, _digests


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def original(path):
    from evidence.simweaver4090 import load_demos, SEEDS, commands

    info, data = load_demos(path)
    b = info["batch_per_seed"]
    checks = {}
    for group, seed in enumerate(SEEDS):
        s = simulate(b, seed=seed, device="cuda:0")
        state, target, valid = commands(s)
        s.update(state=state, target=target, valid=valid)
        checks[seed] = {
            k: torch.equal(s[k].cpu(), data[k][group * b : (group + 1) * b])
            for k in ("state", "target", "valid", "positions", "attached", "center_xy", "yaw", "friction")
        }
        check(all(checks[seed].values()), "changed 4090 baseline")
    return dict(episodes=2 * b, sha256=info["sha256"], equal=checks)


def remeasure(path):
    from evidence.fold_replay import reduce_scores, score

    report = json.loads((path / "report.json").read_text())
    archive = path / "actions.npz"
    check(sha256(archive.read_bytes()).hexdigest() == report["sha256"], "replay digest mismatch")
    with np.load(archive, allow_pickle=False) as z:
        t = {k: torch.from_numpy(v) for k, v in z.items()}
    ids = t["query"][:, 0]
    check(report["query"] == t["query"].tolist() and report["n"] == len(ids), "wrong query clock")
    for i, mode in enumerate(report["modes"] + ["hold"]):
        q = t["prediction"][:, i] if mode != "hold" else t["state"][:, None].expand_as(t["target"])
        for j, row in report["metrics"][mode].items():
            time = int(j) - 1
            check(
                row == reduce_scores(score(q[:, time], t["target"][:, time]), ids), "replay metrics mismatch"
            )
    return dict(n=len(ids), sha256=report["sha256"], metrics_recomputed=True)


def check_auxiliary(t, cfg):
    sensor = cfg.get("sensor")
    if sensor == "wrist":
        check(
            "body_seen" not in t and "body_input" not in t and "assist_input" in t,
            "unexpected privileged camera",
        )
        seen = t["observed"]
        use = t["assist_input"]
        channels = 2
    elif sensor == "overhead":
        check("body_seen" in t and "body_input" in t and "assist_input" not in t, "wrong auxiliary sensor")
        seen = t["body_seen"]
        use = t["body_input"]
        channels = 1
    else:
        return
    mode = cfg["body_mode"]
    check(use.shape == seen.shape and mode in ("live", "frozen", "black"), "invalid auxiliary clock")
    if mode == "live":
        check(np.array_equal(use, seen), "changed auxiliary frame")
    if mode == "frozen":
        check((use == seen[:, :1]).all(), "frozen estimate used a new frame")
    if mode == "black":
        shape = 2 * cfg["side"] * (cfg["side"] * 4 // 3) if channels == 2 else 384**2
        check((use == sha256(bytes(3 * shape)).hexdigest().encode()).all(), "unmasked helper input")


def validate_trace(t, cfg):
    """Reconstruct execution from sampled actions and command prefix, including flags."""
    arm = FoldArm()
    state = torch.from_numpy(t["state"])
    b, steps, _ = state.shape
    check_auxiliary(t, cfg)
    check(np.isfinite(t["state"]).all() and np.isfinite(t["command"]).all(), "nonfinite trace")
    if cfg["kind"] != "demo":
        n, k = cfg["cycles"], cfg["stride"]
        check(
            steps == n * k + 31 and b == cfg["batch"] and t["sample"].shape == (b, n, 50, 16), "action clock"
        )
        check(np.isfinite(t["sample"]).all(), "nonfinite sample")
        check(np.array_equal(t["noise"], np.asarray(cfg["noise"])[:, None] + np.arange(n)), "noise schedule")
        check(
            t["observed"].shape == t["provided"].shape == (b, n)
            and np.all(np.char.str_len(t["observed"]) == 64),
            "wrong camera clock",
        )
        mode = cfg["mode"]
        if mode in ("live", "blank"):
            check(np.array_equal(t["provided"], t["observed"]), "changed live frames")
        if mode == "frozen":
            check((t["provided"] == t["observed"][:, :1]).all(), "changed frozen frames")
        if mode == "black":
            side = cfg["side"]
            black = sha256(bytes(2 * side * (side * 4 // 3) * 3)).hexdigest().encode()
            check((t["provided"] == black).all(), "bad masking")
        check((t["reference"] == (k if cfg["shift"] and n > 1 else 0)).all(), "wrong deformation reference")
        if cfg["kind"] == "pi05":
            check(
                np.array_equal(t["command"][:, 1 : n * k + 1], t["sample"][:, :, :k].reshape(b, n * k, 16)),
                "raw PI05 actions differ from command",
            )
    check((t["state"][:, -30:] == t["state"][:, -31:-30]).all(), "changed final pose")
    command = torch.from_numpy(t["command"][:, 1:]).reshape(-1, 16)
    applied, flags = arm.execute(state[:, :-1].reshape(-1, 16), command)
    check(torch.equal(applied.view(b, -1, 16), state[:, 1:]), "wrong executed action")
    for field, values in flags.items():
        check(torch.equal(values.view(b, -1), torch.from_numpy(t[field][:, 1:])), "wrong actuator flag")
    pose, _ = arm.forward(state)
    check(np.allclose(t["tip"], pose.numpy(), rtol=0, atol=1.0e-6), "kinematic mismatch")
    pose[..., 2].clamp_min_(0.0)
    check(np.allclose(t["jaw"], pose.numpy(), rtol=0, atol=1.0e-6), "wrong height projection")
    closed = np.zeros((b, 2), bool)
    previous = np.zeros_like(closed)
    for j in range(steps):
        opening = t["state"][:, j, [7, 15]]
        closed = (opening <= 0.007) | (closed & (opening < 0.012))
        check(np.array_equal(closed, t["closed"][:, j]), "bad gripper hysteresis")
        held = t["held"][:, j]
        on = held & ~previous
        before = t["mesh"][:, max(0, j - 1), 0][:, [0, -1]]
        distance = np.linalg.norm(before - t["jaw"][:, j], axis=-1)
        check((distance[on] <= CAPTURE + 1e-6).all(), "pin outside capture radius")
        check(not (held & ~closed).any() and not (previous & closed & ~held).any(), "bad pin transition")
        previous = held


def rerender(t, cfg):
    """Verify all hashes by regenerating camera images from the recorded poses."""
    from pi1.fold_camera import wrist, overhead

    controller = None
    if cfg.get("probe"):
        from evidence.fold_recover import adapter

        controller = adapter(cfg["probe"])
    elif cfg.get("refinement"):
        from evidence.fold_extension import controller as make_control

        controller = make_control(cfg["kind"], cfg["refinement"], cfg["body_mode"])
    elif cfg.get("sensor"):
        from pi1.fold_servo import Assist, Clocked

        cls = Clocked if cfg["kind"] == "clock" else Assist
        controller = cls(sensor=cfg["sensor"], freeze=cfg["body_mode"] == "frozen", mount=cfg.get("mount"))
    if cfg["kind"] in ("hold", "clock"):
        expected = t["state"][:, : cfg["cycles"] * cfg["stride"] : cfg["stride"]]
        check(
            (t["sample"] == expected[:, :, None]).all() and not t["peak_bytes"].any(),
            "unexpected policy action",
        )
    for k in range(cfg["cycles"]):
        step = k * cfg["stride"]
        q = torch.from_numpy(t["state"][:, step]).cuda()
        p = torch.from_numpy(t["mesh"][:, step]).cuda()
        tip, rot = FoldArm().forward(q)
        img = wrist(p, tip, rot, q[:, [7, 15]], side=cfg["side"], mount=cfg.get("mount")).cpu().numpy()
        check(np.array_equal(_digests(img), t["observed"][:, k]), "wrist hash mismatch")
        if cfg["mode"] == "swap":
            check(np.array_equal(_digests(img[:, ::-1]), t["provided"][:, k]), "swap hash mismatch")
        if "assist_input" in t:
            if k == 0:
                first = img.copy()
            req = {"live": img, "frozen": first, "black": np.zeros_like(img)}[cfg["body_mode"]]
        if "body_seen" in t:
            body = overhead(p).cpu().numpy()
            if k == 0:
                first = body
            req = {"live": body, "frozen": first, "black": np.zeros_like(body)}[cfg["body_mode"]]
            check(
                np.array_equal(_digests(body), t["body_seen"][:, k])
                and np.array_equal(_digests(req), t["body_input"][:, k]),
                "overhead hash mismatch",
            )

        if controller is not None:
            action, aux = controller(
                q, torch.from_numpy(req).cuda(), torch.from_numpy(t["sample"][:, k]).cuda(), cfg["stride"]
            )
            check(
                np.array_equal(action.cpu().numpy(), t["command"][:, step + 1 : step + 1 + cfg["stride"]]),
                f"changed controller action at step {step}",
            )
            for key, value in aux.items():
                check(np.array_equal(value.cpu().numpy(), t[key][:, k]), f"changed {key} at step {step}")


def shift_at(cfg, j):
    return bool(cfg.get("shift") and cfg["cycles"] > 1 and j == cfg["stride"])


def replay_physics(t, cfg):
    params = dict(seed=cfg["seed"], device="cuda:0", **cfg["scene"])
    if cfg.get("probe"):
        from pi1.fold_probe import FirstMiss

        scene = FirstMiss(len(t["mesh"]), miss=cfg["miss"], **params)
    else:
        scene = LiveCloth(len(t["mesh"]), **params)
    jaw = torch.from_numpy(t["jaw"]).cuda()
    closed = torch.from_numpy(t["closed"]).cuda()
    p = torch.from_numpy(t["mesh"]).cuda()
    held = torch.from_numpy(t["held"]).cuda()
    scene.start(jaw[:, 0], closed[:, 0])
    ok = []
    for j in range(jaw.shape[1]):
        if j:
            scene.step(jaw[:, j], closed[:, j])
            if shift_at(cfg, j):
                scene.shift(jaw.new_tensor([cfg["shift"], 0.0]).expand(len(p), 2))
        ok.append((scene.mesh == p[:, j]).all() & (scene.held == held[:, j]).all())
    check(torch.stack(ok).all(), "changed cloth mesh or attachments")
    if cfg.get("probe"):
        check(np.array_equal(t["suppressed"], scene.suppressed.cpu().numpy()), "different fault injection")
    check(np.array_equal(t["friction"], scene.friction.cpu().numpy()), "wrong friction")


def verify(path, replay=False):
    report = json.loads((path / "report.json").read_text())
    cfg = report["config"]
    archive = path / "trace.npz"
    check(sha256(archive.read_bytes()).hexdigest() == report["sha256"], "trace digest mismatch")
    with np.load(archive, allow_pickle=False) as z:
        t = dict(z)
    validate_trace(t, cfg)
    scores = fold_scores(t, cfg["scene"]["width"], cfg["scene"]["length"])
    check(scores == report["rows"], "score mismatch")
    if replay:
        replay_physics(t, cfg)
        if cfg["kind"] != "demo":
            rerender(t, cfg)
    return dict(
        n=len(scores),
        sha256=report["sha256"],
        screen=sum(r["screen"] for r in scores),
        resimulated=replay,
        cameras=replay and cfg["kind"] != "demo",
        controller=replay and bool(cfg.get("sensor")),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--replay", type=Path)
    p.add_argument("--resimulate", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("trials", nargs="*", type=Path)
    args = p.parse_args()
    checks = {}
    if args.baseline:
        checks["published"] = original(args.baseline)
    if args.replay:
        checks["replay"] = remeasure(args.replay)
    for path in args.trials:
        name = path.parent.name + "/" + path.name
        check(name not in checks, "duplicate run")
        checks[name] = verify(path, args.resimulate)
        print(name, checks[name], flush=True)
    with args.out.open("x") as f:
        json.dump(checks, f, indent=2, allow_nan=False)

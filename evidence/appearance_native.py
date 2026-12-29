"""Held-out high-resolution and isolated lighting controls for PA4."""

import argparse
from collections import defaultdict
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
import torch

from evidence.appearance_camera import Camera
from evidence.appearance_checks import distinct, verify_view, task_prefix
from evidence.appearance_contact import layer, LAYER_SHA
from evidence.appearance_loop import config, GROUPS as PREVIOUS, LAYOUTS, frozen_mount
from evidence.appearance_offline import write_json
from evidence.appearance_result import augment, describe, compare_sets, reaction
from evidence.fold_audit import check, verify, replay_physics
from evidence.fold_data import TASK, source, episodes
from evidence.fold_extension import trial
from evidence.fold_loop import Hold, record
from evidence.fold_optics import compare_trace
from evidence.fold_policy import Client
from evidence.fold_quality import load
from evidence.fold_summary import paired_prefix
from pi1.cloth4090 import LiveCloth
from pi1.fold_arm import FoldArm
from pi1.fold_env import rollout


BATCHES = {
    "O": dict(seed=774083, noise=71100000, batch=16, cycles=26),
    "P": dict(seed=775091, noise=71200000, batch=16, cycles=26),
}
VIEWS = (
    "full.480.live",
    "full.240.live",
    "base.480.live",
    "base.240.live",
    "clock.240.live",
    "outline.480.live",
    "shade.480.live",
    "neither.480.live",
    "full.480.frozen",
)


def design():
    distinct([*PREVIOUS.values(), *BATCHES.values()])
    return dict(
        batches=BATCHES,
        views=list(VIEWS),
        renderer_sha256=LAYER_SHA,
        layouts=list(LAYOUTS),
        stride=25,
        cycles=26,
        task=TASK,
    )


def camera(geo, key):
    name, side, mode = key.split(".")
    if name == "base":
        return Camera(geo, name, "cuda:0", int(side))
    return layer(geo, name, "cuda:0", int(side))


def parameters(geo, g, layout, key, model):
    name, side, mode = key.split(".")
    group = BATCHES[g]
    # Reuse the frozen layout and clock, then replace all group-specific variables.
    cfg = config(geo, layout, "M", f"{name}.{mode}.0", model)
    cfg.update(seed=group["seed"], noise=[group["noise"] + 1000 * i for i in range(16)], side=int(side))
    if name == "clock":
        cfg.pop("camera")
        cfg.pop("calibration")
        cfg.update(sensor="wrist", kind="clock", model=Hold.meta, refinement="branch")
    else:
        cfg["layer"] = LAYER_SHA
    return cfg


def execute(geo, g, layout, key, q0, worker, path):
    import time
    import platform
    import warp as wp

    if key.startswith("clock."):
        trial(q0, Hold(), BATCHES[g], layout + ".clock.branch.live.live.0", path)
        return
    cfg = parameters(geo, g, layout, key, worker.meta)
    cam = camera(geo, key)
    scene = LiveCloth(16, seed=cfg["seed"], device="cuda:0", **cfg["scene"])
    initial = q0.repeat(16, 1).cuda()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = time.perf_counter()
    t = rollout(
        scene,
        initial,
        worker,
        TASK,
        seeds=cfg["noise"],
        cycles=26,
        stride=25,
        mode=cfg["mode"],
        side=cfg["side"],
        camera=cam,
    )
    cfg.update(
        seconds=time.perf_counter() - before,
        python=platform.python_version(),
        torch=str(torch.__version__),
        warp=wp.__version__,
        device=torch.cuda.get_device_name(),
        simulation_peak_bytes=torch.cuda.max_memory_allocated(),
    )
    record(path, t, scene, cfg)


def check_batch(path, geo, g, layout, key, q0, meta, audit):
    clock = key.startswith("clock.")
    proof = verify(path, replay=clock and audit)
    t, r = load(path)
    cfg = r["config"]
    ref = parameters(geo, g, layout, key, meta)
    check(all(cfg[k] == v for k, v in json.loads(json.dumps(ref)).items()), "trial changed")
    check(np.array_equal(q0.repeat(16, 1), t["state"][:, 0]) and not t["held"][:, 0].any(), "unknown start")
    if not clock:
        check(
            all(k not in t for k in ("estimate", "body_seen", "assist_input"))
            and t["tokens"].shape == (16, 26, 200)
            and task_prefix(t["tokens"])
            and (t["peak_bytes"] > 0).all(),
            "direct control",
        )
        if audit:
            cam = camera(geo, key)
            for i in range(26):
                j = i * 25
                q = torch.from_numpy(t["state"][:, j]).cuda()
                mesh = torch.from_numpy(t["mesh"][:, j]).cuda()
                frame = cam(mesh, *FoldArm().forward(q), q[:, [7, 15]], side=cfg["side"]).cpu().numpy()
                if i == 0:
                    first = frame.copy()
                verify_view(frame, first, t["observed"][:, i], t["provided"][:, i], cfg["mode"])
            replay_physics(t, cfg)
            proof.update(resimulated=True, cameras=True)
    return t, r, proof


def study(root, folder, stage):
    geo = folder / "mount.json"
    check(json.loads(geo.read_text()) == frozen_mount(folder / "geometry.json"), "calibration")
    check(json.loads((folder / "native-plan.json").read_text()) == design(), "unmatched design")
    q0 = episodes(source(root, "data"))[0][0][0]
    meta = json.loads((folder / "regions/original/report.json").read_text())["model"]
    audit = stage == "audit"
    trials = [(g, lay, k) for g in BATCHES for lay in LAYOUTS for k in VIEWS]
    repeats = []
    if stage != "run":
        for g, lay, k in trials:
            if not k.startswith("clock."):
                r = json.loads((folder / "native" / g / (lay + "." + k) / "report.json").read_text())
                if k == "full.480.live" or any(s["both"] for s in r["rows"]):
                    repeats.append((g, lay, k))
    runlist = repeats if stage == "repeat" else trials
    name = "native-repeat" if stage == "repeat" else "native"
    work = not audit and any(
        not (folder / name / g / (lay + "." + k)).exists() and not k.startswith("clock.")
        for g, lay, k in runlist
    )
    fields = defaultdict(list)
    checks = {}
    feedback = defaultdict(dict)
    with Client(root) if work else nullcontext(None) as policy:
        if policy is not None:
            check(policy.meta == meta, "policy version")
        for g, lay, k in runlist:
            label = lay + "." + k
            path = folder / name / g / label
            if not path.exists() and not audit:
                tmp = path.with_name(label + ".partial")
                print("running", stage, g, label, flush=True)
                if not tmp.exists():
                    execute(geo, g, lay, k, q0, policy, tmp)
                check_batch(tmp, geo, g, lay, k, q0, meta, False)
                tmp.rename(path)
            t, r, proof = check_batch(path, geo, g, lay, k, q0, meta, audit)
            if stage == "repeat":
                compare_trace(load(folder / "native" / g / label)[0], t)
            if audit:
                check(proof["resimulated"] and proof["cameras"], "missing simulation")
                rows, witness = augment(t, r, g)
                fields[label].extend(rows)
                proof.update(
                    witness=witness,
                    model_peak_bytes=int(t["peak_bytes"].max()),
                    simulation_peak_bytes=r["config"]["simulation_peak_bytes"],
                    seconds=r["config"]["seconds"],
                )
                checks[f"{name}/{g}/{label}"] = proof
                if (g, lay, k) in repeats:
                    other = folder / "native-repeat" / g / label
                    t2, _, proof2 = check_batch(other, geo, g, lay, k, q0, meta, True)
                    compare_trace(t, t2)
                    proof2["repeated"] = True
                    checks[f"native-repeat/{g}/{label}"] = proof2
                if k == VIEWS[0]:
                    live = t
                else:
                    check(
                        np.array_equal(live["noise"], t["noise"])
                        and np.array_equal(live["friction"], t["friction"])
                        and np.array_equal(live["mesh"][:, 0], t["mesh"][:, 0]),
                        "not paired",
                    )
                    if k.endswith("frozen"):
                        paired_prefix(live, t, 25, 0)
                    if not k.startswith("clock"):
                        delta = reaction(live, t, 25 if k.endswith("frozen") else 0)
                        check(delta["tokens"] == 0, "initial tokens changed")
                        feedback[g + "/" + lay][k] = delta
                print("verified", g, label, flush=True)
    if audit:
        summary = {k: describe(v) for k, v in fields.items()}
        paired = {
            lay: {k: compare_sets(fields[lay + "." + k], fields[lay + "." + VIEWS[0]]) for k in VIEWS}
            for lay in LAYOUTS
        }
        write_json(
            folder / "native.json",
            dict(summary=summary, paired=paired, checks=checks, feedback=feedback, rows=fields),
        )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--stage", choices=("prepare", "run", "repeat", "audit"), default="run")
    a = p.parse_args()
    if a.stage == "prepare":
        write_json(a.folder / "native-plan.json", design())
        return
    check("RTX 4090" in torch.cuda.get_device_name(), "wrong GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    study(a.root, a.folder, a.stage)


if __name__ == "__main__":
    main()

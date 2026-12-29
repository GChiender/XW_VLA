"""Coupled wrist-view and cloth trials. Only current state and pixels reach PI05."""

import argparse
import json
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
import platform
import time

import numpy as np
import torch
import warp as wp

from evidence.appearance_camera import Camera
from evidence.appearance_checks import distinct, verify_view, task_prefix
from evidence.fold_audit import check, verify, replay_physics
from evidence.fold_data import TASK, SOURCES, episodes, source
from evidence.fold_extension import trial
from evidence.fold_loop import Hold, record, SCENES
from evidence.fold_optics import compare_trace
from evidence.fold_policy import Client
from evidence.fold_quality import load
from pi1.cloth4090 import LiveCloth
from pi1.fold_arm import FoldArm
from pi1.fold_env import rollout

GROUPS = {
    "M": dict(seed=762983, noise=66300000, batch=16, cycles=26),
    "N": dict(seed=764287, noise=66400000, batch=16, cycles=26),
}
LAYOUTS = ("vary", "large")
PRIMARY = ("base.live.0", "full.live.0")
CASES = (
    *PRIMARY,
    "clock.live.0",
    "full.frozen.0",
    "full.live.30",
    "full.frozen.30",
    "full.black.0",
    "full.swap.0",
    "full.blank.0",
    "distance.live.0",
    "lens.live.0",
    "fingers.live.0",
    "cloth.live.0",
    "table.live.0",
    "mean.live.0",
)


def frozen_mount(geo):
    keys = ("lens", "distance_mm", "tcp_in_cam", "tool_from_cam", "mean_tool_from_cam")
    c = json.loads(geo.read_text())["cameras"]
    return dict(cameras={s: {k: c[s][k] for k in keys} for s in ("left", "right")})


def plan():
    distinct(list(GROUPS.values()))
    return dict(
        groups=GROUPS,
        layouts=LAYOUTS,
        cases=CASES,
        repeat=PRIMARY,
        task=TASK,
        stride=25,
        side=240,
        hold=30,
        noise_step=1000,
    )


def config(geom, layout, group, case, meta):
    camera, mode, mm = case.split(".")
    g = GROUPS[group]
    return dict(
        kind="pi05",
        sensor=None,
        body_mode="live",
        mode=mode,
        camera=camera,
        calibration=sha256(geom.read_bytes()).hexdigest(),
        batch=g["batch"],
        scene=SCENES[layout],
        seed=g["seed"],
        cycles=g["cycles"],
        stride=25,
        side=240,
        noise=[g["noise"] + 1000 * i for i in range(g["batch"])],
        shift=int(mm) * 0.001,
        instruction=TASK if mode != "blank" else "",
        model=meta,
        sources={k: v["revision"] for k, v in SOURCES.items()},
    )


def render_check(geom, t, cfg):
    check(sha256(geom.read_bytes()).hexdigest() == cfg["calibration"], "camera calibration")
    camera = Camera(geom, cfg["camera"], "cuda:0")
    for k in range(cfg["cycles"]):
        j = k * cfg["stride"]
        q = torch.from_numpy(t["state"][:, j]).cuda()
        mesh = torch.from_numpy(t["mesh"][:, j]).cuda()
        image = camera(mesh, *FoldArm().forward(q), q[:, [7, 15]], side=cfg["side"]).cpu().numpy()
        if not k:
            first = image.copy()
        verify_view(image, first, t["observed"][:, k], t["provided"][:, k], cfg["mode"])


def examine(path, geom, q0, layout, group, case, meta, *, replay=False):
    clock = case.startswith("clock.")
    audit = verify(path, replay=clock and replay)
    t, r = load(path)
    cfg = r["config"]
    expected = config(geom, layout, group, case, meta)
    if clock:
        expected.pop("camera")
        expected.pop("calibration")
        expected.update(kind="clock", sensor="wrist", refinement="branch", model=Hold.meta)
    check(all(cfg[k] == v for k, v in json.loads(json.dumps(expected)).items()), "case metadata")
    check(np.array_equal(t["state"][:, 0], q0.repeat(16, 1).numpy()) and not t["held"][:, 0].any(), "initial")
    if not clock:
        check(
            "estimate" not in t
            and "assist_input" not in t
            and "body_seen" not in t
            and t["tokens"].shape == (16, 26, 200)
            and task_prefix(t["tokens"], cfg["mode"] == "blank")
            and (t["peak_bytes"] > 0).all(),
            "hidden inputs or missing model",
        )
        if replay:
            replay_physics(t, cfg)
            render_check(geom, t, cfg)
            audit.update(resimulated=True, cameras=True)
    return audit


def direct(q0, geom, cfg, model, out):
    scene = LiveCloth(16, seed=cfg["seed"], device="cuda:0", **cfg["scene"])
    camera = Camera(geom, cfg["camera"], "cuda:0")
    initial = q0.repeat(16, 1).cuda()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    t = rollout(
        scene,
        initial,
        model,
        TASK,
        seeds=cfg["noise"],
        cycles=cfg["cycles"],
        stride=cfg["stride"],
        mode=cfg["mode"],
        shift=cfg["shift"],
        side=cfg["side"],
        camera=camera,
    )
    cfg.update(
        seconds=time.perf_counter() - start,
        python=platform.python_version(),
        torch=str(torch.__version__),
        warp=wp.__version__,
        device=torch.cuda.get_device_name(),
        simulation_peak_bytes=torch.cuda.max_memory_allocated(),
    )
    record(out, t, scene, cfg)


def cases(groups, layouts, repeat):
    for group in groups:
        for layout in layouts:
            for case in PRIMARY if repeat else CASES:
                yield group, layout, case


def run(root, folder, groups, layouts, repeat=False, audit=False):
    q0 = episodes(source(root, "data"))[0][0][0]
    geom = folder / "mount.json"
    check(json.loads(geom.read_text()) == frozen_mount(folder / "geometry.json"), "wrong constants")
    check(json.loads((folder / "plan.json").read_text()) == json.loads(json.dumps(plan())), "plan drift")
    ref = json.loads((folder / "regions/original/report.json").read_text())["model"]
    name = "repeat" if repeat else "loop"
    outputs = {}
    queue = list(cases(groups, layouts, repeat))
    need = not audit and any(
        not (folder / name / group / (layout + "." + case)).exists() and not case.startswith("clock.")
        for group, layout, case in queue
    )
    with Client(root) if need else nullcontext(None) as model:
        if model is not None:
            check(model.meta == ref, "previous policy")
        for group, layout, case in queue:
            label = layout + "." + case
            path = folder / name / group / label
            tmp = path.with_name(label + ".partial")
            if not path.exists() and not audit:
                print("running", name, group, label, flush=True)
                if not tmp.exists():
                    if case.startswith("clock."):
                        trial(q0, Hold(), GROUPS[group], layout + ".clock.branch.live.live.0", tmp)
                    else:
                        direct(q0, geom, config(geom, layout, group, case, ref), model, tmp)
                examine(tmp, geom, q0, layout, group, case, ref)
                tmp.rename(path)
            proof = examine(path, geom, q0, layout, group, case, ref, replay=audit)
            if repeat:
                first = folder / "loop" / group / label
                compare_trace(load(first)[0], load(path)[0])
                proof["repeated"] = True
            outputs[f"{name}/{group}/{label}"] = proof
            if audit:
                print("checked", name, group, label, proof["n"], flush=True)
    return outputs


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--group", choices=GROUPS)
    p.add_argument("--layout", choices=LAYOUTS)
    p.add_argument("--stage", choices=("prepare", "loop", "repeat", "audit"), default="loop")
    args = p.parse_args()
    f = args.folder
    if args.stage == "prepare":
        for key, data in (("mount", frozen_mount(f / "geometry.json")), ("plan", plan())):
            with (f / (key + ".json")).open("x") as out:
                json.dump(data, out, indent=2, allow_nan=False)
                out.write("\n")
        return
    check("RTX 4090" in torch.cuda.get_device_name(), "wrong card")
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.stage == "audit":
        check(not args.group and not args.layout, "audit covers all batches")
        report = {}
        for repeat in (False, True):
            report.update(run(args.root, f, GROUPS, LAYOUTS, repeat, audit=True))
        print("audited", len(report), "batches", sum(r["n"] for r in report.values()))
        out = f / "loop-audit.json"
        if out.exists():
            check(report == json.loads(out.read_text()), "audit mismatch")
        else:
            tmp = out.with_suffix(".partial")
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            tmp.rename(out)
    else:
        run(
            args.root,
            f,
            [args.group] if args.group else GROUPS,
            [args.layout] if args.layout else LAYOUTS,
            args.stage == "repeat",
        )


if __name__ == "__main__":
    main()

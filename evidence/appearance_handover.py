"""Controlled prefixes from the O/P wrist-only geometric reference, in a continuous simulator.

A prefix is part of the trajectory and counts toward the 650-step budget.
After it ends the policy sees only RGB, proprioception and the specified text.
"""

import argparse
from collections import defaultdict
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from evidence.appearance_checks import task_prefix
from evidence.appearance_contact import LAYER_SHA, layer
from evidence.appearance_native import BATCHES, LAYOUTS, design
from evidence.appearance_offline import write_json
from evidence.appearance_transition import commands, events, prefix, response
from evidence.appearance_witness import final_shape, verify_rows
from evidence.fold_audit import check, replay_physics, validate_trace
from evidence.fold_data import TASK
from evidence.fold_loop import record, SCENES
from evidence.fold_optics import compare_trace
from evidence.fold_policy import Client
from evidence.fold_quality import load, quality
from pi1.cloth4090 import LiveCloth
from pi1.fold_arm import FoldArm
from pi1.fold_env import Session, _record, _finish, _digests, fold_scores


CUTS = {"ready": 100, "right": 150, "carry": 150, "release": 275}
ARMS = {
    "ready": ["live"],
    "right": ["live", "flat", "blank"],
    "carry": ["live", "flat"],
    "release": ["live", "flat", "blank", "hold"],
}
REPEAT = ("right.live", "release.live")
CASES = [stage + "." + view for stage, views in ARMS.items() for view in views]


def plan():
    return dict(
        native=design(),
        cuts=CUTS,
        cases=CASES,
        repeat=list(REPEAT),
        extra_repeat="strict non-hold",
        ticks=650,
        hold=30,
        side=480,
    )


def parameters(folder, group, layout, case, proof):
    stage, view = case.split(".")
    at = CUTS[stage]
    return dict(
        kind="assisted_prefix",
        group=group,
        layout=layout,
        stage=stage,
        at=at,
        mode=view,
        side=480,
        seed=BATCHES[group]["seed"],
        batch=16,
        stride=25,
        cycles=(650 - at) // 25,
        shift=0,
        scene=SCENES[layout],
        clock_sha256=proof["sha256"],
        renderer=LAYER_SHA,
        camera_sha256=sha256((folder / "mount.json").read_bytes()).hexdigest(),
        model=None
        if view == "hold"
        else json.loads((folder / "regions/original/report.json").read_text())["model"],
        task={"blank": "", "hold": None}.get(view, TASK),
        first_seed=BATCHES[group]["noise"] + at // 25,
    )


def views(cam, mesh, flat, q, replace):
    pose = FoldArm().forward(q)

    def render(surface):
        return cam(surface, *pose, q[:, [7, 15]], side=480).cpu().numpy()

    real = render(mesh)
    return real, render(flat) if replace else real


def execute(path, worker, cfg, clock, cam):
    scene = LiveCloth(16, seed=cfg["seed"], device="cuda:0", **cfg["scene"])
    run = Session(scene, torch.from_numpy(clock["state"][:, 0]).cuda())
    initial = scene.mesh.clone()
    at = cfg["at"]
    pre = torch.from_numpy(prefix(clock, cfg["stage"] == "right", at)).cuda()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = time.perf_counter()
    for k in range(0, at, 25):
        run.apply(pre[:, k : k + 25])
    fresh = defaultdict(list)
    if cfg["mode"] == "hold":
        still = run.q[:, None].clone().expand(-1, 25, -1)
        for _ in range(cfg["cycles"]):
            run.apply(still)
        trace = dict(sample=np.empty((16, 0, 50, 16), np.float32))
    else:
        check(worker.meta == cfg["model"], "policy changed")
        for k in range(cfg["cycles"]):
            image, sent = views(cam, scene.mesh, initial, run.q, cfg["mode"] == "flat")
            noise = np.arange(16) * 1000 + cfg["first_seed"] + k
            result = worker.predict(run.q.cpu().numpy().copy(), sent, [cfg["task"]] * 16, noise.tolist())
            packet = result["actions"]
            check(
                packet.dtype == np.float32 and packet.shape == (16, 50, 16) and np.isfinite(packet).all(),
                "invalid model output",
            )
            _record(
                fresh,
                observed=_digests(image),
                provided=_digests(sent),
                sample=packet,
                tokens=result["tokens"],
                noise=noise,
                ms=np.full(16, float(result["ms"])),
                peak_bytes=np.full(16, int(result["peak_bytes"])),
            )
            run.apply(torch.from_numpy(packet[:, :25]).cuda())
        trace = _finish(fresh)
    trace.update(run.finish(), friction=scene.friction.cpu().numpy())
    torch.cuda.synchronize()
    cfg.update(
        seconds=time.perf_counter() - before,
        sim_peak_bytes=torch.cuda.max_memory_allocated(),
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(),
    )
    record(path, trace, scene, cfg)


def validate(path, expected, ref, cam=None):
    t, r = load(path)
    cfg = r["config"]
    check(all(cfg[k] == v for k, v in json.loads(json.dumps(expected)).items()), "handover metadata mismatch")
    at, mode = cfg["at"], cfg["mode"]
    right = cfg["stage"] == "right"
    check(
        t["state"].shape == (16, 681, 16)
        and set(t).isdisjoint({"assist_input", "body_input", "estimate", "reference"}),
        "clock or other input",
    )
    commands(t, ref, right, at, mode == "hold")
    # Request only the common kinematic checks. The mixed action schedule is checked separately.
    validate_trace(t, {"kind": "demo"})
    check((t["command"][:, -30:] == t["state"][:, -31:-30]).all(), "changed final command")
    for k in ("mesh", "state", "held", "closed", "tip", "jaw"):
        stop = 1 if right else at + 1
        check(np.array_equal(t[k][:, :stop], ref[k][:, :stop]), "reference prefix " + k)
    check(np.array_equal(t["friction"], ref["friction"]), "changed friction")
    if right:
        check((t["state"][:, : at + 1, :8] == ref["state"][:, :1, :8]).all(), "left state changed")
        check(
            np.array_equal(t["state"][:, : at + 1, 8:], ref["state"][:, : at + 1, 8:]), "right state changed"
        )
    if mode == "hold":
        check(
            set(t).isdisjoint({"provided", "observed", "tokens", "noise", "peak_bytes", "ms"}),
            "policy on hold",
        )
    else:
        seeds = ref["noise"][:, at // 25 :]
        check(
            np.array_equal(t["noise"], seeds)
            and np.array_equal(
                seeds, np.arange(16)[:, None] * 1000 + cfg["first_seed"] + np.arange(cfg["cycles"])
            ),
            "noise order",
        )
        check(
            t["tokens"].shape == (16, cfg["cycles"], 200) and task_prefix(t["tokens"], mode == "blank"),
            "instruction",
        )
        check(
            t["observed"].shape == t["provided"].shape == seeds.shape and (t["peak_bytes"] > 0).all(),
            "missing observation",
        )
        if mode != "flat":
            check(np.array_equal(t["provided"], t["observed"]), "wrong live image")
    check(fold_scores(t, cfg["scene"]["width"], cfg["scene"]["length"]) == r["rows"], "changed scores")
    if cam is not None:
        replay_physics(t, cfg)
        if mode != "hold":
            init = torch.from_numpy(t["mesh"][:, 0]).cuda()
            for k in range(cfg["cycles"]):
                f = at + 25 * k
                q = torch.from_numpy(t["state"][:, f]).cuda()
                mesh = torch.from_numpy(t["mesh"][:, f]).cuda()
                real, sent = views(cam, mesh, init, q, mode == "flat")
                check(
                    np.array_equal(_digests(real), t["observed"][:, k])
                    and np.array_equal(_digests(sent), t["provided"][:, k]),
                    "re-render failed",
                )
    return t, r


def annotate(t, r, ref):
    cfg = r["config"]
    at = cfg["at"]
    # Baseline quality reports the discrepancy between submitted and applied commands.
    # Include the actual prefix and suffix rather than attributing the prefix to the model.
    whole = t["command"][:, 1:651].reshape(16, 26, 25, 16)
    ik = ref["ik_error"][:, : at // 25, 1 if cfg["stage"] == "right" else 0 :]
    rows = quality(dict(t, sample=whole, ik_error=ik), r)
    proof = verify_rows(t, rows)
    p = t["mesh"][:, at]
    gap, _ = final_shape(p)
    distance = np.linalg.norm(t["jaw"][:, at] - p[:, 0, [0, -1]], axis=-1) * 1000
    for i, row in enumerate(rows):
        h, c = t["held"][i], t["closed"][i]
        change = events(h[:651], c[:651], at)
        both_pre = bool(h[: at + 1].all(-1).any())
        check(row["both"] == (both_pre or change["first_new_pair"] is not None), "pair ownership")
        row.update(
            group=cfg["group"],
            at=at,
            delta=change,
            both_before=both_pre,
            width_at_mm=(1000 * t["state"][i, at, [7, 15]]).tolist(),
            corner_at_mm=distance[i].tolist(),
            first_2_raw_mm=None
            if cfg["mode"] == "hold"
            else (1000 * t["sample"][i, 0, :2][:, [7, 15]]).tolist(),
            first_2_command_mm=(1000 * t["command"][i, at + 1 : at + 3][:, [7, 15]]).tolist(),
            first_2_state_mm=(1000 * t["state"][i, at + 1 : at + 3][:, [7, 15]]).tolist(),
            repinned_after_release=change["repinned_after_release"],
            mesh_top_at_mm=float(p[i, ..., 2].max() * 1000),
            gap_at_mm=float(gap[i]),
            after_range=int(t["range"][i, at + 1 : 651].sum()),
            after_slew=int(t["slew"][i, at + 1 : 651].sum()),
            after_below_mm=float(max(0, -t["tip"][i, at + 1 : 651, :, 2].min() * 1000)),
            simultaneous_after=int(h[at + 1 : 651].all(-1).sum()),
            still_held_25=h[at + 25].tolist(),
            uninterrupted_25=h[at : at + 26].all(0).tolist(),
            released_within_25=bool(h[at].all() and not h[at + 25 :].any()),
        )
    return rows, proof


def describe(rows):
    stats = dict(n=len(rows))
    for k in (
        "both_before",
        "both",
        "released",
        "stable_release",
        "screen",
        "strict",
        "open_end",
        "released_within_25",
        "repinned_after_release",
    ):
        stats[k] = sum(bool(r[k]) for r in rows)
    for k in ("opened", "closed", "new_pins", "first_loss"):
        stats[k] = [sum(r["delta"][k][j] is not None for r in rows) for j in (0, 1)]
    for k in ("carried", "closed_start", "end_held"):
        stats[k] = [sum(r["delta"][k][j] for r in rows) for j in (0, 1)]
    stats["both_at"] = sum(all(r["delta"]["carried"]) for r in rows)
    stats["new_pair"] = sum(r["delta"]["first_new_pair"] is not None for r in rows)
    stats["first_free"] = sum(r["delta"]["first_free"] is not None for r in rows)
    stats["held_all_25"] = [sum(r["uninterrupted_25"][j] for r in rows) for j in (0, 1)]
    for k in (
        "gap_at_mm",
        "corner_at_mm",
        "mesh_top_at_mm",
        "width_at_mm",
        "pair_mm",
        "peak_ik_mm",
        "max_stretch",
        "after_below_mm",
    ):
        stats["median_" + k] = np.median([r[k] for r in rows], axis=0).tolist()
    stats["range_steps"] = sum(r["after_range"] for r in rows)
    stats["invalid_steps"] = sum(r["invalid_frames"] for r in rows)
    stats["below_gt2"] = sum(r["worst_below_mm"] > 2 for r in rows)
    stats["nontrivial_stretch"] = sum(r["max_stretch"] > 0.15 for r in rows)
    return stats


def matched_pairs(records):
    out = {}
    for k, other in records.items():
        base, mode = k.rsplit(".", 1)
        if mode == "live":
            continue
        live = records[base + ".live"]
        check(
            [(r["group"], r["index"]) for r in live] == [(r["group"], r["index"]) for r in other],
            "row pairing",
        )
        result = {}
        for field in ("both", "released", "screen", "strict", "open_end"):
            a = np.array([r[field] for r in live])
            b = np.array([r[field] for r in other])
            result[field] = dict(
                live_only=int((a & ~b).sum()),
                other_only=int((b & ~a).sum()),
                both=int((a & b).sum()),
                neither=int((~a & ~b).sum()),
            )
        out[k] = result
    return out


def required(folder, group, key):
    if key.endswith(".hold"):
        return False
    if key.split(".", 1)[1] in REPEAT:
        return True
    path = folder / "handover" / group / key
    t, r = load(path)
    layout = key.split(".")[0]
    ref, _ = load(folder / "native" / group / (layout + ".clock.240.live"))
    rows, _ = annotate(t, r, ref)
    return any(row["strict"] for row in rows)


def compare_hold(a, b, at):
    for k in ("state", "mesh", "held", "command", "closed", "jaw", "tip"):
        check(np.array_equal(a[k][:, : at + 1], b[k][:, : at + 1]), "hold prefix changed")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--stage", choices=("prepare", "run", "repeat", "audit"), required=True)
    args = parser.parse_args()
    folder = args.folder
    p = folder / "handover-plan.json"
    if args.stage == "prepare":
        write_json(p, plan())
        return
    check(json.loads(p.read_text()) == plan(), "changed handover design")
    parent = json.loads((folder / "native.json").read_text())["checks"]
    repeat = args.stage == "repeat"
    audit = args.stage == "audit"
    name = "handover-repeat" if repeat else "handover"
    schedule = [
        (g, layout, case)
        for g in BATCHES
        for layout in LAYOUTS
        for case in CASES
        if not repeat or required(folder, g, layout + "." + case)
    ]
    work = not audit and any(
        not (folder / name / g / (layout + "." + case)).exists() and not case.endswith(".hold")
        for g, layout, case in schedule
    )
    check("RTX 4090" in torch.cuda.get_device_name(), "device")
    torch.backends.cuda.matmul.allow_tf32 = False
    cam = layer(folder / "mount.json", "full", "cuda:0")
    fields = defaultdict(list)
    proofs = {}
    feedback = {}
    with Client(args.root) if work else nullcontext(None) as worker:
        for g, layout, case in schedule:
            key = layout + "." + case
            source = f"native/{g}/{layout}.clock.240.live"
            ref, report = load(folder / source)
            check(
                report["sha256"] == parent[source]["sha256"]
                and parent[source]["resimulated"]
                and parent[source]["cameras"]
                and parent[source]["controller"],
                "unverified reference",
            )
            expected = parameters(folder, g, layout, case, report)
            path = folder / name / g / key
            if not path.exists() and not audit:
                tmp = path.with_name(key + ".partial")
                print("running", name, g, key, flush=True)
                if not tmp.exists():
                    execute(tmp, worker, dict(expected), ref, cam)
                validate(tmp, expected, ref)
                tmp.rename(path)
            t, r = validate(path, expected, ref, cam if audit else None)
            if repeat:
                compare_trace(load(folder / "handover" / g / key)[0], t)
            if not audit:
                continue
            rows, witness = annotate(t, r, ref)
            fields[key].extend(rows)
            label = f"handover/{g}/{key}"
            proofs[label] = dict(
                sha256=r["sha256"],
                physics=True,
                images=expected["mode"] != "hold",
                witness=witness,
                seconds=r["config"]["seconds"],
                model_peak=int(t["peak_bytes"].max()) if "peak_bytes" in t else 0,
                sim_peak=r["config"]["sim_peak_bytes"],
            )
            if required(folder, g, key):
                second = f"handover-repeat/{g}/{key}"
                tr, rr = validate(folder / second, expected, ref, cam)
                compare_trace(t, tr)
                proofs[second] = dict(sha256=rr["sha256"], physics=True, images=True, repeated=True)
            if expected["mode"] != "live":
                baseline = folder / "handover" / g / (key.rsplit(".", 1)[0] + ".live")
                live, _ = load(baseline)
                if expected["mode"] == "hold":
                    compare_hold(live, t, expected["at"])
                else:
                    feedback[label] = response(live, t, expected["at"], expected["mode"])
            print("verified", g, key, flush=True)
    if audit:
        check(len(fields) == 20 and all(len(v) == 32 for v in fields.values()), "lost cases")
        out = dict(
            summary={k: describe(v) for k, v in fields.items()},
            pairs=matched_pairs(fields),
            checks=proofs,
            feedback=feedback,
            rows=fields,
        )
        write_json(folder / "handover.json", out)


if __name__ == "__main__":
    main()

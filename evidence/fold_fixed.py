"""Hold the proposal constant. Only the unchanged helper receives the current scene."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from evidence.fold_audit import check, validate_trace
from evidence.fold_data import source, episodes, TASK, SOURCES
from evidence.fold_loop import SCENES
from evidence.fold_policy import Client
from evidence.fold_quality import load, quality
from evidence.fold_recover import run
from evidence.fold_recovery_summary import outcomes, report_group
from evidence.fold_summary import compare, edge_stats
from evidence.fold_transfer import first_observation, check_match, augment_rows, match_proof
from pi1.fold_env import fold_scores
from pi1.fold_probe import MIN_EXTRA, TEST_OFFSET


class Fixed:
    """One proposal for the entire study. No weights, clock or feedback."""

    meta = dict(type="repeated_initial_pose_and_pulse", weights=0, chunk=50, open_frames=12, opening_m=0.030)

    def __init__(self, initial):
        if initial.shape != (16,) or initial.dtype != np.float32 or not np.isfinite(initial).all():
            raise ValueError("expected finite initial joint vector")
        self.packet = np.tile(initial, (50, 1))
        self.packet[:, [7, 15]] = 0
        self.packet[:12, [7, 15]] = 0.030

    def predict(self, state, rgb, tasks, seeds):
        return dict(
            actions=np.tile(self.packet, (len(state), 1, 1)),
            ms=0.0,
            peak_bytes=0,
            tokens=np.empty((len(state), 0), np.int64),
        )


def verify_signal(t, config):
    n = config["batch"]
    steps = config["cycles"]
    q = t["state"][0, 0]
    check(np.all(t["state"][:, 0] == q) and np.isfinite(q).all(), "initial states differ")
    check(config["model"] == Fixed.meta and t["tokens"].shape == (n, steps, 0), "unexpected learned input")
    check(not t["peak_bytes"].any() and not t["ms"].any(), "unexpected model use")
    packet = t["sample"]
    check(packet.shape == (n, steps, 50, 16) and packet.dtype == np.float32, "proposal geometry")
    arm = packet.reshape(n, steps, 50, 2, 8)
    check((arm[..., :7] == q.reshape(2, 8)[:, :7]).all(), "nonconstant arm proposal")
    check(
        (arm[:, :, :12, :, 7] == 0.030).all() and (arm[:, :, 12:, :, 7] == 0).all(), "unexpected width pulse"
    )


def plan(base):
    data = json.loads((base / "fixed.json").read_text())
    check([g["name"] for g in data] == list("EFGH"), "wrong groups")
    for i, g in enumerate(data):
        ordered = ["none", "left", "right"] + (["both"] if i >= 2 else [])
        check(g["cases"] == ["large.select." + k for k in ordered], "wrong conditions")
        check([g[k] for k in ("batch", "cycles", "stride", "side")] == [16, 26, 25, 240], "wrong clock")
    for field in ("seed", "noise"):
        check(len(set(g[field] for g in data)) == 4, "seed reused")
    return data


def generate(base, root, variant):
    if "RTX 4090" not in torch.cuda.get_device_name(0):
        raise ValueError("RTX 4090 required")
    torch.backends.cuda.matmul.allow_tf32 = False
    groups = plan(base)
    initial = episodes(source(root, "data"))[0][0][0]
    learned = variant == "learned"
    out = base / variant
    out.mkdir(exist_ok=False)
    context = Client(root) if learned else nullcontext(Fixed(initial.numpy()))
    with context as worker:
        for g in groups[2:] if learned else groups:
            for case in g["cases"]:
                print(variant, g["name"], flush=True)
                run(initial, worker, g, case, out / g["name"] / case)


def inspect(t, r, g, case, fixed):
    tag = g["name"]
    fault = case.split(".")[-1]
    cfg = r["config"]
    expected = dict(
        kind="servo",
        refinement="branch",
        mode="live",
        body_mode="live",
        instruction=TASK,
        sensor="wrist",
        mount=None,
        scene=json.loads(json.dumps(SCENES["large"])),
        shift=0.0,
        noise=[g["noise"] + 1000 * i for i in range(g["batch"])],
        probe="select",
        miss=fault,
        minimum=MIN_EXTRA,
        offset=list(TEST_OFFSET),
        sources={k: v["revision"] for k, v in SOURCES.items()},
        **{k: g[k] for k in ("seed", "batch", "cycles", "stride", "side")},
    )
    check(
        all(cfg[k] == v for k, v in expected.items()) and "RTX 4090" in cfg["device"], "wrong configuration"
    )
    if fixed:
        verify_signal(t, cfg)
    else:
        check(cfg["model"]["weights"] == 813 and t["tokens"].size and t["peak_bytes"].min() > 0, "no model")
    validate_trace(t, cfg)
    check(r["rows"] == fold_scores(t, cfg["scene"]["width"], cfg["scene"]["length"]), "score mismatch")
    scheduled = np.asarray([fault in (s, "both") for s in ("left", "right")])
    applied = (t["closed"][:, 1:] & ~t["closed"][:, :-1]).any(1) & scheduled
    check(np.array_equal(applied, t["suppressed"]), "wrong injected failure")
    rows = quality(t, r)
    edge_stats(t, rows)
    augment_rows(t, rows)
    outcomes(t, rows, cfg["stride"])
    check(len(rows) == g["batch"], "missing rows")
    for v in rows:
        v["group"] = tag
    return rows


def summarize(base):
    data = plan(base)
    for variant in ("fixed", "learned"):
        groups = data if variant == "fixed" else data[2:]
        expected = {g["name"] + "/" + c for g in groups for c in g["cases"]}
        actual = {
            f.parent.relative_to(base / variant).as_posix() for f in (base / variant).glob("*/*/report.json")
        }
        check(expected == actual, "wrong archives")

    def proofs(phase):
        return {
            kind: json.loads((base / f"{phase}-{kind}.json").read_text())
            for kind in (["audit"] if phase == "fixed" else ["audit", "repeat"])
        }

    verified = {key: proofs(key) for key in ("fixed", "learned", "recover")}
    trials = {}
    results = {}
    for split, groups in (("posthoc", data[:2]), ("fresh", data[2:])):
        collected = {}
        for g in groups:
            first = {}
            for case in g["cases"]:
                key = g["name"] + "/" + case
                for variant in ("fixed", "learned"):
                    phase = "recover" if variant == "learned" and split == "posthoc" else variant
                    t, r = load(base / phase / key)
                    batch = inspect(t, r, g, case, variant == "fixed")
                    sample = first_observation(t)
                    check_match(first.setdefault(variant, sample), sample, True)
                    check_match(first["fixed"], sample, False)
                    check(
                        np.array_equal(first["fixed"]["provided"], sample["provided"]),
                        "different initial pixels",
                    )
                    v = dict(
                        n=len(batch),
                        cycles=g["cycles"],
                        sha256=r["sha256"],
                        model=variant == "learned",
                        helper=True,
                        actions_sha256=sha256(t["sample"].tobytes()).hexdigest(),
                    )
                    proof = verified[phase]
                    match_proof(v, proof["audit"][key], proof.get("repeat", {}).get(key))
                    trials[phase + "/" + key] = v
                    collected.setdefault(case, {}).setdefault(variant, []).extend(batch)
        rows = {}
        for case, sides in collected.items():
            stat = {}
            for variant, batch in sides.items():
                check(len(batch) == 32, "incomplete comparison")
                frames = [b["inspected_at"] for b in batch if b["inspected_at"] is not None]
                stat[variant] = dict(
                    **report_group(batch), median_inspect_frame=float(np.median(frames)) if frames else None
                )
            counts = compare(sides["learned"], sides["fixed"])
            rows[case] = dict(
                rollup=stat,
                paired=dict(
                    both=counts["both"],
                    only_learned=counts["only_assist"],
                    only_fixed=counts["only_control"],
                    neither=counts["neither"],
                ),
                rows=sides,
            )
        results[split] = rows
    return dict(
        verified=True,
        plan_sha256=sha256((base / "fixed.json").read_bytes()).hexdigest(),
        trials=trials,
        results=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    a = p.add_mutually_exclusive_group(required=True)
    a.add_argument("--fixed", type=Path, metavar="CACHE")
    a.add_argument("--learned", type=Path, metavar="CACHE")
    a.add_argument("--summary", type=Path, metavar="OUT")
    args = p.parse_args()
    if args.summary:
        out = summarize(args.base)
        with args.summary.open("x") as f:
            json.dump(out, f, indent=2, allow_nan=False)
        for group, values in out["results"].items():
            for case, result in values.items():
                print(group, case, result["paired"])
    else:
        generate(args.base, args.learned or args.fixed, "learned" if args.learned else "fixed")

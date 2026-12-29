"""Post-hoc first-chunk replay. Consumes saved commands, never loads a policy."""

import numpy as np


def block(arms, openings, at):
    if (
        arms.ndim != 3
        or arms.shape != openings.shape
        or arms.shape[-1] != 16
        or not (0 <= at <= arms.shape[1] - 26)
        or arms.dtype != openings.dtype
        or not np.array_equal(arms[:, : at + 1], openings[:, : at + 1])
    ):
        raise ValueError("different history or incomplete block")
    window = slice(at + 1, at + 26)
    x = arms[:, window].copy()
    x[:, :, [7, 15]] = openings[:, window, :][:, :, [7, 15]]
    return x


def submitted_events(held, closed, at):
    from evidence.appearance_transition import events

    if len(held) != at + 56 or held.shape != closed.shape:
        raise ValueError("first chunk must be followed by 30 settle steps")
    return events(held[: at + 26], closed[: at + 26], at)


def sources(folder, info, group, size, stage):
    from evidence.fold_quality import load
    from evidence.fold_audit import check

    geo_key = f"native/{group}/{size}.clock.240.live"
    policy_key = f"handover/{group}/{size}.{stage}.live"
    g, g_report = load(folder / geo_key)
    p, p_report = load(folder / policy_key)
    cfg = p_report["config"]
    at = {"ready": 100, "carry": 150, "release": 275}[stage]
    for name, path, meta in (("native", geo_key, g_report), ("handover", policy_key, p_report)):
        check(info[name][path]["sha256"] == meta["sha256"], "input digest " + path)
    check(cfg["clock_sha256"] == g_report["sha256"] and cfg["at"] == at and cfg["mode"] == "live", "source")
    check(cfg["stage"] == stage and cfg["layout"] == size and cfg["group"] == group, "crossed cases")
    check(np.array_equal(g["friction"], p["friction"]), "friction")
    for name in FIELDS:
        check(
            np.array_equal(g[name][:, : at + 1], p[name][:, : at + 1]), "different starting history: " + name
        )
    check(np.array_equal(p["sample"][:, 0, :25], p["command"][:, at + 1 : at + 26]), "wrong policy chunk")
    check(np.all(p["held"][:, at] == (stage != "ready")), "entrance condition")
    return {"G": g, "P": p}, cfg, {geo_key: g_report["sha256"], policy_key: p_report["sha256"]}


FIELDS = ("state", "command", "jaw", "tip", "mesh", "held", "closed", "invalid", "range", "slew")
ARMS = [i for i in range(16) if i not in (7, 15)]


def replay(traces, cfg, code):
    import torch
    from pi1.fold_env import Session
    from pi1.cloth4090 import LiveCloth
    from evidence.fold_audit import check

    g = traces["G"]
    arm, grip = (traces[k] for k in code)
    at = cfg["at"]
    end = at + 25
    cmd = block(arm["command"], grip["command"], at)
    world = LiveCloth(16, seed=cfg["seed"], device="cuda:0", **cfg["scene"])
    session = Session(world, torch.from_numpy(g["state"][:, 0]).cuda())
    for j in range(1, at + 1, 25):
        session.apply(torch.from_numpy(g["command"][:, j : j + 25]).cuda())
    session.apply(torch.from_numpy(cmd).cuda())
    t = session.finish()
    t["friction"] = world.friction.cpu().numpy()
    check(np.array_equal(t["friction"], g["friction"]), "friction changed")
    # The geometric IK is used up to the cut and only through the last submitted geometric arm.
    t["ik_error"] = g["ik_error"][:, : at // 25 + int(code[0] == "G")].copy()
    for k in FIELDS:
        check(np.array_equal(t[k][:, : at + 1], g[k][:, : at + 1]), "wrong prefix " + k)
        if code in ("GG", "PP"):
            a = t[k][:, : end + 1]
            ref = arm[k][:, : end + 1]
            check(a.dtype == ref.dtype and a.tobytes() == ref.tobytes(), "anchor drift " + k)
    for k in ("command", "state"):
        for ref, cols in ((arm, ARMS), (grip, [7, 15])):
            actual = t[k][:, at + 1 : end + 1, cols]
            expected = ref[k][:, at + 1 : end + 1, cols]
            check(np.array_equal(actual, expected), "crossed component " + k)
    check(np.array_equal(t["closed"][:, : end + 1], grip["closed"][:, : end + 1]), "grip timing")
    check((t["command"][:, end + 1 :] == t["state"][:, end : end + 1]).all(), "actions during hold")
    check(t["state"].shape == (16, end + 31, 16) and not t["invalid"].any(), "step count or invalid")
    return t


def extension(mesh, scene):
    a = np.zeros(mesh.shape[:2])
    for axis, name in ((2, "length"), (3, "width")):
        edges = np.diff(mesh.astype(np.float64), axis=axis)
        ratio = np.linalg.norm(edges, axis=-1).max(axis=(2, 3)) * (mesh.shape[axis] - 1) / scene[name]
        a = np.maximum(a, ratio - 1)
    return a


def score(t, cfg):
    from pi1.fold_env import fold_scores
    from evidence.fold_quality import quality
    from evidence.fold_audit import check
    from evidence.appearance_witness import verify_rows, final_shape

    scene = cfg["scene"]
    at = cfg["at"]
    end = at + 25
    window = slice(at + 1, end + 1)
    raw = t["command"][:, 1 : end + 1].reshape(16, end // 25, 25, 16)
    report = dict(config=cfg, rows=fold_scores(t, scene["width"], scene["length"]))
    rows = quality(dict(t, sample=raw), report)
    checks = verify_rows(t, rows)
    stretch = extension(t["mesh"][:, window], scene)
    gaps, _ = final_shape(t["mesh"][:, end])
    for i, r in enumerate(rows):
        if at != 275:
            del r["screen"], r["strict"]
        h = t["held"][i]
        delta = submitted_events(h, t["closed"][i], at)
        both = h[window].all(axis=1)
        peak = int(stretch[i].argmax())
        joint = np.flatnonzero(both)
        held_peak = None if not len(joint) else int(joint[stretch[i, joint].argmax()])
        check(delta["carried"] == h[at].tolist() and delta["end_held"] == h[end].tolist(), "grip attribution")
        r.update(
            group=cfg["group"],
            stage=cfg["stage"],
            at=at,
            delta=delta,
            gained_pair=delta["first_new_pair"] is not None,
            retained=bool(h[at : end + 1].all()),
            end_both=bool(h[end].all()),
            end_free=bool(not h[end].any()),
            end_open=bool(not t["closed"][i, end].any()),
            free_by_two=bool(h[at].all() and not h[at + 2].any()),
            both_steps=int(both.sum()),
            at_end_mm=float(gaps[i]),
            block_stretch=float(stretch[i, peak]),
            peak_at=at + 1 + peak,
            held_stretch=None if held_peak is None else float(stretch[i, held_peak]),
            held_peak_at=None if held_peak is None else at + 1 + held_peak,
            first_step_stretch=float(stretch[i, 0]),
            below_mm=float(max(0, -1000 * t["tip"][i, window, :, 2].min())),
            action_range=int(t["range"][i, window].sum()),
            action_slew=int(t["slew"][i, window].sum()),
        )
    return rows, checks


def describe(rows):
    fields = (
        "gained_pair",
        "retained",
        "end_both",
        "end_free",
        "end_open",
        "free_by_two",
    )
    if rows[0]["at"] == 275:
        fields += ("screen", "strict")
    counts = {k: sum(bool(r[k]) for r in rows) for k in fields}
    for k in ("first_step_stretch", "block_stretch", "held_stretch", "below_mm"):
        values = [r[k] for r in rows if r[k] is not None]
        counts[k + "_n"] = len(values)
        counts[k + "_over"] = sum(v > (2 if k == "below_mm" else 0.15) for v in values)
    for k in ("at_end_mm", "pair_mm", "block_stretch", "both_steps"):
        counts[k + "_median"] = float(np.median([r[k] for r in rows]))
    return dict(n=len(rows), **counts)


def contrast(groups):
    """In order GG, GP, PG, PP, the first letter owns the seven joints per arm."""
    from evidence.fold_audit import check

    def column(key):
        return np.array([[r[key] for r in rows] for rows in groups], dtype=float)

    ids = [[(r["group"], r["index"], r["at"]) for r in rows] for rows in groups]
    check(
        len(ids) == 4
        and len(ids[0]) > 0
        and len(ids[0]) == len(set(ids[0]))
        and all(a == ids[0] for a in ids[1:]),
        "mispaired rows",
    )
    result = {}
    fields = (
        "end_both",
        "end_open",
        "first_step_stretch",
        "block_stretch",
        "at_end_mm",
        "pair_mm",
    )
    if groups[0][0]["at"] == 275:
        fields += ("strict",)
    for key in fields:
        gg, gp, pg, pp = column(key)
        result[key] = {
            label: float(np.mean(values))
            for label, values in [
                ("grip_given_G", gp - gg),
                ("grip_given_P", pp - pg),
                ("arm_given_G", pg - gg),
                ("arm_given_P", pp - gp),
                ("interaction", pp - pg - gp + gg),
            ]
        }
    return result


def run(folder, *, verify):
    import json
    from collections import defaultdict
    from hashlib import sha256
    import torch
    from evidence.appearance_offline import write_json
    from evidence.appearance_ledger import identical
    from evidence.fold_audit import check

    dest = folder / "first-block"
    if verify:
        prior = json.loads((dest / "scores.json").read_text())
    else:
        dest.mkdir(exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    check("4090" in torch.cuda.get_device_name(), "expected 4090")
    info = {
        key: json.loads((folder / (key + ".json")).read_text())["checks"] for key in ("native", "handover")
    }
    records = defaultdict(list)
    proofs = {}
    contrasts = {}
    codes = ("GG", "GP", "PG", "PP")
    for size in ("vary", "large"):
        for stage in ("ready", "carry", "release"):
            case = f"{size}.{stage}"
            for group in ("O", "P"):
                traces, cfg, digests = sources(folder, info, group, size, stage)
                for code in codes:
                    key = f"{case}.{code}"
                    path = dest / f"{group}.{key}.npz"
                    t = replay(traces, cfg, code)
                    rows, witness = score(t, cfg)
                    records[key].extend(rows)
                    if not path.exists():
                        check(not verify, "original missing")
                        temp = path.with_suffix(".partial.npz")
                        with temp.open("xb") as f:
                            np.savez_compressed(f, **t)
                        temp.rename(path)
                    with np.load(path, allow_pickle=False) as z:
                        identical(t, dict(z))
                    proofs[path.name] = dict(
                        source=digests, witness=witness, sha256=sha256(path.read_bytes()).hexdigest()
                    )
                    print(
                        path.stem,
                        "retained / free at chunk end:",
                        *(sum(r[k] for r in rows) for k in ("retained", "end_free")),
                        flush=True,
                    )
            contrasts[case] = contrast([records[f"{case}.{code}"] for code in codes])
    check(len(records) == 24 and all(len(rows) == 32 for rows in records.values()), "missing trajectories")
    check(set(proofs) == {p.name for p in dest.glob("*.npz")} and len(proofs) == 48, "batch set")
    result = dict(
        summary={k: describe(rows) for k, rows in records.items()},
        contrast=contrasts,
        checks=proofs,
        rows=dict(records),
    )
    if verify:
        check(result == prior, "score drift")
        write_json(
            dest / "replay.json",
            dict(
                batches=len(proofs),
                rows=768,
                arrays_and_scores=True,
                score_sha256=sha256((dest / "scores.json").read_bytes()).hexdigest(),
            ),
        )
    else:
        write_json(dest / "scores.json", result)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with torch.inference_mode():
        run(args.folder, verify=args.verify)

"""Offline right-wrist counterfactuals. Never supply these images to a controller."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from evidence.fold_audit import check
from evidence.fold_data import SIDES, SOURCES, TASK, validate
from evidence.fold_regions import prior, regions
from evidence.fold_wrists import digest
from evidence.openarm_replay import ensure_file
from evidence.wrist_timing import recordings, render, REFS

GROUPS = ("fingers", "yellow_edge", "yellow_interior", "rest")
MODES = [f"right_{i:04b}" for i in range(16)] + ["recorded", "restore_left", "sim_right", "sim_right_center"]
EXTRA = json.loads(Path(__file__).with_name("appearance_sources.json").read_text())


def yellow(rgb):
    # CPU copy of the study's fixed classification, without requiring Warp for unit tests.
    r, g, b = rgb.float().unbind(-1)
    return (r > 125) & (g > 135) & (g - b > 74) & (r - b > 60) & ((g - r).abs() < 82)


def _dilate(mask, radius):
    return F.max_pool2d(mask[None].float(), 2 * radius + 1, 1, radius)[0].bool()


def factorial(real, sim, gap):
    """Compose independent bit masks. gap is the recorded right jaw opening in metres."""
    if not 0 <= gap <= 0.088001:
        raise ValueError("invalid opening")
    ref = regions(sim, real, 1)
    rgb = torch.stack([real[1], sim[1]])
    y, x = torch.meshgrid(torch.arange(240), torch.arange(320), indexing="ij")
    region = (y >= 110) & ((x - 161).abs() <= 14 + 0.36 * (y - 114) + 700 * gap)
    dark = (rgb.amax(-1) < 85).any(0) & region
    finger = _dilate(dark[None], 2)[0]
    cloth = yellow(rgb)
    edge = (_dilate(cloth, 4) & _dilate(~cloth, 4)).any(0)
    bits = torch.where(finger, 1, torch.where(edge, 2, torch.where(cloth.any(0), 4, 8)))
    roi = (slice(72, 168), slice(112, 208))
    labels = bits[roi].byte()
    out = sim.repeat(16, 1, 1, 1, 1)
    replace = (labels[None] & torch.arange(16)[:, None, None]) != 0
    out[:, 1, 72:168, 112:208] = torch.where(replace[..., None], real[1][roi], sim[1][roi])
    check(torch.equal(out[15], ref[1]) and torch.equal(out[0], sim), "incomplete intervention")
    return out, labels


def all_records(root, fetch=False):
    import pyarrow.parquet as pq

    path, rec = recordings(root, fetch)
    for k in ("repo", "revision"):
        check(EXTRA[k] == SOURCES["data"][k], "source revision")
    for name, spec in EXTRA["files"].items():
        url = f"https://huggingface.co/{EXTRA['repo']}/resolve/{EXTRA['revision']}/{name}"
        ensure_file(path / name, spec, url if fetch else None)
    table = pq.read_table(path / "meta/episodes/chunk-000/file-000.parquet")
    for e, m in enumerate(table.slice(36, 32).to_pylist(), 36):
        check((m["episode_index"], m["data/chunk_index"], m["data/file_index"]) == (e, 0, e), "episode order")
        data = pq.read_table(path / f"data/chunk-000/file-{e:03d}.parquet")

        def field(k):
            return torch.tensor(data[k].to_pylist())

        q, a = field("observation.state"), field("action")
        validate(q, a, field("frame_index"), field("timestamp"))
        check(
            len(q) == m["length"]
            and (field("episode_index") == e).all()
            and (field("task_index") == 0).all()
            and torch.equal(field("index"), torch.arange(m["dataset_from_index"], m["dataset_to_index"])),
            "episode",
        )
        rec.append((q, a, m))
    check(len(rec) == 68, "missing records")
    return path, rec


def decode(path, rec, keys):
    """Yield frames in exactly the supplied order, using each MP4's own clock."""
    import av
    from fractions import Fraction
    from collections import defaultdict

    check(len(keys) == len(set(keys)) > 0, "ambiguous frames")
    out = torch.empty((len(keys), 2, 480, 640, 3), dtype=torch.uint8)
    pts = np.zeros((len(keys), 2, 2), np.int64)
    for s, side in enumerate(SIDES):
        label = "videos/observation.images." + side
        files = defaultdict(dict)
        for j, (e, t) in enumerate(keys):
            q, _, m = rec[e]
            k = m[label + "/file_index"]
            at = m[label + "/from_timestamp"] * 30 + t
            check(
                m[label + "/chunk_index"] == 0
                and 0 <= t < len(q)
                and abs(at - round(at)) < 1e-3
                and round(at) not in files[k]
                and at / 30 < m[label + "/to_timestamp"],
                "wrist timestamp",
            )
            files[k][round(at)] = j
            pts[j, s] = [k, round(at)]
        for k, order in files.items():
            with av.open(str(path / label / f"chunk-000/file-{k:03d}.mp4")) as vid:
                vid.streams.video[0].thread_type = "AUTO"
                for f, frame in enumerate(vid.decode(video=0)):
                    check(
                        frame.pts * frame.time_base == Fraction(f, 30)
                        and (frame.width, frame.height) == (640, 480),
                        "unexpected stream",
                    )
                    if f in order:
                        out[order.pop(f), s] = torch.from_numpy(frame.to_ndarray(format="rgb24"))
                    if not order:
                        break
            check(not order, "missing frame")
    return out, pts


def downsample(rgb):
    return torch.cat(
        [x.reshape(len(x), 2, 240, 2, 320, 2, 3).float().mean((3, 5)).round().byte() for x in rgb.split(16)]
    )


def queries(rec):
    from evidence.fold_wrists import windows

    ids = []
    for e, (q, _, _) in enumerate(rec):
        left, _, right, _ = windows(q)
        start = int(torch.where(q[:, 7] >= 0.012)[0][0])
        check(start >= 32 and start < left[1] + 13 and start != right[1] + 13, "left opening")
        check(q[start - 32, 7] <= 0.007 and q[start - 13, 7] <= 0.007, "initial gripper state")
        for event, t in enumerate((start, left[1] + 13, right[1] + 13)):
            for lead in (13, 32) if event == 0 else (13,):
                check(t - lead >= 0 and t - lead + 25 < len(q), "window")
                ids.append([e, event, t - lead, lead, start - (right[1] + 13)])
    return np.array(ids)


def raw_clock(root, rec, ids):
    import pyarrow.parquet as pq

    d = REFS["raw"]
    path = root / d["repo"].split("/")[-1] / next(iter(d["files"]))
    devs = ["camera.left", "camera.right", "camera.top", "feetech"]
    keys = [
        "episode_index",
        "frame_index",
        "observation.feetech.left_normalized",
        "observation.feetech.right_normalized",
        "observation.sync.target_time_ns",
    ] + [f"observation.{d}.{k}" for d in devs for k in ("sample_time_ns", "sequence", "healthy")]
    n = sum(len(q) + 1 for q, _, _ in rec)
    table = pq.read_table(path, columns=keys).slice(0, n)
    data = {k: np.asarray(table[k]) for k in keys}
    check(all((data[k] == 1).all() for k in keys if k.endswith(".healthy")), "unhealthy")
    starts = []
    pos = 0
    for e, (q, a, m) in enumerate(rec):
        starts.append(pos)
        end = pos + len(q) + 1
        check(
            (data["episode_index"][pos:end] == e).all()
            and np.array_equal(data["frame_index"][pos:end], np.arange(len(q) + 1)),
            "grouping",
        )
        check(
            np.array_equal(
                np.stack([data[k][pos:end] for k in keys[2:4]], 1) * 0.088,
                np.vstack([q.numpy(), a[-1:].numpy()])[:, [7, 15]],
            ),
            "gripper scale",
        )
        pos = end
    selected = np.array([starts[e] + t for e, _, t, _, _ in ids])
    return np.column_stack([selected, *[data[k][selected] for k in keys[4:]]])


def material(root, old, fetch=False):
    ref, a = prior(old / "pass1")
    path, rec = all_records(root, fetch)
    ids = queries(rec)
    check(np.array_equal(ids[:144, :4], a["ids"][:, :4]), "reference timing")
    state = np.stack([rec[e][0][t].numpy() for e, _, t, _, _ in ids])
    target = np.stack([rec[e][1][t : t + 25].numpy() for e, _, t, _, _ in ids])
    check(np.array_equal(state[:144], a["state"]) and np.array_equal(target[:144], a["target"]), "targets")
    seeds = np.arange(65100000, 65100000 + len(ids) * 4).reshape(-1, 4)
    seeds[:144] = a["seeds"]
    check(np.unique(seeds).size == seeds.size, "noise collision")
    clocks = raw_clock(root, rec, ids)
    rgb, pts = decode(path, rec, [(int(e), int(t)) for e, _, t, _, _ in ids])
    real = downsample(rgb)
    sim = torch.cat([render(state[:144]), render(state[144:])])
    meta = dict(ids=ids, state=state, target=target, seeds=seeds, clock=clocks, pts=pts)
    return meta, real, sim, ref, a


def images(real, sim, gap):
    group, labels = factorial(real, sim, gap)
    right = regions(real, sim, 1)
    ctl = torch.stack([real, regions(sim, real, 0)[1], right[3], right[1]])
    return torch.cat([group, ctl]), labels


def hashes(images):
    return np.array([[digest(view) for view in pair] for pair in images], dtype="S64")


def query(worker, state, rgb, seeds):
    chunks, token, ms, peak = [], None, [], 0
    check(len(rgb) % 4 == 0 and len(seeds) == 4, "batch")
    for offset in range(0, len(rgb), 4):
        r = worker.predict(
            np.tile(state, (16, 1)),
            np.tile(rgb[offset : offset + 4], (4, 1, 1, 1, 1)),
            [TASK] * 16,
            np.repeat(seeds, 4).tolist(),
        )
        if token is None:
            token = r["tokens"][0]
        check((r["tokens"] == token).all(), "tokens")
        chunks.append(r["actions"].reshape(4, 4, 50, 16))
        ms.append(float(r["ms"]))
        peak = max(peak, int(r["peak_bytes"]))
    return np.concatenate(chunks, 1), token, ms, peak


def save(out, arrays, report):
    tmp = out.with_name(out.name + ".partial")
    tmp.mkdir(parents=True)
    f = tmp / "samples.npz"
    np.savez_compressed(f, **arrays)
    report.update(
        sha256=sha256(f.read_bytes()).hexdigest(), digests={k: digest(v) for k, v in arrays.items()}
    )
    (tmp / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    prior(tmp)
    tmp.rename(out)


def execute(worker, pack, out):
    meta, real, sim, ref, old = pack
    check(worker.meta == ref["model"], "policy version")
    for name, start, end in [("original", 0, 144), ("extra", 144, 272)]:
        idx = [j for j in range(start, end) if meta["ids"][j, 1] == 0]
        dest = out / name
        a = {k: v[idx] for k, v in meta.items()}
        if dest.exists():
            r, x = prior(dest)
            check(
                r["model"] == worker.meta
                and r["modes"] == MODES
                and all(np.array_equal(x[k], a[k]) for k in a),
                "incompatible completed batch",
            )
            continue
        view, masks, preds, tokens, timings, peaks = [], [], [], [], [], []
        start_time = time.perf_counter()
        for row, j in enumerate(idx):
            rgb, lab = images(real[j], sim[j], float(meta["state"][j, 15]))
            h = hashes(rgb.numpy())
            pred, tok, ms, peak = query(worker, meta["state"][j], rgb.numpy(), meta["seeds"][j])
            if j < 144:
                k = [0, 15, 16, 17, 18]
                o = [9, 11, 0, 10, 8]
                check(
                    np.array_equal(h[k], old["views"][j, o])
                    and np.array_equal(tok, old["tokens"][j])
                    and np.array_equal(pred[:, k], old["prediction"][j][:, o]),
                    "prior counterfactual",
                )
            view.append(h)
            masks.append(lab.numpy())
            preds.append(pred)
            tokens.append(tok)
            timings.extend(ms)
            peaks.append(peak)
            if row % 8 == 7 or row == 0:
                print(name, row + 1, len(idx), round(sum(timings) * 0.001, 2), "s", flush=True)
        a.update(
            views=np.stack(view), mask=np.stack(masks), prediction=np.stack(preds), tokens=np.stack(tokens)
        )
        report = dict(
            model=worker.meta,
            modes=MODES,
            groups=GROUPS,
            wall_s=time.perf_counter() - start_time,
            batch_ms=timings,
            peak_bytes=max(peaks),
            n=len(idx) * len(MODES) * 4,
        )
        save(dest, a, report)


@torch.inference_mode()
def main():
    from evidence.fold_policy import Client

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "old", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    pack = material(args.root, args.old, args.fetch)
    check("4090" in torch.cuda.get_device_name(0), "wrong card")
    print("source rows verified", len(pack[0]["ids"]), flush=True)
    with Client(args.root) as worker:
        execute(worker, pack, args.out)


if __name__ == "__main__":
    main()

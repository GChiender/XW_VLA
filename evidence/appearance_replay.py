"""Matched render and resolution diagnostics under the exact PA1 states and noise."""

import argparse
from pathlib import Path
from hashlib import sha256
import time

import numpy as np
import torch

from evidence.appearance_camera import Camera, MODES
from evidence.appearance_regions import all_records, decode, downsample, hashes, material, query, save, yellow
from evidence.fold_audit import check, verify
from evidence.fold_data import TASK
from evidence.fold_loop import demonstration, SCENES
from evidence.fold_policy import Client
from evidence.fold_regions import prior
from evidence.wrist_timing import render
from pi1.cloth4090 import LiveCloth
from pi1.fold_arm import FoldArm

LABELS = [*MODES, "recorded320", "recorded640"]


def compare(real, virtual):
    """Yellow overlap counts and centre absolute error per view."""
    a, b = yellow(real), yellow(virtual)
    region = (..., slice(72, 168), slice(112, 208), slice(None))
    return torch.stack(
        [
            (a & b).sum((-2, -1)),
            (a | b).sum((-2, -1)),
            a.sum((-2, -1)).expand_as(b.sum((-2, -1))),
            b.sum((-2, -1)),
            (real[region].float() - virtual[region]).abs().mean((-3, -2, -1)),
        ],
        -1,
    ).numpy()


def inputs(root, old, base, geometry):
    meta, real, sim, ref, earlier = material(root, old)
    path, rec = all_records(root)
    large, pts = decode(path, rec, [(int(e), int(t)) for e, _, t, _, _ in meta["ids"]])
    check(np.array_equal(pts, meta["pts"]) and torch.equal(real, downsample(large)), "image clock")
    anchors = render(prior(base / "regions")[1]["state"])
    for j, (e, event, *_) in enumerate(meta["ids"][:40]):
        if event:
            sim[j] = anchors[4 * e + 2 * (event - 1)]
    cameras = [Camera(geometry, m, "cuda:0") for m in MODES]
    return meta, real, large, sim, cameras, ref, earlier


def projections(cameras, states):
    q = torch.from_numpy(states).cuda()
    cloth = LiveCloth(len(q), seed=712457, device="cuda:0", **SCENES["flat"])
    tip, rot = FoldArm().forward(q)
    return torch.stack([cam(cloth.mesh, tip, rot, q[:, [7, 15]]).cpu() for cam in cameras], dim=1)


def recorded(worker, state, seeds, images):
    n = len(state)
    check(n == 4 and seeds.shape == (4, 4), "bad record block")
    reply = worker.predict(
        np.repeat(state, 4, axis=0),
        np.repeat(images.numpy(), 4, axis=0),
        [TASK] * 16,
        seeds.reshape(-1).tolist(),
    )
    tok = reply["tokens"].reshape(n, 4, -1)
    check(np.all(tok == tok[:, 0:1]), "inconsistent conditioning")
    return reply["actions"].reshape(n, 4, 50, 16), tok[:, 0], float(reply["ms"]), int(reply["peak_bytes"])


def run(worker, pack, pa1, output, geometry):
    meta, real, large, sim, cameras, ref, earlier = pack
    check(worker.meta == ref["model"], "model mismatch")
    for name, i, j in [("original", 0, 144), ("extra", 144, 272)]:
        before = time.perf_counter()
        r, contrast = prior(pa1 / name)
        out = output / name
        a = {k: v[i:j] for k, v in meta.items()}
        check(
            r["model"] == worker.meta
            and all(np.array_equal(v[a["ids"][:, 1] == 0], contrast[k]) for k, v in a.items()),
            "PA1 mismatch",
        )
        sha = sha256(geometry.read_bytes()).hexdigest()
        if out.exists():
            cfg, prev = prior(out)
            check(
                cfg["model"] == worker.meta
                and cfg["geometry"] == sha
                and cfg["modes"] == LABELS
                and all(np.array_equal(prev[k], v) for k, v in a.items()),
                "bad restart",
            )
            continue
        synth = projections(cameras, a["state"])
        no_override = 40 if i == 0 else 0
        check(torch.equal(synth[no_override:, 0], sim[i + no_override : j]), "old renderer")
        synth[:, 0] = sim[i:j]
        view, pred, tokens, times, peak, metrics = [], [], [], [], [], []
        for t in range(0, j - i, 4):
            sl = slice(t, t + 4)
            rs = slice(i + t, i + t + 4)
            recs = []
            for clips in [real, large]:
                p, tk, ms, mem = recorded(worker, a["state"][sl], a["seeds"][sl], clips[rs])
                recs.append((p, tk))
                times.append(ms)
                peak.append(mem)
            for b in range(4):
                k = t + b
                m = k + i
                row = synth[k]
                images = row.numpy()
                h = np.vstack(
                    [hashes(images), hashes(real[m : m + 1].numpy()), hashes(large[m : m + 1].numpy())]
                )
                p, tk, ms, mem = query(worker, a["state"][k], images, a["seeds"][k])
                check(all(np.array_equal(tk, toks[b]) for _, toks in recs), "changed tokens")
                p = np.concatenate([p, *[v[b, :, None] for v, _ in recs]], 1)
                if i == 0:
                    check(
                        np.array_equal(h[[0, 8]], earlier["views"][k, [9, 0]])
                        and np.array_equal(p[:, [0, 8]], earlier["prediction"][k][:, [9, 0]])
                        and np.array_equal(tk, earlier["tokens"][k]),
                        "previous benchmark",
                    )
                if b < 2:
                    u = (t // 4) * 2 + b
                    check(
                        np.array_equal(h[[0, 8]], contrast["views"][u, [0, 16]])
                        and np.array_equal(p[:, [0, 8]], contrast["prediction"][u][:, [0, 16]]),
                        "PA1 control",
                    )
                view.append(h)
                metrics.append(compare(real[m], row))
                pred.append(p)
                tokens.append(tk)
                peak.append(mem)
                times.extend(ms)
            if t % 16 == 0 or t + 4 == j - i:
                print(name, t + 4, j - i, "model seconds", round(sum(times) / 1000, 1), flush=True)
        a.update(
            views=np.stack(view), prediction=np.stack(pred), tokens=np.stack(tokens), pixels=np.stack(metrics)
        )
        report = dict(
            model=worker.meta,
            modes=LABELS,
            geometry=sha,
            n=4 * (j - i) * len(LABELS),
            batch_ms=times,
            peak_bytes=max(peak),
            wall_s=time.perf_counter() - before,
            pixels=["intersection", "union", "real", "synth", "centre_mae"],
        )
        save(out, a, report)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "old", "base", "folder"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--output", default="camera")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    check("RTX 4090" in torch.cuda.get_device_name(0), "wrong GPU")
    if args.demo:
        dest = args.folder / "demo"
        if not dest.exists():
            tmp = dest.with_suffix(".partial")
            demonstration(all_records(args.root)[1], tmp)
            print(verify(tmp, True))
            tmp.rename(dest)
        else:
            print(verify(dest, True))
        return
    geo = args.folder / "geometry.json"
    pack = inputs(args.root, args.old, args.base, geo)
    print("source rows", len(pack[0]["ids"]), flush=True)
    with Client(args.root) as worker:
        run(worker, pack, args.folder / "regions", args.folder / args.output, geo)


if __name__ == "__main__":
    main()

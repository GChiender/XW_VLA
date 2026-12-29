"""PA4. One-clock resolution controls, separate shading and shape at two event types."""

import argparse
from pathlib import Path
from hashlib import sha256
from importlib.util import find_spec
import json
import time

from evidence.appearance_regions import all_records, decode, downsample, hashes, query, raw_clock, save
from evidence.fold_data import SOURCES, validate
from evidence.fold_regions import prior
from evidence.openarm_replay import ensure_file
import numpy as np
import torch

from evidence.fold_audit import check


def windows(records):
    out = []
    for e, (q, _, _) in enumerate(records):
        starts = torch.where(q[:, 7] >= 0.012)[0]
        check(len(starts) > 0, "never opened")
        begin = int(starts[0])
        close = []
        for j in (7, 15):
            w = q[:, j]
            edges = torch.where((w[1:] <= 0.007) & (w[:-1] > 0.007))[0]
            check(len(edges) > 0, "no closing transition")
            t = int(edges[0]) + 1
            check(
                t >= 13 and t + 12 < len(q) and (w[:t] >= 0.012).any() and (w[t - 13 : t] > 0.007).all(),
                "unclear start",
            )
            close.append(t)
        check(
            32 <= begin < close[0] and (q[begin - 13, 7] <= 0.007) and (q[begin - 32, 7] <= 0.007),
            "invalid left opening",
        )
        for event, step, lead in [(0, begin, 13), (0, begin, 32), (1, close[0], 13), (2, close[1], 13)]:
            out.append([e, event, step - lead, lead, begin - close[1]])
    return np.array(out)


def swap_center(base, donor, hand):
    out = base.clone()
    check(
        hand in (0, 1)
        and base.shape == donor.shape == (2, 480, 640, 3)
        and base.dtype == donor.dtype == torch.uint8,
        "aligned original RGB",
    )
    out[hand, 144:336, 224:416] = donor[hand, 144:336, 224:416]
    return out


LAYER_SHA = "0a86bcf218750efa80f208910595dc1921088c955e5ff766cd2129483c7d9f5e"
LAYERS = {"neither": 6, "outline": 7 | 8, "shade": 6 | 16, "full": 7}
LABELS = [
    *LAYERS,
    "recorded640",
    "restore_target",
    "restore_other",
    "replace_target",
    "base640",
    "mean640",
    "repeat_recorded",
    "repeat_full",
    "recorded320",
    "base320",
    "full320",
    "down_full",
]
INPUTS = json.loads(Path(__file__).with_name("contact_sources.json").read_text())


def layer(geo, mode, device, side=480):
    spec = find_spec("contact_projection")
    check(
        spec and sha256(Path(spec.origin).read_bytes()).hexdigest() == LAYER_SHA,
        "prepare calibrated layer patch",
    )
    from contact_projection import Camera

    cam = Camera(geo, "full" if mode in LAYERS else mode, device, side)
    if mode in LAYERS:
        cam.flags = LAYERS[mode]
    return cam


def records(root, fetch=False):
    import pyarrow.parquet as pq

    path, rec = all_records(root, fetch)
    for key in ("repo", "revision"):
        check(SOURCES["data"][key] == INPUTS[key], "changed dataset")
    for filename, spec in INPUTS["files"].items():
        url = f"https://huggingface.co/{INPUTS['repo']}/resolve/{INPUTS['revision']}/{filename}"
        ensure_file(path / filename, spec, url if fetch else None)
    table = pq.read_table(path / "meta/episodes/chunk-000/file-000.parquet")
    for e, m in enumerate(table.slice(68, 32).to_pylist(), 68):
        check((m["episode_index"], m["data/chunk_index"], m["data/file_index"]) == (e, 0, e), "episode order")
        data = pq.read_table(path / f"data/chunk-000/file-{e:03d}.parquet")

        def col(k):
            return torch.tensor(data[k].to_pylist())

        q, a = col("observation.state"), col("action")
        validate(q, a, col("frame_index"), col("timestamp"))
        check(
            (col("episode_index") == e).all()
            and len(q) == m["length"]
            and (col("task_index") == 0).all()
            and torch.equal(col("index"), torch.arange(m["dataset_from_index"], m["dataset_to_index"])),
            "alignment",
        )
        rec.append((q, a, m))
    check(len(rec) == 100, "missing episodes")
    return path, rec


def inputs(root, folder, fetch=False):
    path, rec = records(root, fetch)
    ids = windows(rec)
    state = np.stack([rec[e][0][t].numpy() for e, _, t, _, _ in ids])
    targets = np.stack([rec[e][1][t : t + 25].numpy() for e, _, t, _, _ in ids])
    times = raw_clock(root, rec, ids)
    seed = np.arange(70100000, 70100000 + 4 * 128).reshape(-1, 4)
    comparisons = []
    controls = []
    for name, sl in [("original", slice(None, 144)), ("extra", slice(144, 272))]:
        r, a = prior(folder / "camera" / name)
        check(
            all(
                np.array_equal(x[sl], a[k])
                for k, x in (("ids", ids), ("state", state), ("target", targets), ("clock", times))
            ),
            "PA2 state or timing",
        )
        controls.append(a["seeds"])
        comparisons.append((r, a))
    seeds = np.concatenate([*controls, seed])
    check(np.unique(seeds).size == seeds.size, "noise collision")
    # Do not trim episodes on the basis of observed action quality.
    idx = np.r_[0:40, 272:400]
    views, pts = decode(path, rec, [(int(e), int(t)) for e, _, t, _, _ in ids[idx]])
    original = comparisons[0][1]
    check(np.array_equal(pts[:40], original["pts"][:40]), "recording source")
    meta = dict(
        ids=ids[idx], state=state[idx], target=targets[idx], clock=times[idx], seeds=seeds[idx], pts=pts
    )
    check(np.stack([x[0]["model"] == comparisons[0][0]["model"] for x in comparisons]).all(), "policy change")
    return meta, views, comparisons[0]


def flat_views(geo, q, side, modes):
    from evidence.appearance_camera import Camera
    from evidence.fold_loop import SCENES
    from pi1.cloth4090 import LiveCloth
    from pi1.fold_arm import FoldArm

    q = torch.as_tensor(q, device="cuda:0")
    env = LiveCloth(len(q), seed=712457, device="cuda:0", **SCENES["flat"])
    args = (env.mesh, *FoldArm().forward(q), q[:, [7, 15]])
    images = {}
    for key in modes:
        if key in LAYERS:
            cam = layer(geo, key, "cuda:0", side)
        else:
            cam = Camera(geo, key, "cuda:0", side)
        images[key] = cam(*args, side=side).cpu()
        if key == "full":
            original = Camera(geo, "full", "cuda:0", side)(*args, side=side).cpu()
            check(torch.equal(images[key], original), "full view changed")
    if all(k in modes for k in LAYERS):
        for new, old in [("full", "outline"), ("shade", "neither")]:
            check((images[new] <= images[old]).all() and not torch.equal(images[new], images[old]), "shadow")
    return images


def generate(geo, q):
    # Keep the original batch shape through the camera translation matmul.
    # Only the first 40 observations receive new queries in this reference block.
    if len(q) == 144:
        upper = {k: v[:40].clone() for k, v in flat_views(geo, q, 480, (*LAYERS, "mean")).items()}
        upper["base"] = flat_views(geo, q[:40], 480, ("base",))["base"]
        lower = {k: v[:40].clone() for k, v in flat_views(geo, q, 240, ("base", "full")).items()}
        lower["down"] = downsample(upper["full"])
        return upper, lower
    check(len(q) == 128, "unexpected camera batch")
    modes = (*LAYERS, "base", "mean")
    upper, lower = {}, {}
    for side, labels, out in [(480, modes, upper), (240, ("base", "full"), lower)]:
        blocks = [flat_views(geo, x, side, labels) for x in np.array_split(q, 2 if len(q) > 64 else 1)]
        out.update({k: torch.cat([block[k] for block in blocks]) for k in labels})
    lower["down"] = downsample(upper["full"])
    return upper, lower


def match_old(base, geo, old, lower, upper):
    # The original first ten closures were rendered in their own batch.
    old40 = prior(base / "regions")[1]
    original = flat_views(geo, old["state"], 240, ("base", "full"))
    for k, x in original.items():
        check(torch.equal(x[:40], lower[k]), "render shape drift")
    for side, out in ((240, lower), (480, upper)):
        alt = flat_views(geo, old40["state"], side, ("base",))["base"]
        for j, (e, event, t, *_) in enumerate(old["ids"][:40]):
            if event:
                idx = 4 * e + 2 * (event - 1)
                check(np.array_equal(old40["state"][idx], old["state"][j]), "closure match")
                out["base"][j] = alt[idx]


def pairs(hi, lo, real, small, j, hand):
    rr = real[j]
    f = hi["full"][j]

    def nearest(frame):
        return frame.repeat_interleave(2, 1).repeat_interleave(2, 2)

    upper = torch.stack(
        [
            *[hi[k][j] for k in LAYERS],
            rr,
            swap_center(f, rr, hand),
            swap_center(f, rr, 1 - hand),
            swap_center(rr, f, hand),
            hi["base"][j],
            hi["mean"][j],
            nearest(small[j]),
            nearest(lo["full"][j]),
        ]
    )
    lower = torch.stack([small[j], lo["base"][j], lo["full"][j], lo["down"][j]])
    return upper.numpy(), lower.numpy()


def run(worker, pack, base, folder):
    meta, frames, (cfg, old) = pack
    geo = folder / "mount.json"
    check(cfg["model"] == worker.meta, "policy changed")
    for name, sl in (("dev", slice(0, 40)), ("fresh", slice(40, None))):
        path = folder / "contact" / name
        a = {k: v[sl] for k, v in meta.items()}
        if path.exists():
            proof, done = prior(path)
            check(
                proof["modes"] == LABELS
                and proof["model"] == worker.meta
                and proof["calibration"] == sha256(geo.read_bytes()).hexdigest()
                and all(np.array_equal(done[k], x) for k, x in a.items()),
                "restart mismatch",
            )
            continue
        real = frames[sl]
        small = downsample(real)
        hi, lo = generate(geo, old["state"] if name == "dev" else a["state"])
        if name == "dev":
            match_old(base, geo, old, lo, hi)
        print("rendered", name, len(real), flush=True)
        start = time.perf_counter()
        view, pred, tokens, elapsed, peak = [], [], [], [], []
        for j, (_, event, *_) in enumerate(a["ids"]):
            imgs = pairs(hi, lo, real, small, j, int(event == 2))
            results = [query(worker, a["state"][j], z, a["seeds"][j]) for z in imgs]
            p = np.concatenate([v[0] for v in results], 1)
            h = np.concatenate([hashes(z) for z in imgs])
            check(np.array_equal(results[0][1], results[1][1]), "resolution changed state")
            if name == "dev":
                ours, ref = [4, 12, 13, 14], [9, 8, 0, 6]
                check(
                    np.array_equal(h[ours], old["views"][j, ref])
                    and np.array_equal(p[:, ours], old["prediction"][j][:, ref])
                    and np.array_equal(results[0][1], old["tokens"][j]),
                    "PA2 anchors",
                )
            view.append(h)
            pred.append(p)
            tokens.append(results[0][1])
            for _, _, ms, mem in results:
                elapsed.extend(ms)
                peak.append(mem)
            if j == 0 or j % 8 == 7:
                print(name, j + 1, len(real), round(sum(elapsed) * 0.001, 1), "model s", flush=True)
        a.update(views=np.stack(view), prediction=np.stack(pred), tokens=np.stack(tokens))
        report = dict(
            model=worker.meta,
            modes=LABELS,
            calibration=sha256(geo.read_bytes()).hexdigest(),
            layer=LAYER_SHA,
            wall_s=time.perf_counter() - start,
            n=len(real) * 4 * len(LABELS),
            batch_ms=elapsed,
            peak_bytes=max(peak),
        )
        save(path, a, report)


@torch.inference_mode()
def main():
    from evidence.fold_policy import Client

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--check-images", action="store_true")
    args = p.parse_args()
    check("RTX 4090" in torch.cuda.get_device_name(), "GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    data = inputs(args.root, args.folder, args.fetch)
    if args.check_images:
        meta, frames, (_, old) = data
        geo = args.folder / "mount.json"
        hi, lo = generate(geo, old["state"])
        match_old(args.base, geo, old, lo, hi)
        small = downsample(frames[:40])
        for j, (_, event, *_) in enumerate(meta["ids"][:40]):
            h = np.concatenate([hashes(z) for z in pairs(hi, lo, frames, small, j, int(event == 2))])
            check(np.array_equal(h[[4, 12, 13, 14]], old["views"][j, [9, 8, 0, 6]]), "PA2 images")
        print("checked all 160 pairs of PA2 inputs")
        return
    with Client(args.root) as worker:
        run(worker, data, args.base, args.folder)


if __name__ == "__main__":
    main()

"""Regenerate camera inputs and check all paired counts separately from the scorers."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import torch
from evidence.fold_regions import prior
import numpy as np
from evidence.fold_audit import check


def distinct_views(views):
    check(views.ndim == 3 and views.shape[-1] == 2, "invalid camera views")
    for j in range(views.shape[1]):
        for k in range(j):
            check(not np.array_equal(views[:, j], views[:, k]), f"identical conditions {j}, {k}")


def hashes(pair):
    return [sha256(np.asarray(image).tobytes()).hexdigest().encode() for image in pair]


def replacement(background, donor, hand, radius):
    out = np.array(background, copy=True)
    h, w = out.shape[1:3]
    y, x = h // 2, w // 2
    key = (hand, slice(y - radius, y + radius), slice(x - radius, x + radius))
    out[key] = np.asarray(donor)[key]
    return out


def regions(real, virtual, mask):
    real = np.asarray(real)
    virtual = np.asarray(virtual)
    check(mask.shape == (96, 96) and np.isin(mask, [1, 2, 4, 8]).all(), "right tiles")
    expected = []
    for case in range(16):
        out = virtual.copy()
        for bit in (1, 2, 4, 8):
            if case & bit:
                y, x = np.where(mask == bit)
                out[1, 72 + y, 112 + x] = real[1, 72 + y, 112 + x]
        expected.append(hashes(out))
    expected.append(hashes(real))
    expected.append(hashes(replacement(virtual, real, 0, 48)))
    expected.append(hashes([real[0], virtual[1]]))
    expected.append(hashes(replacement(real, virtual, 1, 48)))
    return np.asarray(expected)


def check_early(root, old, base, folder):
    from evidence.appearance_replay import inputs, projections
    from evidence.appearance_regions import factorial

    meta, real, large, sim, cameras, _, _ = inputs(root, old, base, folder / "geometry.json")
    result = {}
    for name, sl in [("original", slice(0, 144)), ("extra", slice(144, 272))]:
        _, r = prior(folder / "regions" / name)
        _, c = prior(folder / "camera" / name)
        cs = projections(cameras, c["state"])
        cs[:, 0] = sim[sl]
        for z in (c, r):
            distinct_views(z["views"])
        j = 0
        for k, row in enumerate(range(sl.start, sl.stop)):
            check(np.array_equal(c["ids"][k], meta["ids"][row]), "clock")
            h = np.asarray([hashes(x) for x in [*cs[k], real[row], large[row]]])
            check(np.array_equal(h, c["views"][k]), "camera mismatch")
            if meta["ids"][row, 1] == 0:
                _, mask = factorial(real[row], sim[row], float(meta["state"][row, 15]))
                check(np.array_equal(r["mask"][j], mask.numpy()), "mask drift")
                wanted = regions(real[row], sim[row], r["mask"][j])
                check(np.array_equal(wanted, r["views"][j]), "region mismatch")
                j += 1
        check(j == len(r["ids"]), "incomplete region coverage")
        result[name] = dict(
            regions=int(np.prod(r["views"].shape[:2])),
            camera=int(np.prod(c["views"].shape[:2])),
            minimum_area_by_bit=[int((r["mask"] == i).sum((1, 2)).min()) for i in (1, 2, 4, 8)],
        )
    return result


def lower_resolution(pair):
    return np.rint(np.asarray(pair).reshape(2, 240, 2, 320, 2, 3).mean(axis=(2, 4))).astype(np.uint8)


def check_contact(root, base, folder):
    from evidence.appearance_contact import inputs, generate, match_old

    meta, views, (_, old) = inputs(root, folder)
    geo = folder / "mount.json"
    proof = {}
    for name, sl in (("dev", slice(0, 40)), ("fresh", slice(40, 168))):
        _, a = prior(folder / "contact" / name)
        distinct_views(a["views"])
        check(np.array_equal(meta["state"][sl], a["state"]), "fresh states")
        hi, lo = generate(geo, old["state"] if name == "dev" else a["state"])
        if name == "dev":
            match_old(base, geo, old, lo, hi)
        for j, real in enumerate(views[sl]):
            hand = int(a["ids"][j, 1] == 2)
            original = real.numpy()
            down = lower_resolution(original)
            clean = hi["full"][j].numpy()

            def doubled(img):
                return np.repeat(np.repeat(np.asarray(img), 2, 1), 2, 2)

            ordered = [hi[mode][j] for mode in ("neither", "outline", "shade", "full")]
            ordered.extend(
                [
                    original,
                    replacement(clean, original, hand, 96),
                    replacement(clean, original, 1 - hand, 96),
                    replacement(original, clean, hand, 96),
                    hi["base"][j],
                    hi["mean"][j],
                    doubled(down),
                    doubled(lo["full"][j]),
                    down,
                    lo["base"][j],
                    lo["full"][j],
                    lower_resolution(clean),
                ]
            )
            check(np.array_equal(np.array([hashes(x) for x in ordered]), a["views"][j]), "layer identity")
        proof[name] = dict(pairs=int(np.prod(a["views"].shape[:2])))
    return proof


def marginals(result, full):
    checked = 0
    for layout, comparisons in result["paired"].items():
        for mode, pairs in comparisons.items():
            for k, z in pairs.items():
                for direction, key in (("off", mode), ("on", full)):
                    score = result["summary"][layout + "." + key][k]
                    expected = score["n"] if isinstance(score, dict) else score
                    check(z[direction] == expected, "wrong paired denominator " + k)
                check(
                    z["off"] + z["gained"] == z["on"] + z["lost"] and z["pairs"] == 32, "inconsistent changes"
                )
                checked += 1
    return checked


@torch.inference_mode()
def main():
    from evidence.appearance_offline import write_json

    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "old", "base", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("part", choices=["early", "contact", "counts"])
    args = p.parse_args()
    f = args.folder
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.part == "early":
        result = check_early(args.root, args.old, args.base, f)
    elif args.part == "contact":
        result = check_contact(args.root, args.base, f)
    else:
        result = {}
        for key, mode in (("loop-summary", "full.live.0"), ("native", "full.480.live")):
            result[key] = marginals(json.loads((f / (key + ".json")).read_text()), mode)
    write_json(f / ("integrity-" + args.part + ".json"), result)
    print(result)


if __name__ == "__main__":
    main()

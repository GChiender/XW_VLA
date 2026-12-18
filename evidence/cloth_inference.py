"""Out-of-distribution input test only. The joint model cannot command these XYZ pins."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import torch

from evidence.vla4090 import CAMERAS, STATE, infer_rgb, load_bundle
from evidence.simweaver4090 import TASK, load_demos
from pi1.sim4090 import sightline


def views(rgb):
    # Spatial triptych on disk: body, left jaw, right jaw.
    if rgb.ndim != 3 or rgb.shape[1] != 3 * rgb.shape[0] or rgb.shape[2] != 3 or rgb.dtype != torch.uint8:
        raise ValueError("expected a packed RGB triptych")
    parts = rgb.permute(2, 0, 1).float().div(255).chunk(3, dim=2)
    return {name: img.contiguous().unsqueeze(0) for name, img in zip(CAMERAS, reversed(parts), strict=True)}


def inspect_dataset(path):
    import av
    import cv2

    meta, data = load_demos(path)
    b, t, d = data["state"].shape
    if not (
        d == 8
        and t == 80
        and data["valid"].shape == (b, t)
        and b == len(meta["episodes"])
        and data["valid"][:, :-1].all()
        and not data["valid"][:, -1].any()
        and not data["target"][:, -1].any()
        and torch.equal(data["target"][:, :-1], data["state"][:, 1:])
        and int(data["valid"].sum()) == meta["target_rows"]
    ):
        raise ValueError("state/target boundaries changed")
    bad_gray = 0
    for x in data["initial_rgb"].numpy():
        gray = cv2.cvtColor(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        bad_gray += int(sightline(gray) is None)
    picked = []
    for i, spec in enumerate(meta["episodes"]):
        filename = path / "rgb" / f"{i:04d}.mp4"
        if (
            spec["file"] != filename.relative_to(path).as_posix()
            or spec["frames"] != t
            or sha256(filename.read_bytes()).hexdigest() != spec["sha256"]
        ):
            raise ValueError(f"bad episode {i}")
        with av.open(str(filename)) as mp4:
            n = 0
            for j, f in enumerate(mp4.decode(video=0)):
                if (
                    f.pts * f.time_base != Fraction(j, 30)
                    or f.width != 3 * meta["side"]
                    or f.height != meta["side"]
                ):
                    raise ValueError("bad camera size or timestamp")
                if spec["scene"] < 5 and j in (0, 32, 79):
                    picked.append((i, j, torch.from_numpy(f.to_ndarray(format="rgb24"))))
                n += 1
            if n != t:
                raise ValueError("frame count mismatch")
    if len(picked) != 3 * min(5, meta["batch_per_seed"]) * len(meta["seeds"]):
        raise ValueError("missing camera observations")
    return picked, dict(
        demos=b,
        frames=b * t,
        labels=meta["target_rows"],
        mono_abstentions=bad_gray,
        source_sha256=meta["sha256"],
    )


@torch.inference_mode()
def probe(directory, root):
    selected, check = inspect_dataset(directory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bundle = load_bundle(root)
    state = bundle.stats[STATE + ".mean"]
    scale = bundle.stats["action.std"]
    if not (scale > 0).all():
        raise ValueError("invalid action standard deviations")
    samples = []
    for e, t, rgb in selected:
        imgs = views(rgb)
        row = e * 80 + t
        a, _ = infer_rgb(bundle, imgs, state, TASK, row, ("normal", "no_images", "empty_prompt"))
        # Pixel intervention preserves the pose and camera order, using identical noise.
        gray = {k: x.mean(dim=1, keepdim=True).expand_as(x) for k, x in imgs.items()}
        b, _ = infer_rgb(bundle, gray, state, TASK, row, ("normal", "no_images", "empty_prompt"))
        if a.shape != (3, 50, 16):
            raise ValueError("unexpected command shape")

        def delta(x, y):
            return float(((x - y).abs() / scale).mean())

        samples.append(
            dict(
                episode=e,
                frame=t,
                masked_rgb=delta(a[0], a[1]),
                empty_prompt=delta(a[0], a[2]),
                grayscale=delta(a[0], b[0]),
                masked_pixel_change=delta(a[1], b[1]),
            )
        )
    return dict(
        scope="synthetic OOD sensitivity only; no robot; no mapping of joint commands to pins",
        task=TASK,
        state="mean OpenArm reference joint vector",
        noise="414203 + 80*episode + frame",
        metric="mean absolute action difference / reference axis standard deviation, 50x16",
        checks=check,
        observations=len(samples),
        samples=samples,
        means={
            k: sum(x[k] for x in samples) / len(samples)
            for k in ("masked_rgb", "empty_prompt", "grayscale", "masked_pixel_change")
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = probe(args.dataset, args.root)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report["checks"], report["observations"], report["means"])

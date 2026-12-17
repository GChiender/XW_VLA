"""Trace and replay public SmolVLA prefix KV tensors on two paired times per recording."""

import argparse
import hashlib
import math
from pathlib import Path
from unittest.mock import patch

import torch

from evidence.openarm_smol import (
    LEAD,
    NOISE_SEED,
    SOURCES,
    load_policy,
    original_rgb,
    overlap,
    source_root,
    verified_root,
    write_report,
)
from pi1.openarm import STATE, read_recording

LABELS = ("fresh", "previous", "band_0", "band_1", "band_2", "band_3", "noise")
SHORT = (5, 2, 1)
SECOND_NOISE = 1731253
EPS = 5e-5


def selected_pairs(first, stop):
    if not 10 <= first < stop <= 50:
        raise ValueError("expected a subset of the evaluation episodes")
    lengths = SOURCES["extra"]["episode_lengths"]
    rows = []
    for episode in range(first, stop):
        start = sum(lengths[:episode])
        for offset in (90, 150):
            if offset + LEAD >= lengths[episode]:
                raise ValueError("missing paired observation")
            rows.append((episode, offset, start + offset, start + offset - 30))
    return rows


def cache_variants(source):
    """Rows zero and one are current and one second earlier. Replace both K and V."""
    if len(source) != 16:
        raise ValueError("expected the 16 selected layers")
    mixed = []
    for i, (k, v) in enumerate(source):
        if k.ndim != 4 or k.shape != v.shape or k.shape[0] != 2:
            raise ValueError("incompatible paired cache layout")
        idx = torch.tensor([int(m in ("previous", f"band_{i // 4}")) for m in LABELS])
        mixed.append((k[idx], v[idx]))
    return mixed


def integrate(noise, count, velocity):
    """Explicit noise-at-one forward Euler. Integrate one target interval to time zero."""
    if count <= 0:
        raise ValueError("need a positive step count")
    dt = -1.0 / count
    z = noise.clone()
    for i in range(count):
        time = torch.full((len(z),), 1.0 + i * dt, dtype=z.dtype, device=z.device)
        v = velocity(z, time)
        if v.shape != z.shape or not v.isfinite().all():
            raise ValueError("bad velocity field")
        z = z + dt * v
    return z


def check_cache(cache, layers):
    if len(cache.layers) != len(layers):
        raise ValueError("layer count changed during denoising")
    for layer, (k, v) in zip(cache.layers, layers, strict=True):
        if not torch.equal(layer.keys, k) or not torch.equal(layer.values, v):
            raise ValueError("prefix cache was not restored")


def check_batch(observed, noise, reference, mixed, replay):
    """Keep the two probe rows fixed. Vary batch width, then vary the neighbors only."""
    same = replay(observed, noise.repeat(2, 1, 1), 10)
    index = [0, 1] + [0] * (len(LABELS) - 2)
    padded = [(k[index], v[index]) for k, v in observed]
    wide = replay(padded, noise.repeat(len(index), 1, 1), 10)[:2]
    checks = dict(
        same_width_max=float((reference - same).abs().max()),
        expanded_width_max=float((reference - wide).abs().max()),
        other_rows_max=float((mixed[:2] - wide).abs().max()),
    )
    if any(not math.isfinite(x) or x > EPS for x in checks.values()):
        raise ValueError("unexpected dependence on batch composition")
    return checks


@torch.inference_mode()
def branch(bundle, images, states, task, index, scale, target, *, batch_check=False):
    """Capture one official pass, then replay the expert using those K/V pairs."""
    from transformers.cache_utils import DynamicCache

    policy, pre, post, _ = bundle
    batch = pre({**images, STATE: states, "task": [task] * 2})
    if batch.get("action") is not None or batch[STATE].shape != (2, 16):
        raise ValueError("observation-only paired batch expected")
    model = policy.model
    noise = torch.randn(1, 50, 32, generator=torch.Generator().manual_seed(NOISE_SEED + index))
    raw_step = model.denoise_step
    observed = []
    times = []
    masks = []

    def capture(**kwargs):
        cache = kwargs["past_key_values"]
        if not observed:
            observed.extend((x.keys.clone(), x.values.clone()) for x in cache.layers)
            masks.append(kwargs["prefix_pad_masks"].clone())
        times.append(float(kwargs["timestep"][0]))
        y = raw_step(**kwargs)
        check_cache(cache, observed)
        return y

    policy.reset()
    with patch.object(model, "denoise_step", capture):
        reference = post(policy.predict_action_chunk(batch, noise=noise.repeat(2, 1, 1)))
    if reference.shape != (2, 50, 16) or len(times) != 10 or not torch.equal(masks[0][0], masks[0][1]):
        raise ValueError("official prediction dimensions or prefix masks changed")
    if not all(k.shape == v.shape == observed[0][0].shape for k, v in observed):
        raise ValueError("unexpected cache shape")
    torch.testing.assert_close(torch.tensor(times), torch.arange(10, 0, -1) / 10)

    def replay(layers, start, steps):
        cache = DynamicCache()
        for i, (k, v) in enumerate(layers):
            cache.update(k.clone(), v.clone(), i)
        mask = masks[0][:1].expand(len(start), -1)

        def f(x, t):
            out = raw_step(prefix_pad_masks=mask, past_key_values=cache, x_t=x, timestep=t)
            check_cache(cache, layers)
            return out

        return post(integrate(start, steps, f)[:, :, :16])

    starts = noise.repeat(len(LABELS), 1, 1)
    starts[-1] = torch.randn(50, 32, generator=torch.Generator().manual_seed(SECOND_NOISE + index))
    new = replay(cache_variants(observed), starts, 10)
    diff = (reference - new[:2]).abs()
    if not torch.isfinite(diff).all() or diff.max() > EPS:
        raise ValueError(f"official and replayed predictions diverged: {float(diff.max())}")
    rows = dict(zip(LABELS, new, strict=True))
    current = [(k[:1], v[:1]) for k, v in observed]
    for steps in SHORT:
        rows[f"steps_{steps}"] = replay(current, noise, steps)[0]
    details = {}
    for key, y in rows.items():
        details[key] = dict(
            error=float(((y[LEAD] - target).abs().double() / scale).mean()),
            change=float(((y[LEAD] - new[0, LEAD]).abs().double() / scale).mean()),
            chunk_change=float(((y - new[0]).abs().double() / scale).mean()),
        )
    result = dict(
        shape=list(observed[0][0].shape[1:]),
        dtype=str(observed[0][0].dtype),
        kv_bytes=sum(x[0].numel() * x.element_size() for pair in observed for x in pair),
        valid_tokens=int(masks[0][0].sum()),
        steps=times,
        max_error=float(diff.max()),
        official_sha256=hashlib.sha256(reference.numpy()).hexdigest(),
        scores=details,
    )
    if batch_check:
        result["batch_check"] = check_batch(observed, noise, reference, new, replay)
    return result


def run(args):
    import lerobot
    import transformers

    torch.set_num_threads(4)
    torch.manual_seed(NOISE_SEED)
    torch.use_deterministic_algorithms(True)
    ref = read_recording(verified_root(args.root, "handover", args.fetch), "handover")
    root = source_root(args.root, "extra", args.fetch)
    full = read_recording(root, "handover")
    overlap(ref, full)
    bundle = load_policy(
        source_root(args.root, "policy", args.fetch), source_root(args.root, "processor", args.fetch), ref
    )
    scale = ref.rows["action"].amax(0) - ref.rows["action"].amin(0)
    result = dict(
        protocol=dict(
            revisions={k: v["revision"] for k, v in SOURCES.items()},
            torch=str(torch.__version__),
            lerobot=lerobot.__version__,
            transformers=transformers.__version__,
            noise=[NOISE_SEED, SECOND_NOISE],
            rgb_sha256=full.report["rgb_sha256"],
            layers=16,
            step=LEAD,
            scale=scale.tolist(),
        ),
        rows=[],
    )
    pairs = selected_pairs(args.first, args.stop)
    ticks = [(ep, t, tick) for ep, off, now, old in pairs for t, tick in ((old, off - 30), (now, off))]
    frames = original_rgb(root, full, ticks)
    for episode, offset, now, old in pairs:
        ta, a = next(frames)
        tb, b = next(frames)
        if (ta, tb) != (old, now):
            raise ValueError("image timestamps out of order")
        images = {k: torch.cat((b[k], a[k])) for k in b}
        entry = branch(
            bundle,
            images,
            full.rows[STATE][[now, old]],
            full.report["task"],
            now,
            scale,
            full.rows["action"][now + LEAD],
            batch_check=args.check_batch,
        )
        result["rows"].append(dict(episode=episode, offset=offset, index=now, **entry))
        write_report(args.out, result)
        print(f"episode {episode} frame {offset}, max delta {entry['max_error']:.3g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first", type=int, default=10)
    parser.add_argument("--stop", type=int, default=50)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--check-batch", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output path to preserve prior complete rows")
    run(args)


if __name__ == "__main__":
    main()

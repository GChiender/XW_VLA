"""Fixed nonparametric controls at the exact observation rows scored for SmolVLA."""

import argparse
from hashlib import sha256
from pathlib import Path

import torch

from evidence.openarm_replay import SOURCES as DATA, verified_root
from evidence.openarm_smol import LEAD, SOURCES, overlap, source_root, summarize, windows, write_report
from evidence.vision_probe import MODEL, embed, high_resolution, load_encoder
from pi1.openarm import STATE, read_recording
from pi1.retrieval import distances


def motion_pairs(states, rows):
    """A half-second backward difference is available only within a demonstration."""
    ticks = torch.tensor([t for _, t, _ in rows])
    valid = torch.tensor([offset >= LEAD for _, _, offset in rows])
    current = states[ticks]
    delta = torch.zeros_like(current)
    delta[valid] = current[valid] - states[ticks[valid] - LEAD]
    return current, delta, valid


def select(pos, delta, valid, features, n):
    """Choose reference indices without access to target actions or switch labels."""
    if (
        not 0 < n < len(pos)
        or delta.shape != pos.shape
        or valid.shape != (len(pos),)
        or valid.dtype != torch.bool
        or features.ndim != 3
        or features.shape[:2] != (len(pos), 3)
        or not valid[:n].any()
        or any(not x.isfinite().all() for x in (pos, delta, features))
    ):
        raise ValueError("inconsistent or missing reference/query observations")
    state = distances(pos[:n], pos[n:])
    image = sum(distances(k[:n], k[n:]) for k in features.unbind(1)) / 3
    chosen = {"images": image.argmin(1)}
    keep = valid[:n].nonzero().flatten()
    query = valid[n:]
    motion = distances(delta[keep], delta[n:][query])
    for method, cost in [("state", state), ("state_images", state + image)]:
        chosen[method] = cost.argmin(1)
        # A matched-pool control separates the effect of a smaller bank from that of motion.
        eligible = cost[query][:, keep]
        for suffix, score in [("_motion_pool", eligible), ("_motion", eligible + motion)]:
            selected = chosen[method].clone()
            selected[query] = keep[score.argmin(1)]
            chosen[method + suffix] = selected
    return chosen


def switch_labels(reference, actions, rows):
    """Post-hoc scoring only. Mark any threshold crossing, including changes that reverse."""
    if (
        not rows
        or min(rows) < 0
        or max(rows) + LEAD >= len(actions)
        or reference.shape[1:] != (16,)
        or actions.shape[1:] != (16,)
    ):
        raise ValueError("invalid gripper scoring window")
    low = reference[:, -2:].amin(0)
    high = reference[:, -2:].amax(0)
    if not (low < high).all():
        raise ValueError("no reference range")
    t = torch.tensor(rows)[:, None] + torch.arange(LEAD + 1)
    above = actions[t, -2:] > (low + high) / 2
    return (above[:, 1:] != above[:, :-1]).any(1).tolist()


def alignment(small, full, episodes):
    """Compare the two exports on equal rows and nearby PTS, ignoring the black letterbox."""
    rows = torch.cat([torch.arange(e["dataset_from_index"] + 2, e["dataset_to_index"] - 2) for e in episodes])
    a = small[rows, :, :, 2:-2].float()
    b = full[rows, :, :, 2:-2].float()
    matrix = (a[:, :, None] - b[:, None]).abs().double().mean((0, 3, 4, 5))
    lag = {}
    for tick in range(-2, 3):
        shifted = full[rows + tick, :, :, 2:-2].float()
        lag[str(tick)] = (a - shifted).abs().double().mean((0, 2, 3, 4)).tolist()
    return dict(rows=len(rows), cross_camera_mae=matrix.tolist(), mae_by_lag=lag)


@torch.inference_mode()
def run(base, fetch):
    import transformers

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    small = read_recording(verified_root(base, "handover", fetch), "handover")
    root = source_root(base, "extra", fetch)
    full = read_recording(root, "handover")
    check = overlap(small, full)
    rows = [
        (e["episode_index"], t, t - e["dataset_from_index"])
        for e in small.episodes
        for t in range(e["dataset_from_index"], e["dataset_to_index"] - LEAD, 30)
    ]
    n = len(rows)
    rows.extend(windows(full, 10, 50))
    ids = torch.tensor([t for _, t, _ in rows])
    pos, delta, valid = motion_pairs(full.rows[STATE], rows)
    model, processor = load_encoder(base, fetch)
    images = high_resolution(root, full, ids)
    torch.set_num_threads(8)
    features = embed(model, images, processor)
    torch.set_num_threads(2)
    matches = select(pos, delta, valid, features, n)
    # Only now read actions for the library predictions and for scoring.
    ref = small.rows["action"]
    scale = ref.amax(0) - ref.amin(0)
    test = full.rows["action"]
    predictions = {k: ref[ids[index] + LEAD] for k, index in matches.items()}
    q = ids[n:].tolist()
    labels = switch_labels(ref, test, q)
    episode_ids = [e for e, _, _ in rows[n:]]
    scores = summarize(episode_ids, predictions, test[ids[n:] + LEAD], scale)
    targets = set(check["actions_row_ids"]) & {t + LEAD for t in q}
    if targets:
        raise ValueError("target also in reference set")
    same = (small.rgb == full.rgb[: len(ref)]).flatten(2).all(2)
    return dict(
        model_revision=MODEL["revision"],
        reference_revision=DATA["handover"]["revision"],
        revision=SOURCES["extra"]["revision"],
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        source_check=check,
        action_span=scale.tolist(),
        step=LEAD,
        reference_rows=ids[:n].tolist(),
        query_rows=q,
        query_episodes=episode_ids,
        query_frames=[f for _, _, f in rows[n:]],
        motion_queries=int(valid[n:].sum()),
        motion_references=int(valid[:n].sum()),
        rgb_sha256=full.report["rgb_sha256"],
        images_sha256=sha256(images.numpy()).hexdigest(),
        features_sha256=sha256(features.numpy()).hexdigest(),
        reference_rgb16_equal_by_camera=same.sum(0).tolist(),
        alignment=alignment(small.rgb, full.rgb, small.episodes),
        matches={k: ids[i].tolist() for k, i in matches.items()},
        switch=labels,
        errors=scores,
        common_scored_actions=len(targets),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_report(args.out, run(args.root, args.fetch))


if __name__ == "__main__":
    main()

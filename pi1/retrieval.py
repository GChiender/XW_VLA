"""Cross-episode retrieval diagnostic. No training, motor interface or 2D action head."""

import torch

from .openarm import STATE, history_indices


def split(rec, history):
    """Use the first 60% of complete demonstrations as references. Sample at 2 Hz."""
    fps = rec.report["fps"]
    cut = len(rec.episodes) * 3 // 5
    if history not in (1, 6) or fps <= 0 or fps % 2 or not cut:
        raise ValueError("need history 1 or 6, even fps and multiple demonstrations")
    windows = []
    for e in rec.episodes:
        start, stop = e["dataset_from_index"], e["dataset_to_index"]
        first = start + (history - 1) * fps
        if first >= stop - fps // 2:
            raise ValueError(f"episode {e['episode_index']} too short for this comparison")
        ticks = torch.arange(first, stop - fps // 2, fps // 2)
        windows.append(history_indices(start, stop, ticks, fps) if history == 6 else ticks[:, None])
    return torch.cat(windows[:cut]), torch.cat(windows[cut:])


@torch.no_grad()
def encode(vision, rgb, windows):
    # Re-use independent per-frame outputs, never concatenate across views before encoding.
    idx, inverse = torch.unique(windows, return_inverse=True)
    features = [vision(rgb[group, None].float() / 255)[0][:, 0].flatten(-2) for group in idx.split(256)]
    return torch.cat(features)[inverse]


def distances(bank, query):
    # Each coordinate uses reference-only statistics. Nearly constant coordinates get a floor.
    scale = bank.std(0, correction=0).clamp_min(1e-6)
    mean = bank.mean(0)
    return torch.cdist((query - mean) / scale, (bank - mean) / scale).square() / bank.size(1)


def _matches(features, n, cameras, states):
    """Return indices in the reference pool. This code has no access to actions."""
    current = []
    past = []
    stale = []
    matches = {}
    for slot, camera in enumerate(cameras):
        key = features[:, -1, slot]
        d = distances(key[:n], key[n:])
        current.append(d)
        matches[camera] = d.argmin(1)
        if features.size(1) > 1:
            stale.append(distances(key[:n], features[n:, -2, slot]))
            # Normalize each earlier time separately on the same admissible reference windows.
            for old in features[:, :-1, slot].unbind(1):
                past.append(distances(old[:n], old[n:]))
    visual = sum(current) / len(cameras)
    matches["all"] = visual.argmin(1)
    for slot, camera in enumerate(cameras):
        keep = [d for i, d in enumerate(current) if i != slot]
        matches["without_" + camera] = sum(keep).argmin(1)
    if past:
        matches["history"] = (sum(past) + sum(current)).argmin(1)
        matches["stale"] = sum(stale).argmin(1)
    by_state = distances(states[:n], states[n:])
    matches["state"] = by_state.argmin(1)
    matches["state_and_all"] = (by_state + visual).argmin(1)
    return matches


@torch.no_grad()
def retrieve(vision, rec, history):
    bank, query = split(rec, history)
    windows = torch.cat([bank, query])
    return score_retrieval(rec, bank, query, encode(vision, rec.rgb, windows))


@torch.no_grad()
def score_retrieval(rec, bank, query, keys):
    history = bank.size(1)
    expected = split(rec, history)
    if not torch.equal(bank, expected[0]) or not torch.equal(query, expected[1]):
        raise ValueError("unexpected reference or query indices")
    windows = torch.cat([bank, query])
    if (
        keys.ndim != 4
        or keys.shape[:3] != (*windows.shape, len(rec.report["cameras"]))
        or not torch.isfinite(keys).all()
    ):
        raise ValueError("expected a finite feature vector per view and frame")
    state = rec.rows[STATE][windows[:, -1]]
    matches = _matches(keys, len(bank), rec.report["cameras"], state)
    pixels = rec.rgb[windows[:, -1]].float().flatten(1)
    matches["pixels"] = distances(pixels[: len(bank)], pixels[len(bank) :]).argmin(1)
    ref, test = bank[:, -1], query[:, -1]
    lead = rec.report["fps"] // 2
    cut = len(rec.episodes) * 3 // 5
    ends = torch.tensor([e["dataset_to_index"] for e in rec.episodes])
    ep = torch.bucketize(windows[:, -1].contiguous(), ends, right=True)
    clock = windows[:, -1] - torch.cat([torch.tensor([0]), ends[:-1]])[ep]
    gap = (clock[len(bank) :, None] - clock[: len(bank)]).abs()
    same_time = (gap == gap.amin(1, keepdim=True)).float()
    actions = rec.rows["action"]
    library = actions[ref + lead]
    predictions = {name: library[idx] for name, idx in matches.items()}
    predictions["clock"] = same_time @ library / same_time.sum(1, keepdim=True)
    predictions["hold_state"] = state[len(bank) :]
    # The test actions first enter here, after all matches and predictions are fixed.
    truth = actions[test + lead]
    scale = actions[: ends[cut - 1]].amax(0) - actions[: ends[cut - 1]].amin(0)
    if (scale <= 0).any():
        raise ValueError("constant reference action axis")
    rows = ep[len(bank) :] - cut
    groups = torch.nn.functional.one_hot(rows).T.double()
    groups /= groups.sum(1, keepdim=True)
    report = dict(
        reference_episodes=cut,
        test_episodes=len(ends) - cut,
        lead_ticks=lead,
        reference_windows=len(ref),
        queries=len(test),
        history=history,
        query_rows=test.tolist(),
        action_span=scale.tolist(),
        matches={k: ref[i].tolist() for k, i in matches.items()},
        errors={},
        scores_per_episode={},
    )
    for name, prediction in predictions.items():
        absolute = (prediction - truth).abs().double()
        per_episode = groups @ absolute
        score = (per_episode / scale).mean(1)
        report["scores_per_episode"][name] = score.tolist()
        report["errors"][name] = dict(mean=float(score.mean()), native_mae=per_episode.mean(0).tolist())
    return report

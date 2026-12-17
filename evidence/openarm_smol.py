"""Frozen public SmolVLA replay on demonstration rows only. No robot or motor API."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from evidence.openarm_replay import SOURCES as DATA, ensure_file, verified_root
from pi1.openarm import CAMERAS, STATE, check_pts, read_recording, video_plan
from pi1.retrieval import distances

SOURCES = json.loads(Path(__file__).with_name("openarm_smol_sources.json").read_text())
ROLES = ("right", "left", "body")
MODES = ("normal", "no_body", "no_left", "no_right", "no_images", "mean_state", "empty_prompt")
LEAD = 15
NOISE_SEED = 414203


def overlap(small, full):
    """The first 10 demonstrations in this 50-episode export are the reference data."""
    if (len(small.episodes), len(full.episodes)) != (10, 50):
        raise ValueError("expected the pinned reference and extended releases")
    if small.report["task"] != full.report["task"] or small.report["fps"] != 30 or full.report["fps"] != 30:
        raise ValueError("wrong task or frame rate")
    for a, b in zip(small.episodes, full.episodes[:10], strict=True):
        for k in ("episode_index", "dataset_from_index", "dataset_to_index"):
            if a[k] != b[k]:
                raise ValueError("changed episode boundaries")
    n = small.episodes[-1]["dataset_to_index"]
    results = dict(
        excluded_episodes=len(small.episodes), excluded_rows=n, evaluation_rows=len(full.rows[STATE]) - n
    )
    for key, label in [(STATE, "states"), ("action", "actions")]:
        if not torch.equal(full.rows[key][:n], small.rows[key]):
            raise ValueError("first ten examples do not match the reference export")
        known = {row.tobytes() for row in small.rows[key].numpy()}
        indices = [n + i for i, row in enumerate(full.rows[key][n:].numpy()) if row.tobytes() in known]
        results["common_" + label] = len(indices)
        results[label + "_row_ids"] = indices
    if results["common_states"]:
        raise ValueError("duplicate reference states in the evaluation data")
    return results


def windows(rec, first, stop):
    if not 10 <= first < stop <= 50 or rec.report["fps"] != 30:
        raise ValueError("expected episodes in [10, 50) from a 30 Hz export")
    return [
        (e["episode_index"], t, t - e["dataset_from_index"])
        for e in rec.episodes[first:stop]
        for t in range(e["dataset_from_index"], e["dataset_to_index"] - LEAD, 30)
    ]


def variants(prepared, empty):
    """One observation, seven interventions. True in LeRobot's padding_mask means attend."""
    if (
        prepared.get("action") is not None
        or empty.get("action") is not None
        or prepared[STATE].shape != (1, 16)
    ):
        raise ValueError("expected observation only, with the full 16-dimensional joint state")
    batch = {}
    for field in ("tokens", "attention_mask"):
        key = "observation.language." + field
        batch[key] = torch.cat([(empty if mode == "empty_prompt" else prepared)[key] for mode in MODES])
    batch[STATE] = prepared[STATE].repeat(len(MODES), 1)
    batch[STATE][MODES.index("mean_state")] = 0
    for slot, role in enumerate(ROLES, 1):
        key = f"observation.images.camera{slot}"
        batch[key] = prepared[key].expand(len(MODES), -1, -1, -1)
        batch[key + "_padding_mask"] = torch.tensor([m not in ("no_" + role, "no_images") for m in MODES])
    return batch


def references(small, states, selected):
    """Three controls. The reference library never includes the evaluation actions."""
    ref = torch.tensor(
        [i for e in small.episodes for i in range(e["dataset_from_index"], e["dataset_to_index"] - LEAD, 30)]
    )
    clock = torch.tensor(
        [
            i - e["dataset_from_index"]
            for e in small.episodes
            for i in range(e["dataset_from_index"], e["dataset_to_index"] - LEAD, 30)
        ]
    )
    t = torch.tensor([i for _, i, _ in selected])
    current = states[t]
    nearest = distances(small.rows[STATE][ref], current).argmin(1)
    targets = small.rows["action"][ref + LEAD]
    gap = (clock[None, :] - torch.tensor([offset for _, _, offset in selected])[:, None]).abs()
    match = (gap == gap.amin(1, keepdim=True)).float()
    return dict(
        hold_state=current, state=targets[nearest], clock=match @ targets / match.sum(1, keepdim=True)
    )


def summarize(episodes, predictions, truth, scale):
    if not (scale > 0).all() or not torch.isfinite(scale).all() or len(episodes) != len(truth):
        raise ValueError("invalid action ranges or groups")
    _, group = torch.unique(torch.tensor(episodes), return_inverse=True)
    weights = torch.nn.functional.one_hot(group).T.double()
    weights /= weights.sum(1, keepdim=True)
    result = {}
    for key, prediction in predictions.items():
        if prediction.shape != truth.shape or not torch.isfinite(prediction).all():
            raise ValueError("incomplete predictions")
        per_row = (prediction - truth).abs().double()
        native = weights @ per_row
        per_episode = (native / scale).mean(1)
        result[key] = dict(
            mean=float(per_episode.mean()),
            native_mae=native.mean(0).tolist(),
            per_episode=per_episode.tolist(),
            per_query=(per_row / scale).mean(1).tolist(),
        )
    return result


def source_root(base, name, fetch):
    src = SOURCES[name]
    root = base / src["repo"].split("/")[-1]
    prefix = "datasets/" if name == "extra" else ""
    for filename, spec in src["files"].items():
        url = f"https://huggingface.co/{prefix}{src['repo']}/resolve/{src['revision']}/{filename}"
        ensure_file(root / filename, spec, url if fetch else None)
    return root


def original_rgb(root, rec, selected):
    """The 50-demonstration export has one contiguous MP4 per camera. Keep native RGB."""
    import av

    targets = {t for _, t, _ in selected}
    with ExitStack() as files:
        streams = []
        for name in CAMERAS["handover"]:
            plan = video_plan(rec.episodes, name, 30)
            if list(plan.values()) != [(0, rec.report["frames"])]:
                raise ValueError("unexpected shard layout")
            source = files.enter_context(av.open(str(root / next(iter(plan)))))
            source.streams.video[0].thread_count = 2
            streams.append(source.decode(video=0))
        for t, frames in enumerate(zip(*streams, strict=True)):
            if t not in targets:
                continue
            for f in frames:
                check_pts(f.pts, f.time_base, 30, t)
            rgb = {
                f"observation.images.{name}": torch.from_numpy(f.to_ndarray(format="rgb24"))
                .permute(2, 0, 1)
                .contiguous()[None]
                .float()
                / 255
                for name, f in zip(CAMERAS["handover"], frames, strict=True)
            }
            targets.remove(t)
            yield t, rgb
            if not targets:
                return
    if targets:
        raise ValueError("missing native RGB")


def load_policy(folder, processor, reference):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from safetensors.torch import load_file

    training = json.loads((folder / "train_config.json").read_text())
    if training["dataset"]["repo_id"] != DATA["handover"]["repo"]:
        raise ValueError("training source mismatch")
    stats = load_file(folder / "policy_preprocessor_step_5_normalizer_processor.safetensors")
    for key in (STATE, "action"):
        values = reference.rows[key]
        for stat, actual in (("mean", values.mean(0)), ("std", values.std(0, correction=0))):
            torch.testing.assert_close(stats[f"{key}.{stat}"], actual, atol=1e-5, rtol=1e-5)
        if stats[f"{key}.count"].item() != len(values):
            raise ValueError("unexpected checkpoint statistics count")
    cfg = PreTrainedConfig.from_pretrained(folder, local_files_only=True)
    if (cfg.chunk_size, cfg.max_action_dim, cfg.max_state_dim, cfg.num_steps, cfg.n_obs_steps) != (
        50,
        32,
        32,
        10,
        1,
    ):
        raise ValueError("unexpected prediction contract")
    cfg.device = "cpu"
    cfg.load_vlm_weights = False  # Full model weights are in this policy, checked strictly below.
    cfg.vlm_model_name = str(processor.resolve())
    policy = (
        SmolVLAPolicy.from_pretrained(folder, config=cfg, strict=True, local_files_only=True).float().eval()
    )
    pre, post = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=folder, preprocessor_overrides={"device_processor": {"device": "cpu"}}
    )
    return policy, pre, post, stats


@torch.inference_mode()
def predict(bundle, images, state, task, t, verify=False):
    policy, pre, post, stats = bundle
    raw = {**images, STATE: state[None], "task": [task]}
    prepared = pre(raw)
    empty = pre({**raw, "task": ["\n"]})
    batch = variants(prepared, empty)
    for slot, name in enumerate(("right_wrist_cam", "wrist_cam", "body_cam"), 1):
        if not torch.equal(
            batch[f"observation.images.camera{slot}"][0], images["observation.images." + name][0]
        ):
            raise ValueError("camera role mismatch")
    if torch.equal(batch["observation.language.tokens"][0], batch["observation.language.tokens"][-1]):
        raise ValueError("empty text intervention did not reach the tokenizer")
    padded = policy.prepare_state(batch)
    normalized = (state - stats[STATE + ".mean"]) / (stats[STATE + ".std"] + 1e-8)
    torch.testing.assert_close(padded[0, :16], normalized)
    if padded.shape != (len(MODES), 32) or padded[:, 16:].any():
        raise ValueError("state padding error")
    rng = torch.Generator().manual_seed(NOISE_SEED + t)
    noise = torch.randn(1, 50, 32, generator=rng).repeat(len(MODES), 1, 1)

    def run(inputs):
        policy.reset()
        y = policy.predict_action_chunk(inputs, noise=noise.clone())
        expected = y * stats["action.std"] + stats["action.mean"]
        result = post(y)
        torch.testing.assert_close(expected, result)
        if result.shape != (len(MODES), 50, 16) or not torch.isfinite(result).all():
            raise ValueError("bad action chunk")
        return result

    prediction = run(batch)
    diff = None
    if verify:
        # Keep masks and noise fixed. Pixel values behind a false attention mask cannot matter.
        altered = dict(batch)
        for slot in (1, 2, 3):
            key = f"observation.images.camera{slot}"
            altered[key] = batch[key].clone()
            altered[key][~batch[key + "_padding_mask"]] = 0.0
        check = run(altered)
        diff = float((prediction - check).abs().max())
        torch.testing.assert_close(prediction, check, atol=1e-5, rtol=1e-5)
    return prediction, diff


def validate_episode(entry, scale):
    length = SOURCES["extra"]["episode_lengths"][entry["index"]]
    ticks = list(range(0, length - LEAD, 30))
    if entry["frames"] != ticks:
        raise ValueError("missing, repeated or off-grid query")
    if set(entry["errors"]) != {*MODES, "state", "clock", "hold_state"} or set(entry["changes"]) != set(
        MODES
    ):
        raise ValueError("incomplete comparison")
    if len(scale) != 16 or not all(math.isfinite(x) and x > 0 for x in scale):
        raise ValueError("invalid action span")
    for row in entry["errors"].values():
        mae, series = row["native_mae"], row["per_query"]
        if len(mae) != len(scale) or len(series) != len(ticks) or row["per_episode"] != [row["mean"]]:
            raise ValueError("inconsistent axis or query count")
        if not all(math.isfinite(x) and x >= 0 for x in (*mae, *series, row["mean"])):
            raise ValueError("invalid error")
        axis_mean = sum(v / d for v, d in zip(mae, scale, strict=True)) / len(scale)
        if not all(
            math.isclose(row["mean"], v, abs_tol=1e-10) for v in (axis_mean, sum(series) / len(series))
        ):
            raise ValueError("inconsistent error aggregate")
    if not all(math.isfinite(x) and x >= 0 for x in entry["changes"].values()):
        raise ValueError("invalid response difference")


def merge(parts):
    if not parts:
        raise ValueError("no replay reports")
    protocol = parts[0]["protocol"]
    episodes = []
    for part in parts:
        if part["protocol"] != protocol:
            raise ValueError("incompatible model, data or protocol")
        if not any(e["mask_error"] is not None for e in part["episodes"]):
            raise ValueError("each worker must verify masked pixels")
        episodes.extend(part["episodes"])
    episodes.sort(key=lambda e: e["index"])
    if [e["index"] for e in episodes] != list(range(10, 50)):
        raise ValueError("missing or overlapping evaluation episodes")
    for episode in episodes:
        validate_episode(episode, protocol["action_span"])
    checks = [e["mask_error"] for e in episodes if e["mask_error"] is not None]
    if not all(0 <= value <= 1e-5 for value in checks):
        raise ValueError("masked pixels need verification")
    result = {
        "protocol": protocol,
        "episodes": episodes,
        "queries": sum(len(e["frames"]) for e in episodes),
        "mask_checks": len(checks),
        "max_mask_error": max(checks),
        "mean": {},
        "native_mae": {},
        "changes": {},
    }
    for key in episodes[0]["errors"]:
        result["mean"][key] = sum(e["errors"][key]["mean"] for e in episodes) / len(episodes)
        result["native_mae"][key] = [
            sum(axis) / len(episodes)
            for axis in zip(*(e["errors"][key]["native_mae"] for e in episodes), strict=True)
        ]
    for key in MODES:
        result["changes"][key] = sum(e["changes"][key] for e in episodes) / len(episodes)
    return result


def replay(args):
    import av
    import lerobot
    import transformers

    torch.set_num_threads(4)
    torch.manual_seed(NOISE_SEED)
    torch.use_deterministic_algorithms(True)
    ref = read_recording(verified_root(args.root, "handover", args.fetch), "handover")
    root = source_root(args.root, "extra", args.fetch)
    full = read_recording(root, "handover")
    checked = overlap(ref, full)
    schedule = windows(full, args.first, args.stop)
    bundle = load_policy(
        source_root(args.root, "policy", args.fetch), source_root(args.root, "processor", args.fetch), ref
    )
    library = ref.rows["action"]
    scale = library.amax(0) - library.amin(0)
    protocol = dict(
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        av=av.__version__,
        lerobot=lerobot.__version__,
        cpu_threads=torch.get_num_threads(),
        dtype="float32",
        revisions={k: v["revision"] for k, v in SOURCES.items()},
        reference_revision=DATA["handover"]["revision"],
        source_check=checked,
        extra_recording=full.report,
        model_parameters=sum(p.numel() for p in bundle[0].parameters()),
        step=LEAD,
        noise_base=NOISE_SEED,
        modes=MODES,
        action_span=scale.tolist(),
    )
    frames = original_rgb(root, full, schedule)
    entry = dict(protocol=protocol, episodes=[])
    for episode in range(args.first, args.stop):
        selected = [item for item in schedule if item[0] == episode]
        preds = references(ref, full.rows[STATE], selected)
        chunks = []
        check = None
        for _, t, offset in selected:
            actual_t, images = next(frames)
            if actual_t != t:
                raise ValueError("unexpected observation order")
            y, diff = predict(
                bundle,
                images,
                full.rows[STATE][t],
                full.report["task"],
                t,
                verify=episode == args.first and offset == 0,
            )
            if diff is not None:
                check = diff
            chunks.append(y)
        chunks = torch.stack(chunks)
        preds.update({name: chunks[:, i, LEAD] for i, name in enumerate(MODES)})
        truth = full.rows["action"][[t + LEAD for _, t, _ in selected]]
        scored = summarize([episode] * len(selected), preds, truth, scale)
        changes = {k: float(((preds[k] - preds["normal"]).abs().double() / scale).mean()) for k in MODES}
        entry["episodes"].append(
            dict(
                index=episode,
                frames=[offset for _, _, offset in selected],
                mask_error=check,
                chunk_sha256=sha256(chunks.numpy().tobytes()).hexdigest(),
                errors=scored,
                changes=changes,
            )
        )
        print(f"episode {episode}, {len(chunks)} queries, {len(MODES)} conditions", flush=True)
        write_report(args.out, entry)
    return entry


def write_report(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    # Preserve the last complete episode if a long replay stops while writing the next one.
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(payload)
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?")
    parser.add_argument("--first", type=int, default=10)
    parser.add_argument("--stop", type=int, default=50)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--merge", nargs="+", type=Path)
    args = parser.parse_args()
    if args.merge:
        result = merge([json.loads(p.read_text()) for p in args.merge])
    elif args.root and 10 <= args.first < args.stop <= 50:
        result = replay(args)
        if (args.first, args.stop) == (10, 50):
            result = merge([result])
    else:
        parser.error("give a data root and an episode range in [10,50), or --merge reports")
    write_report(args.out, result)


if __name__ == "__main__":
    main()

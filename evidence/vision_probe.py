"""Optional frozen DINOv2-S/14 comparison. Evaluate the same frames and reference pool."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from evidence.openarm_replay import SOURCES, ensure_file, verified_root
from pi1.openarm import check_pts, read_recording, video_plan
from pi1.retrieval import score_retrieval, split

MODEL = json.loads(Path(__file__).with_name("openarm_encoder.json").read_text())


def lookup(rows, features, wanted):
    idx = torch.searchsorted(rows, wanted.contiguous())
    if (idx >= len(rows)).any() or not torch.equal(rows[idx], wanted):
        raise ValueError("history frame missing in reference or query")
    return features[idx]


def high_resolution(root, rec, rows):
    """Read the exact same PTS at 224. Keep the full field of view and 4:3 aspect ratio."""
    import av

    pixels = torch.zeros((len(rows), 3, 3, 224, 224), dtype=torch.uint8)
    slots = {row: idx for idx, row in enumerate(rows.tolist())}
    fps = rec.report["fps"]
    for camera, name in enumerate(rec.report["cameras"]):
        seen = 0
        for file, (offset, size) in video_plan(rec.episodes, name, fps).items():
            with av.open(str(root / file)) as container:
                (stream,) = container.streams.video
                stream.thread_count = 5
                stream.thread_type = "AUTO"
                for tick, frame in enumerate(container.decode(stream)):
                    check_pts(frame.pts, frame.time_base, fps, tick)
                    if tick >= size:
                        raise ValueError("unexpected frame outside file")
                    dst = slots.get(offset + tick)
                    if dst is not None:
                        rgb = frame.reformat(224, 168, "rgb24", interpolation="AREA").to_ndarray()
                        pixels[dst, camera, :, 28:196] = torch.from_numpy(rgb).permute(2, 0, 1)
                        seen += 1
        if seen != len(rows):
            raise ValueError("missing selected frames")
    return pixels


@torch.inference_mode()
def embed(model, pixels, processor):
    mean = torch.tensor(processor["image_mean"])[None, :, None, None]
    std = torch.tensor(processor["image_std"])[None, :, None, None]
    keys = []
    for i, batch in enumerate(pixels.flatten(0, 1).split(32)):
        x = batch.float() * processor["rescale_factor"]
        if x.size(-1) != 224:
            x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
        output = model(pixel_values=(x - mean) / std)
        keys.append(output.last_hidden_state[:, 0].contiguous())
        if i % 100 == 0:
            print(f"{i * 32 + len(x)}/{pixels.size(0) * pixels.size(1)} images", flush=True)
    return torch.cat(keys).unflatten(0, pixels.shape[:2])


def run(root, name, model, processor):
    rec = read_recording(root, name)
    rows = torch.cat(split(rec, 1)).flatten()
    result = dict(revision=SOURCES[name]["revision"], rgb_sha256=rec.report["rgb_sha256"])
    for size in (16, 224):
        pixels = rec.rgb[rows] if size == 16 else high_resolution(root, rec, rows)
        print(name, size, flush=True)
        torch.set_num_threads(8)
        features = embed(model, pixels, processor)
        torch.set_num_threads(2)
        entry = dict(
            rgb_sha256=sha256(pixels.numpy()).hexdigest(),
            features_sha256=sha256(features.numpy()).hexdigest(),
        )
        for history, title in [(1, "full"), (6, "late")]:
            bank, query = split(rec, history)
            keys = lookup(rows, features, torch.cat([bank, query]))
            entry[title] = score_retrieval(rec, bank, query, keys)
            print(title, entry[title]["errors"]["all"]["mean"], flush=True)
        result[str(size)] = entry
        del pixels
    return result


def load_encoder(base, fetch):
    from transformers import Dinov2WithRegistersModel

    location = base / MODEL["repo"].split("/")[-1]
    for filename, spec in MODEL["files"].items():
        url = f"https://huggingface.co/{MODEL['repo']}/resolve/{MODEL['revision']}/{filename}"
        ensure_file(location / filename, spec, url if fetch else None)
    model = Dinov2WithRegistersModel.from_pretrained(
        location, local_files_only=True, use_safetensors=True
    ).eval()
    processor = json.loads((location / "preprocessor_config.json").read_text())
    return model, processor


def main():
    import transformers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dataset", choices=SOURCES)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model, processor = load_encoder(args.root, args.fetch)
    root = verified_root(args.root, args.dataset, args.fetch)
    result = run(root, args.dataset, model, processor)
    result.update(
        name=args.dataset,
        model_revision=MODEL["revision"],
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        parameters=sum(p.numel() for p in model.parameters()),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

"""Build a stand-alone viewer of two held-out memory trajectories."""

import argparse
import base64
import json
from pathlib import Path

import torch

from .recall import centre_on_rim
from .recall_eval import paired_cases, read_model
from .recall_reach import next_target


def playback(model, shift, *, align=False):
    scene, colour, goal, opening, tail = paired_cases(256, 26121973, shift)
    wait = tail[:, -1:].expand(-1, 6, -1, -1, -1)
    second = scene.clip(1 - colour)
    slip = scene.clip(colour, reverse=True)
    frames = torch.cat((opening, tail[:, 1:], wait, second[:, 1:], slip[:, 1:], wait), 1)
    if frames.size(1) != 33 or not torch.equal(frames[:256, 5:17], frames[256:, 5:17]):
        raise ValueError("broken paired timeline")
    if align:
        frames = centre_on_rim(frames)
    # Run the whole sequence exactly once, starting with the model's own zero memory.
    predicted = model.read(frames)
    target = next_target(predicted.flatten(0, 1), goal.repeat_interleave(33)).view(-1, 33)

    # Score independently. Each crossing is local index 3, with one frame shared at each join.
    truth = torch.zeros_like(predicted)
    first = torch.nn.functional.one_hot(colour, 2).bool()
    truth[:, 3:19] = first[:, None]
    truth[:, 19:24] = True
    truth[:, 24:] = ~first[:, None]
    rows = []
    for i in (0, 256):
        rgb = (frames[i].permute(0, 2, 3, 1) * 255).round().byte().flatten()
        rows.append(
            dict(
                rgb=base64.b64encode(bytes(rgb.tolist())).decode(),
                memory=predicted[i].tolist(),
                truth=truth[i].tolist(),
                choice=target[i].tolist(),
            )
        )
    same = (frames[0] == frames[256]).flatten(1).all(1).tolist()
    return dict(rows=rows, priority=goal[0].item(), same=same)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, _ = read_model("runs/recall_wide/31_motion.pt")
    cases = [playback(model, shift) for shift in (0.0, 3.5)]
    cases.append(playback(model, 3.5, align=True))
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    args.out.write_text(template.replace("__CASES__", json.dumps(cases)), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Build a standalone comparison of actual saved traces and visibility interventions."""

import argparse
import base64
import json
from pathlib import Path

from .recall_eval import paired_cases
from .visibility import obscure
from .visibility_eval import paired_views


def pixels(clip):
    rgb = (clip[0, 1:5].permute(0, 2, 3, 1) * 255).round().byte().flatten()
    return base64.b64encode(bytes(rgb.tolist())).decode("ascii")


def build_data(root):
    def load(name):
        return json.loads((root / "runs" / name).read_text())

    dev = load("quantity/development.json")
    matrix = load("visibility/matrix.json")
    if dev["seed"] != 26121973 or matrix["memory_hash"] != dev["memory_hash"]:
        raise ValueError("expected the original failure seed and the same memory checkpoint")
    traces = {}
    for case in ("ordinary", "slip"):
        for method in ("binary", "return", "combined"):
            key = f"{case}_{method}"
            traces[key] = dev["examples"][key]["12"]
            traces[key]["success"] = 12 not in dev["cases"][case][method]["failures"]
    _, _, _, opening, _ = paired_cases(matrix["pairs"], matrix["seed"], 0.0)
    fall = opening[:1].flip(1)
    for key, row in matrix["masks"].items():
        mask = () if key == "clear" else tuple(int(c) for c in key)
        control, support = paired_views(fall, mask)
        if support != row["support"]:
            raise ValueError("visibility matrix and renderer do not agree")
        for mode, record in row["camera"].items():
            record["rgb"] = [pixels(obscure(clip, mode, mask)) for clip in (fall, control)]
    return dict(
        traces=traces,
        masks=matrix["masks"],
        episodes=matrix["episodes"],
        seed=matrix["seed"],
        double_exact=matrix["double_exact"],
        switch=matrix["switch"]["readers"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    data = json.dumps(build_data(root), separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_suffix(".html").read_text()
    args.out.write_text(template.replace("__DATA__", data.replace("<", r"\u003c")), encoding="utf-8")


if __name__ == "__main__":
    main()

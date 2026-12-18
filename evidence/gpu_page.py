"""Build a standalone three-camera scrubber from verified simulation episodes."""

import base64
import json
from pathlib import Path

import av
import cv2


def make_page(root):
    cloth = root / "towel"
    meta = json.loads((cloth / "index.json").read_text())
    vla = json.loads((root / "openarm.json").read_text())
    if not meta["complete"] or not vla["complete"] or len(meta["episodes"]) != 200 or vla["queries"] != 315:
        raise ValueError("expected completed paired runs")
    clip = {}
    for name, file in [
        ("vision", "vision.mp4"),
        ("demo", "rgb/0000.mp4"),
        ("left_only", "left_only.mp4"),
        ("open", "open.mp4"),
    ]:
        frames = []
        with av.open(str(cloth / file)) as vid:
            for f in vid.decode(video=0):
                if f.pts * f.time_base * 30 != len(frames):
                    raise ValueError("timestamp")
                ok, webp = cv2.imencode(".webp", f.to_ndarray(format="bgr24"), [cv2.IMWRITE_WEBP_QUALITY, 86])
                if not ok:
                    raise ValueError("frame encoding failed")
                frames.append(base64.b64encode(webp).decode("ascii"))
        if len(frames) != 80:
            raise ValueError("incomplete demo")
        clip[name] = frames
    conditions = {}
    for mode in ("vision", "demo", "fixed", "left_only", "open"):
        values = [g["conditions"][mode] for g in meta["groups"]]
        conditions[mode] = {
            "mm": 500 * sum(g["pair_gap_m"]["mean"] for g in values),
            "grasped": int(sum(sum(g["both_pinned"]["per_episode"]) for g in values)),
        }
    stats = {name: round(v["gpu"] * 100, 2) for name, v in vla["means"].items()}
    payload = dict(clip=clip, conditions=conditions, stats=stats)
    template = Path(__file__).with_name("gpu_page.html").read_text()
    return template.replace("/*PAYLOAD*/", json.dumps(payload, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    Path("VLA4090.html").write_text(make_page(Path("runs/vla4090")))

"""One matched scene, unfiltered first row. Use score and pose files from the same run."""

import argparse
from pathlib import Path
import json
import numpy as np
from evidence.fold_page import keyframe, track, world_template
from evidence.fold_quality import load


MODES = {"select": "按画面补抓", "observe": "只试提", "always": "双手都重抓", "skip": "不试提"}


def described(t, stride):
    query = np.flatnonzero(t["probe_inspect"][0])
    if len(query) != 1:
        raise ValueError("need a single unambiguous probe")
    k = int(query[0])
    step = k * stride
    return dict(
        frame=step,
        after=step + stride,
        pixels=t["extra_pixels"][0, k].tolist(),
        action=t["retry"][0, k].tolist(),
        before=t["held"][0, step].tolist(),
        actual=t["held"][0, step + stride].tolist(),
    )


def build(root):
    runs = {}
    for fault in ("left", "right", "none"):
        group = {}
        for mode, title in MODES.items():
            path = root / "E" / f"large.{mode}.{fault}"
            t, report = load(path)
            cfg = report["config"]
            if (cfg["probe"], cfg["miss"], cfg["stride"], cfg["kind"]) != (mode, fault, 25, "servo"):
                raise ValueError("wrong run for comparison")
            item, mesh = track(path, title, "")
            images = item.pop("images")
            item.update(span=920, centre=6, sha256=report["sha256"])
            if mode != "skip":
                item["check"] = described(t, 25)
                if mode == "select":
                    start = item["check"]["after"]
                    stop = item["summary"]["release_at"] or item["frames"]
                    item["peak"] = keyframe(mesh, start, stop)
                    item["views"] = images[item["check"]["frame"] // 25]
                elif (
                    item["check"]["frame"] != group["select"]["check"]["frame"]
                    or item["check"]["pixels"] != group["select"]["check"]["pixels"]
                ):
                    raise ValueError("not the same probe")
            group[mode] = item
        runs[fault] = group
    return runs


def render(data, summary):
    for f, group in data.items():
        for mode, item in group.items():
            name = f"large.{mode}.{f}"
            if summary["trials"]["E/" + name]["sha256"] != item["sha256"]:
                raise ValueError("mismatched replay")
            stats = summary["rollup"][name]
            item["stats"] = {
                k: stats[k] for k in ("strict", "n", "retries", "unnecessary_releases", "restored")
            }
            item["stats"]["gap"] = round(stats["pair_mm"]["mean"], 1)
    template = world_template(Path(__file__).with_suffix(".html"))
    return template.replace(
        "__RECORDED_DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/fold_loop/recover"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--summary", type=Path)
    p.add_argument("--out", type=Path, default=Path("FOLD_RECOVERY.html"))
    a = p.parse_args()
    if not a.cache.exists():
        data = build(a.root)
        with a.cache.open("x") as f:
            json.dump(data, f, ensure_ascii=False, allow_nan=False)
    if a.summary:
        done = render(json.loads(a.cache.read_text()), json.loads(a.summary.read_text()))
        with a.out.open("x") as f:
            f.write(done)

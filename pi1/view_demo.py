"""Build an offline, self-contained inspection tool from paired probes and recorded metrics."""

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path

import torch

from .deadline_eval import delayed
from .multiview import StereoInventory
from .recall_eval import paired_cases, read_model
from .view_rig import render_exit

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (17506123, 28139467)
CASES = {
    "front_hidden": "仅侧面可见",
    "clear": "两路都看见",
    "side_hidden": "仅正面可见",
    "hidden": "物品完全被挡",
    "copy_hidden": "复制被挡画面",
    "split": "两路各看见一半",
    "front_turn": "正面显示折返",
    "false_side": "侧面虚报滑落",
    "wrong_colour": "两路颜色不同",
    "delay3": "侧面晚到 3 帧",
    "delay8": "侧面晚到 8 帧",
    "delay9": "侧面晚到 9 帧",
    "skew": "旧帧冒充当前帧",
    "blackout": "两路黑屏",
    "retreat": "两路都见折返",
    "ordinary": "静止对照",
}


def probe(memory):
    scene, _, _, _, _ = paired_cases(1, SEEDS[0], 0)
    colour = torch.ones(2, dtype=torch.long)
    entry = scene.clip(colour)
    active = torch.ones(2, dtype=torch.bool)
    result = {}
    for key, title in CASES.items():
        fall = key not in ("false_side", "retreat", "ordinary")
        if key.startswith("delay"):
            view = delayed(scene, colour, active, active, 0, delay=int(key[-1]))
        else:
            view = render_exit(
                scene, colour, active & fall, active, 0, condition="clear" if key == "ordinary" else key
            )
        pixels = (view.rgb[0].permute(1, 0, 3, 4, 2) * 255).round().byte()
        rules = {}
        for method in ("front", "side", "fuse", "add", "agree", "decision", "guard"):
            waited = method in ("decision", "guard")
            reader = StereoInventory(
                memory,
                2,
                fusion="fuse" if waited else method,
                grace="decision" if waited else 2,
                guard_missing=method == "guard",
            )
            reader.read(entry)
            reader.read(entry[:, 1:])
            if reader.counts.tolist() != [[0, 2], [0, 2]]:
                raise ValueError("failed to establish two initial blue items")
            trace = reader.read_views(view)
            # A rejected observation and an applied debit below zero both block the reader.
            # This particular probe starts at [0 red, 2 blue], with no earlier conflicts.
            net = trace["delta"][0].cumsum(0) + torch.tensor([0, 2])
            blocked = trace["unresolved"][0] | (net < 0).any(1)
            pause = blocked.long().cumsum(0).bool()
            if pause[-1] != reader.blocked[0]:
                raise ValueError("probe and controller disagree about stopping")
            colour_names = [
                ["red" if red else "blue" if blue else "" for red, blue in pair]
                for pair in trace["votes"][0].tolist()
            ]
            rules[method] = dict(
                on_time=trace["on_time"][0].tolist(),
                colours=[["", ""]] + colour_names,
                votes=[[0, 0]] + trace["votes"][0].sum(-1).tolist(),
                delta=[0] + trace["delta"][0, :, 1].tolist(),
                count=[2] + trace["counts"][0, :, 1].tolist(),
                pause=[False] + pause.tolist(),
            )
        result[key] = dict(
            title=title,
            fall=fall,
            arrival=view.arrival[0].tolist(),
            rules=rules,
            rgb=[base64.b64encode(p.numpy().tobytes()).decode() for p in pixels],
        )
    return result


def voting_summary(report):
    """Use only the new closed-loop cases. Keep false debits separate from task success."""
    from evidence.gate_eval import HOLDOUT, CASES

    fresh = report["holdout"]
    if set(fresh) != set(map(str, HOLDOUT)):
        raise ValueError("missing or unexpected held-out groups")
    metrics = ("episodes", "success", "unresolved", "missed", "phantom")
    result = {}
    for task, condition in CASES:
        key = f"{task}/{condition}"
        result[key] = {}
        for rule in ("single", "vote"):
            records = [r[key][rule] for r in fresh.values()]
            if any(r["episodes"] != 512 for r in records):
                raise ValueError("invalid voting comparison denominator")
            result[key][rule] = {k: sum(r[k] for r in records) for k in metrics}
    return result


def build_data(root):
    folder = root / "runs/multiview"

    def load(name):
        return json.loads((folder / (name + ".json")).read_text())

    path = root / "runs/recall_wide/31_motion.pt"
    memory, _ = read_model(path)
    original = load("openarm")
    datasets = {}
    for name, source in original.items():
        dino = load("dino_" + name)
        if (source["revision"], source["rgb_sha256"]) != (dino["revision"], dino["rgb_sha256"]):
            raise ValueError("different media or revision")
        data = {k: source[k] for k in ("episodes", "frames", "cameras", "fps")}
        for group in ("full", "late"):
            report = source[group]
            info = {key: report[key] for key in ("queries", "test_episodes", "reference_windows")}
            for key, record in [
                ("local", report),
                ("tiny", dino["16"][group]),
                ("large", dino["224"][group]),
            ]:
                if report["query_rows"] != record["query_rows"]:
                    raise ValueError("different query times")
                info[key] = {k: v["mean"] for k, v in record["errors"].items()}
            data[group] = info
        datasets[name] = data
    loops = {}
    for seed in SEEDS:
        report = load(f"main_{seed}")
        if report["seed"] != seed or report["memory_hash"] != sha256(path.read_bytes()).hexdigest():
            raise ValueError("unexpected seed or memory weights")
        for key, records in report["cases"]["slip"].items():
            row = loops.setdefault(key, dict(front=0, fuse=0, departures=0))
            if records["front"]["departures"] != records["fuse"]["departures"]:
                raise ValueError("different denominators")
            for method in ("front", "fuse"):
                row[method] += records[method]["slip_recovered"]
            row["departures"] += records["fuse"]["departures"]
    smol, stats, cache = load("smol"), load("statistics")["matched"], load("cache")
    counts = [len(e["frames"]) for e in smol["episodes"]]
    if (len(counts), sum(counts), len(cache["rows"])) != (40, 315, 80):
        raise ValueError("incomplete policy report")
    if any(abs(stats["mean"][k] - v) > 1e-10 for k, v in smol["mean"].items()):
        raise ValueError("inconsistent policy summary")
    diagnostics = dict(
        counts=counts,
        queries=smol["queries"],
        cache_rows=len(cache["rows"]),
        cache={k: cache[k] for k in ("mean", "by_time", "first_20", "last_20", "max_reconstruction_error")},
        changes=smol["changes"],
        views=stats,
    )
    return dict(
        cases=probe(memory),
        datasets=datasets,
        loops=loops,
        seeds=SEEDS,
        diagnostics=diagnostics,
        voting=voting_summary(load("gates")),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = json.dumps(build_data(ROOT), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_name("view_demo.html").read_text()
    args.out.write_text(template.replace("__LAB_DATA__", data.replace("</", "<\\/")))


if __name__ == "__main__":
    main()

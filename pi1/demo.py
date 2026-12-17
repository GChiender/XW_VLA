"""Replay the same scene twice, changing only the two-symbol instruction."""

import argparse
from pathlib import Path

import torch

from .evaluate import rollout
from .train import load

ORDERS = ("先红后蓝", "先蓝后红")


def plot(examples, path):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties, fontManager
    from matplotlib.patches import Circle

    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        fontManager.addfont(str(font))
        plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
    else:
        available = {f.name for f in fontManager.ttflist}
        for family in ["Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC"]:
            if family in available:
                plt.rcParams["font.family"] = family
                break
    ink = "#152d38"
    colors = ["#cc3f36", "#1663be"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.9), facecolor="white")
    fig.subplots_adjust(left=0.045, right=0.955, top=0.77, bottom=0.13, wspace=0.12)
    fig.text(0.045, 0.91, "同一场景，改变目标顺序", color=ink, weight="bold", size=20)
    paths = [[ex["start"]] + [row["position"] for row in ex["trace"]] for ex in examples]
    all_points = paths[0] + paths[1] + examples[0]["targets"]
    xs, ys = zip(*all_points)
    center = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
    radius = max((max(xs) - min(xs) + 0.55) / 2, (max(ys) - min(ys) + 0.55) / 1.76)
    for ax, ex, positions in zip(axs, examples, paths):
        ax.set(
            xlim=(center[0] - radius, center[0] + radius),
            ylim=(center[1] + radius * 0.88, center[1] - radius * 0.88),
            aspect="equal",
            facecolor="#f3f6f6",
            xticks=[],
            yticks=[],
        )
        ax.spines[:].set_visible(False)
        ax.set_title(ORDERS[ex["goal"]], loc="left", color=ink, fontsize=14, pad=10)
        trace = ex["trace"]
        status = "完成" if trace[-1]["completed"] == 2 else "未完成"
        ax.set_title(f"{len(trace)} 步  ·  {status}", loc="right", color="#4b6371", fontsize=11, pad=10)
        for idx, xy in enumerate(ex["targets"]):
            color = colors[idx]
            ax.add_patch(Circle(xy, 0.18, color=color, alpha=0.1))
            ax.add_patch(Circle(xy, 0.18, edgecolor=color, linewidth=1, fill=False, linestyle="--"))
            ax.scatter(*xy, color=color, s=430, zorder=4)
            ax.text(
                *xy,
                str(1 + (idx ^ ex["goal"])),
                ha="center",
                va="center",
                color="white",
                weight="bold",
                zorder=5,
            )
        for i, row in enumerate(trace):
            x, y = zip(*positions[i : i + 2])
            ax.plot(x, y, "-", color=ink, lw=1.5)
            ax.scatter(x[-1], y[-1], color=ink, edgecolor="white", linewidth=0.7, s=28, zorder=3)
        ax.scatter(*ex["start"], color="#008470", s=115, marker="D", zorder=6, edgecolor="white")
    fig.text(
        0.045,
        0.052,
        "绿色菱形为起点，黑点为每步位置。虚线圈为命中范围，数字为目标顺序。",
        size=11,
        color="#4b6371",
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=261217)
    parser.add_argument("--q", type=float, default=0.5)
    parser.add_argument("--checkpoint", default="runs/gqa/model.pt")
    parser.add_argument("--plot", type=Path, help="optional output PNG, requires matplotlib")
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, _ = load(args.checkpoint)
    examples = []
    for first, order in enumerate(ORDERS):
        torch.manual_seed(args.seed)
        summary, ex = rollout(model, 1, args.q, first=first)
        examples.append(ex)
        print(order, "完成" if summary["successes"] else "未完成", f"{len(ex['trace'])} 步")
        for row in ex["trace"]:
            x, y = row["position"]
            print(
                f"{row['tick']:2}  目标{'红蓝'[row['task']]}  位置 ({x: .3f}, {y: .3f})  已完成 {row['completed']}/2"
            )
    if args.plot:
        plot(examples, args.plot)

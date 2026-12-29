# 交接后松开与重新合爪的时刻

[返回结果](../WRIST_APPEARANCE.md) · 事后检查的范围 · 逐条记录

这是原轨迹的统计复算。先按[复核命令](APPEARANCE_RUN.md)第一节设环境，在第三节的 `ledger-handover.json` 完成后，从项目根运行。原始文件只读，已有输出必须逐字相同。物理单位采用毫米，时间采用 30 Hz 仿真绝对帧。间距分为交接、首次完全脱手、最后动作和保持终点四个时刻。仿真策略的最后动作在第 650 帧，保持终点为第 680 帧。中位数按各时点有观测的行分别算。只有在分母相同时才放在一起比较。双手再次合爪指两手都曾在该次双开后闭合，允许发生在不同帧。是否再次附着另记。示教只截到各段真实末帧，沿用的整段筛查仍包括补齐和保持步。初筛通过之后，严格项拒绝原因可重叠。

```bash
"$I" -B - "$A" <<'PY'
import json, sys
from pathlib import Path
from collections import defaultdict
from statistics import median
import numpy as np
from evidence.appearance_offline import write_json
from evidence.appearance_witness import final_shape
from evidence.fold_quality import load

base = Path(sys.argv[1])
def read(stem):
    return json.loads((base / (stem + ".json")).read_text())

primary = read("handover")
ledger = read("ledger-handover")
native = read("native")
demo = read("loop-summary")["demo"]
out = defaultdict(list)
cases = read("handover-plan")["cases"]
assert len(set(cases)) == 10
assert set(primary["rows"]) == set(ledger) == {
    size + "." + name for size in ("vary", "large") for name in cases
}
batches = [("demo", "demo", 0, demo["rows"], demo["sha256"])]
for size in ("vary", "large"):
    for j, g in enumerate("OP"):
        selection = slice(16*j, 16*j+16)
        for name in ["clock.240.live", *cases]:
            k = size + "." + name
            geometry = name.startswith("clock")
            path = ("native" if geometry else "handover") + "/" + g + "/" + k
            reference = native if geometry else primary
            cut = 275 if geometry else read("handover-plan")["cuts"][name.split(".")[0]]
            batches.append((path, k, cut, reference["rows"][k][selection], reference["checks"][path]["sha256"]))

for path, k, cut, scores, digest in batches:
    t, rep = load(base / path)
    assert rep["sha256"] == digest
    assert len(t["state"]) == len(scores) == (68 if k == "demo" else 16)
    for i, score in enumerate(scores):
        group = "demo" if k == "demo" else path.split("/")[1]
        assert (score["group"], score["index"]) == (group, i)
        n = int(t["count"][i]) - 1 if k == "demo" else 650
        h, c, m = (t[f][i, :n+1] for f in ("held", "closed", "mesh"))
        assert len(h) == len(c) == len(m) == n+1
        assert not (h & ~c).any()
        pair = free = opened = None
        losses, reclose = [None, None], [None, None]
        for step in range(cut, n+1):
            if pair is None and h[step].all():
                pair = step
            if pair is not None and free is None and not h[step].any():
                free = step
            if pair is not None and opened is None and not c[step].any():
                opened = step
            for arm in (0, 1):
                if h[cut, arm] and losses[arm] is None and not h[step, arm]:
                    losses[arm] = step
                if opened is not None and reclose[arm] is None and c[step, arm]:
                    reclose[arm] = step
        if k in ledger:
            audit = ledger[k]["rows"][len(out[k])]
            assert (audit["group"], audit["index"]) == (group, i)
            assert audit["first_free"] == free == score["delta"]["first_free"]
            assert score["at"] == cut and score["delta"]["carried"] == h[cut].tolist()
        elif k != "demo":
            assert (pair, free, opened, reclose) == (275, 277, 277, [None, None])
        start_mm, command_mm = final_shape(m[[cut, -1]])[0].tolist()
        last_mm = float(final_shape(t["mesh"][i, [-1]])[0][0])
        at_free_mm = None if free is None else float(final_shape(m[[free]])[0][0])
        assert abs(score["pair_mm"] - last_mm) < 0.001
        if k in ledger:
            assert abs(score["gap_at_mm"] - start_mm) < 0.001
        failed = dict(
            both_open=not score["open_end"], iou=score["paired_iou"] < 0.8,
            support=score["support_fraction"] < 0.5, stretch=score["max_stretch"] > 0.15,
            clearance=score["worst_below_mm"] > 2, ik=score["peak_ik_mm"] > 2,
            speed=score["end_speed_mm_s"] > 1)
        assert (score["screen"] and not any(failed.values())) == score["strict"]
        out[k].append(dict(group=group, index=i, at=cut, stop=n, pair=pair, free=free,
            opened=opened, lost_l=losses[0], lost_r=losses[1],
            reclosed_l=reclose[0], reclosed_r=reclose[1],
            both_reclosed=all(tick is not None for tick in reclose),
            reattached=free is not None and bool(h[free+1:].any()),
            start_mm=start_mm, free_mm=at_free_mm, command_mm=command_mm, last_mm=last_mm,
            screen=score["screen"], strict=score["strict"],
            failed_after_screen=[reason for reason in failed if failed[reason] and score["screen"]]))

assert len(out) == 23 and sum(map(len, out.values())) == 772
keys = ("pair","free","opened","lost_l","lost_r","reclosed_l","reclosed_r","start_mm","free_mm","command_mm","last_mm")
totals = {}
for k, rows in out.items():
    block = {"n": len(rows)}
    for field in keys:
        values = [r[field] for r in rows if r[field] is not None]
        block[field] = {"n": len(values), "median": median(values) if values else None}
    for field in ("both_reclosed", "reattached", "screen", "strict"):
        block[field] = sum(r[field] for r in rows)
    block["failures"] = {f:sum(f in r["failed_after_screen"] for r in rows) for f in failed}
    totals[k] = block
write_json(base / "release-timing.json", {"summary":totals, "rows":dict(out)})
print("recomputed timing on 640 assisted, 64 geometry and 68 replay rows")
PY
```

再查[已握住时的拉伸和穿桌](WRIST_LOAD.md)。

# 从归档复核或在 RTX 4090 上重跑

使用 Bash。只用合成环境和公开录像，所有命令都不连接机械臂。校验已有记录无需下载模型。全量重跑请另建目录，串行使用一份模型进程。本页的 `B` 指归档，`OUT` 指新实验。报告见[折布闭环](../FOLD_LOOP.md)，来源见[核查记录](FOLD_SOURCES.md)。

## 先选要核对的内容

直接在克隆的仓库中可以浏览报告、打开两份离线 HTML、运行单元测试。要对照报告中 9 张表的 52 行数据，可在仓库根目录用 Python 3.11 运行 `python -B runs/fold_package_8f4204f7741a/independent/check_report.py`。

逐帧复算需要 [v0.2.0-fold-loop 完整实验包](https://github.com/GChiender/XW_VLA/releases/tag/v0.2.0-fold-loop)。GitHub 自动生成的源码包不含 206 个 NPZ 文件、3 个初态数组及上版的完整示教。以下命令从本次克隆的仓库根目录运行，按仓库中的 SHA-256 验证下载，在单独目录展开。此后第 1 至 10 节均在解包根目录运行。

```bash
set -euo pipefail
REPO="$PWD"
WORK=$(mktemp -d)
cd "$WORK"
curl --fail --location --retry 3 -o XW_VLA-fold-loop.zip \
  https://github.com/GChiender/XW_VLA/releases/download/v0.2.0-fold-loop/XW_VLA-fold-loop.zip
sha256sum -c "$REPO/XW_VLA-fold-loop.zip.sha256"
unzip -q XW_VLA-fold-loop.zip
cd XW_VLA-fold-loop
sha256sum --quiet -c SHA256SUMS
```

解包后保留实验结束时的说明。包内 README 关于仅在本地保存的描述、[独立核验](../XW_VLA-fold-loop.verified.json)中的发布状态说明均记录打包时的状态。公开内容以本次 Release 为准。核验记录中列出的 74 项本机复核材料另存于实验机，仓库提供其中的[逐批摘要](../runs/fold_package_8f4204f7741a/key/replication.json)和[复跑脚本](../runs/fold_package_8f4204f7741a/independent/replicate_key.py)。已备齐第 1 节环境和第 3 节数据时，可从解包根目录执行下列命令，独立复跑 C/D 与 G/H 的 14 批对照，共 4,160 次模型查询。

```bash
"$I" -B - "$ROOT" "$OUT/key" < "$REPO/runs/fold_package_8f4204f7741a/independent/replicate_key.py"
```

## 1　实测环境

```bash
set -euo pipefail
I="$HOME/miniconda3/envs/isaaclab/bin/python"
E="$HOME/.cache/pi1-rebuild/fold-loop"
D="$HOME/.cache/pi1-rebuild/gpu4090"
ROOT="$E/hf"
B=runs/fold_loop
export LEROBOT_PYTHON="$HOME/miniconda3/envs/isaaclab3/bin/python"
export LEROBOT_PATH="$E/refsite:$E/sources/l071"
export PYTHONPATH="$E/physics:$D/site" PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
OUT=$(mktemp -d "${TMPDIR:-/tmp}/pi1-fold-XXXXXXXX")
printf '%s\n' "$OUT"
```

仿真端为 Python 3.11.16、PyTorch 2.7.0+cu128、Warp 1.17.0、NumPy 1.26.0、OpenCV 4.11.0，见[单卡依赖](../requirements-4090.txt)。用 MuJoCo 3.4.0 对关节树做独立正运动学检查。策略端独立进程为 Python 3.12.14、PyTorch 2.11.0+cu130、torchvision 0.26.0+cu130、NumPy 2.5.5、safetensors 0.8.0、Pillow 13.0.0、einops 0.8.2、gymnasium 1.4.0。别把两端的 site-packages 混用。两套解释器须能在同一张 4090 上初始化 CUDA。没有启动 Isaac Sim。现有本机环境不必再次安装。

在已有对应基础环境的另一套缓存中，可按下列方式准备增补包。使用新建空目录，不修改共享解释器。这里只列出本轮新增的包，两个基础环境仍各自提供 PyTorch、视觉及常规依赖。

```bash
"$I" -m pip install --no-deps --target "$D/site" av==16.1.0 pyarrow==19.0.1
"$I" -m pip install --no-deps --target "$E/physics" mujoco==3.4.0 glfw==2.10.0 \
    PyOpenGL==3.1.10 absl-py==2.3.1 etils==1.13.0
PYTHONPATH= "$LEROBOT_PYTHON" -m pip install --no-deps --target "$E/refsite" \
    transformers==5.22.2 draccus==0.11.6 termcolor==3.4.0 mergedeep==1.3.4 \
    typing-inspect==0.9.0 mypy-extensions==1.1.0 pyyaml-include==1.4.1 \
    tokenizers==0.23.3 huggingface-hub==1.33.0 opencv-python-headless==4.11.0.86
PYTHONPATH= "$LEROBOT_PYTHON" -m pip download --no-deps --only-binary=:all: \
    --dest "$E/sources" lerobot==0.7.1
WHEEL="$E/sources/lerobot-0.7.1-py3-none-any.whl"
printf '5ec1db641efd4bb7e10e8aac64ce40ff16bb0c42e0322c82c68a9b116823f550  %s\n' "$WHEEL" | sha256sum -c -
PYTHONPATH= "$LEROBOT_PYTHON" -m zipfile -e "$WHEEL" "$E/sources/l071"
```

## 2　快速核对归档

```bash
sha256sum --quiet -c "$B"/*.sha256
"$I" -B -m unittest discover -v
"$I" -B -m evidence.fold_receipt "$B" --out "$OUT/check.json"
cmp "$B/verification.json" "$OUT/check.json"
"$I" -B -m evidence.fold_supplement "$B" --out "$OUT/extra.json"
cmp "$B/supplement.json" "$OUT/extra.json"
"$I" -B unit_tests/pi1/mutation_fold.py --out "$OUT/sensitivity.json"
```

[主核对程序](fold_receipt.py)重读 A–H 的数组、模型动作字节摘要和独立复核回执，重算事件和几何评分。[补充核对程序](fold_supplement.py)重读 I–L 两轮的成像、动作与原始轨迹，复算末态高度，检查原始网格对照与不同网格的两轮记录。二者均不重跑 CUDA。敏感性检查仅对临时副本逐次注入一个错误，确认目标断言失败，再恢复副本统一重测。首次开发的尝试和例外见[测试台账](../unit_tests/pi1/fold_loop.md)。

## 3　输入和训练来源内的回放

严格校验[锁定清单](fold_sources.json)中 23 个数据文件、12 个模型及预处理文件。文件大小合计约 9.57 GB，放在缓存。已有缓存直接离线执行。空缓存首次运行时仅在第一个命令追加 `--fetch`，允许从清单中的公开修订获取文件。第二个命令需要 PATH 上的 REA 7.2.0。模型依赖自带的 tokenizer。元数据检查和原生张量数值检查并行保留。

```bash
"$I" -B -m evidence.fold_data "$ROOT" --with-policy --out "$OUT/calibration.json"
"$I" -B -m evidence.fold_replay "$ROOT" --out "$OUT/replay"
"$I" -B -m evidence.fold_lens "$ROOT" --out "$OUT/lens.json"
"$I" -B -m evidence.fold_audit --baseline runs/vla4090/towel \
    --replay "$OUT/replay" --out "$OUT/baseline-audit.json"
"$I" -B -m evidence.fold_loop "$ROOT" --out "$OUT/demo-only" --demo --cases
```

`demo-only` 只走公开示教，不能列入模型闭环成绩。时间索引由视频 PTS 和逐段元数据确定。推理在子进程执行，父进程只传当前状态、腕图、指令和随机噪声。完整块先落盘，执行前 25 帧。

## 4　按冻结清单重新仿真

以下实验使用同一个新的 `OUT`。全量重跑时间较长。应保留每个失败结果，重复检查时换新目录。第一段只组装原始运行器的命令行。后续运行器直接读取清单。

```bash
for plan in holdout ikdiagnostic ikretest forecast shoulder validate recover fixed; do
    cp "$B/$plan.json" "$OUT/$plan.json"
done
"$I" -B - "$ROOT" "$OUT" <<'PY'
import json, subprocess, sys
from pathlib import Path
cache, out = sys.argv[1], Path(sys.argv[2])
for group in json.loads((out / "holdout.json").read_text()):
    command = [sys.executable, "-B", "-m", "evidence.fold_loop", cache,
               "--out", str(out / "holdout" / group["name"])]
    for field in ("seed", "noise", "batch", "stride", "cycles", "side"):
        command.extend(["--" + field, str(group[field])])
    subprocess.run([*command, "--cases", *group["cases"]], check=True)
PY
for phase in ikdiagnostic ikretest forecast shoulder validate; do
    "$I" -B -m evidence.fold_extension "$ROOT" --plan "$OUT/$phase.json" --out "$OUT/$phase"
done
"$I" -B -m evidence.fold_recover "$ROOT" --plan "$OUT/recover.json" --out "$OUT/recover"
"$I" -B -m evidence.fold_fixed "$OUT" --fixed "$ROOT"
"$I" -B -m evidence.fold_fixed "$OUT" --learned "$ROOT"
```

`fixed` 只用首帧关节作为常量，无模型。新 G/H 同时有实时模型记录，E/F 引用原来的选择补抓记录。两者都使用同一个 `Probe`。模拟器在相应手第一次从开转闭时抑制附着，保持闭合不会自动补抓。无条件双手重试、仅观察、完全不试提均有独立历史。

## 5　重新积分、重渲染和独立模型复推

```bash
check_fold_group() {
    local phase="$1"
    shift
    "$I" -B -m evidence.fold_audit --resimulate --out "$OUT/$phase-audit.json" "$@"
    if [[ "$phase" != fixed ]]; then
        "$I" -B -m evidence.fold_repeat "$ROOT" --out "$OUT/$phase-repeat.json" "$@"
    fi
}
check_fold_group holdout "$OUT"/holdout/{A,B}/*
check_fold_group adjust "$OUT"/{ikdiagnostic,ikretest,forecast,shoulder}/{A,B}/*
check_fold_group validate "$OUT"/validate/{C,D}/*
check_fold_group recover "$OUT"/recover/{E,F}/*
check_fold_group fixed "$OUT"/fixed/{E,F,G,H}/*
check_fold_group learned "$OUT"/learned/{G,H}/*
"$I" -B -m evidence.fold_summary "$OUT/holdout" --out "$OUT/summary.json"
"$I" -B -m evidence.fold_transfer "$OUT" --development --verified --out "$OUT/adjust-summary.json"
"$I" -B -m evidence.fold_transfer "$OUT" --verified --out "$OUT/transfer-summary.json"
"$I" -B -m evidence.fold_recovery_summary "$OUT/recover" --verified --out "$OUT/recovery-summary.json"
"$I" -B -m evidence.fold_fixed "$OUT" --summary "$OUT/fixed-summary.json"
```

模型复推会跳过无模型的 hold 和 clock。fixed 的控制输入由独立规则逐元素核验。每个运行目录同时有 `report.json` 和 `trace.npz`。后者记录动作、关节、双爪、网格、目标、相机摘要及辅助诊断。正式模型推理会从保存的当前网格和姿态重建两路图像，核对原始哈希、实际输入、语言及状态令牌、动作字节。轨迹时钟包含首帧、650 次更新和末尾额外的 30 帧。独立复测看记录值和打分，跨次运行的计时字节不要求相等。

## 6　离线诊断与汇总

```bash
"$I" -B -m evidence.fold_contact "$OUT/validate" --out "$OUT/contact.json"
"$I" -B -m evidence.fold_guard "$OUT/recover" --out "$OUT/guard.json"
"$I" -B -m evidence.fold_wrists "$ROOT" --out "$OUT/wrists"
"$I" -B -m evidence.fold_wrists "$ROOT" --out "$OUT/wrists-repeat" --compare "$OUT/wrists"
"$I" -B -m evidence.fold_regions "$ROOT" --wrists "$OUT/wrists" --out "$OUT/regions"
"$I" -B -m evidence.fold_regions "$ROOT" --wrists "$OUT/wrists" --out "$OUT/regions-repeat" --compare "$OUT/regions"
"$I" -B -m evidence.fold_receipt "$OUT" --out "$OUT/verification.json"
```

单独校验开发期试提参数选择时用 `"$I" -B -m evidence.fold_pilot "$B" --out "$OUT/pilot.json"`。该命令重读归档 A/B 的肩部控制建议，按旧参数和调整后参数复现原探索轨迹。轨迹分叉后令牌与候选仍来自先前记录，不能当作对应新姿态的实时推理。未将这些轨迹算进正式批次。

## 7　回放与视频

浏览两份已打包的网页不依赖网络、模型、显卡或服务。验证浏览器使用 Node.js、Playwright 1.65.1 及与之兼容的无头 Chromium，可由 `NODE_PATH` 和 `PLAYWRIGHT_EXE` 指向现有安装。以下命令重建并比较原归档的两个页面。缓存须为新路径。主页面检查及视频生成读取项目根的已验证页面。

```bash
"$I" -B -m evidence.fold_page --root "$B" --cache "$OUT/page.json" \
    --summary "$B/summary.json" --out "$OUT/FOLD_LOOP.html"
"$I" -B -m evidence.fold_recovery_page --root "$B/recover" --cache "$OUT/recovery.json" \
    --summary "$B/recovery-summary.json" --out "$OUT/FOLD_RECOVERY.html"
cmp FOLD_LOOP.html "$OUT/FOLD_LOOP.html"
cmp FOLD_RECOVERY.html "$OUT/FOLD_RECOVERY.html"
node evidence/check_fold_page.cjs
node evidence/check_fold_recovery_page.cjs
node evidence/fold_video.cjs "$OUT/frames"
"$I" -B -m evidence.fold_encode "$OUT/frames" --out "$OUT/FOLD_LOOP.mp4"
```

页面只展示预先固定的第一行，组内计数来自全部行。主回放为 A 组第一行，补抓页为 E 组第一行，不能把两页当成同一条轨迹。视频是同步重绘，保留全部采样时刻，画面编码和网页里用于显示的压缩相机图不作模型输入。

## 8　补充对照

本节接第 6 节，使用同一个新的 `OUT`。重跑 I/J 和 K/L 用同一份策略，每个进程完整退出后才开始下一轮。网格重放不再调用策略。下方的第二轮会与第一轮检查相机、状态、接触、命令、关节和预测等数组，运行耗时和峰值显存除外。

```bash
cp "$B/optics.json" "$B/cadence.json" "$OUT/"
"$I" -B -m evidence.fold_optics "$ROOT" "$OUT" --out "$OUT/optics"
"$I" -B -m evidence.fold_optics "$ROOT" "$OUT" --out "$OUT/optics-repeat" --compare "$OUT/optics"
"$I" -B -m evidence.fold_relief "$OUT" --out "$OUT/relief.json"
"$I" -B -m evidence.fold_relief "$OUT" --replay --out "$OUT/grid.json"
"$I" -B -m evidence.fold_relief "$OUT" --replay --out "$OUT/grid-repeat.json"
cmp "$OUT/grid.json" "$OUT/grid-repeat.json"
"$I" -B -m evidence.fold_timebase "$ROOT" --plan "$OUT/cadence.json" --out "$OUT/cadence"
"$I" -B -m evidence.fold_timebase "$ROOT" --plan "$OUT/cadence.json" --out "$OUT/cadence-repeat" \
    --compare "$OUT/cadence"
"$I" -B -m evidence.fold_supplement "$OUT" --out "$OUT/supplement.json"
```

首次间隔对照使用 `evidence.fold_cadence` 独立按动作长度计算正运动学，触发前缀核对，保留在原归档 `cadence-pilot`。新运行采用[相同正运动学批形](../docs/superpowers/specs/2026-12-17-fold-timebase.md)，继续用原评分器、判据及场景。只重算网格时，将前述两条带 `--replay` 的命令的数据源由 `"$OUT"` 改成 `"$B"`，再用 `cmp "$B/grid.json" "$OUT/grid.json"` 检查。重新运行程序的输出 SHA-256 会受计时和显存字段影响，不能直接比较声明中包含这些字段的整包哈希。快速核对使用原文件，要求回执逐字节相同。

## 9　查验间隔对照的修正范围

仅用于保留了首次报错批次的原始归档。核对两次运行间是否只有几何计算末位改变，首轮与修正后的预测、命令、接触、网格、画面和最终事件必须能对应。与正式两轮完全重跑间的逐值核验分开执行。

```bash
"$I" -B - "$B" "$OUT/timebase-check.json" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
from evidence.fold_quality import load
from evidence.fold_cadence import paired
from evidence.fold_audit import check

base = Path(sys.argv[1])
observations = {}
for group in "KL":
    for mode in ("common", "varied"):
        comparison = []
        before = []
        for stride in (25, 10):
            key = f"{group}/{mode}.{stride}"
            a, original = load(base / "cadence-pilot" / key)
            b, fixed = load(base / "cadence" / key)
            check(a.keys() == b.keys() and original["config"] == fixed["config"], "setup changed")
            changed = [k for k in a if k not in {"ms", "peak_bytes"} and
                       (a[k].dtype != b[k].dtype or not np.array_equal(a[k], b[k]))]
            check(set(changed) <= ({"jaw", "tip"} if stride == 10 else set()), "unexpected change")
            check(all(x[name] == y[name] for x,y in zip(original["rows"], fixed["rows"], strict=True)
                      for name in ("both","first_pin","released","stable_release","pair_mm","screen")),
                  "outcome changed")
            entry = dict(before=original["sha256"], after=fixed["sha256"], changed=sorted(changed),
                         max_delta_m=float(np.max(np.abs(a["tip"]-b["tip"]))))
            observations[key] = entry
            before.append(a)
            comparison.append(b)
        paired(*comparison)
        entry["max_original_prefix_delta_m"] = float(np.max(
            np.abs(before[0]["tip"][:, :11] - before[1]["tip"][:, :11])))
with Path(sys.argv[2]).open("x") as f:
    json.dump(observations, f, indent=2, allow_nan=False)
PY
cmp "$B/timebase-check.json" "$OUT/timebase-check.json"
```

## 10　只跑一个完整的双手抓空批次

已具备第 1、3 节依赖和公开输入缓存时，可直接对 G 组 16 个场景重跑。设置第 1 节变量即可，不用先做第 4–9 节。共 416 个实时模型建议，重跑后检查每个动作块、各阶段视觉、关节、实际附着和全部表面记录。输出放在新的 `OUT/recovery-check`。

```bash
"$I" -B - "$ROOT" "$B" "$OUT/recovery-check" <<'PY'
import json, sys
from pathlib import Path
import torch
from evidence.fold_data import episodes, source
from evidence.fold_policy import Client
from evidence.fold_fixed import inspect, plan
from evidence.fold_quality import load
from evidence.fold_optics import compare_trace
from evidence.fold_recover import run
from evidence.fold_audit import check, verify
from evidence.fold_wrists import digest

root, base, out = map(Path,sys.argv[1:])
torch.backends.cuda.matmul.allow_tf32 = False
group = next(g for g in plan(base) if g["name"] == "G")
case = "large.select.both"
before, info = load(base / "learned" / "G" / case)
initial = episodes(source(root, "data"))[0][0][0]
with Client(root) as policy:
    check(policy.meta == info["config"]["model"], "changed policy")
    run(initial, policy, group, case, out)
now, result = load(out)
compare_trace(before, now)
rows = inspect(now, result, group, case, fixed=False)
check(result["rows"] == info["rows"], "different scores")
proof = verify(out, replay=True)
proof.update(previous=info["sha256"], action_sha256=digest(now["sample"]),
             compared_fields=sorted(set(now) - {"ms","peak_bytes"}),
             queries=group["batch"] * group["cycles"],
             strict=sum(int(v["strict"]) for v in rows),
             restored=sum(v["restored"] for v in rows),
             wrong_release=sum(v["unnecessary_releases"] for v in rows))
(out / "check.json").write_text(json.dumps(proof, indent=2, allow_nan=False))
print(proof)
PY
```

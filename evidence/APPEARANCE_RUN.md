# 双腕成像、直接控制与分段接管的复核

> 本页记录原实验的命令和目录约定。请使用自己的 Python 环境和空输出目录。历史校验清单、逐帧页面、运行计划与原始数据未附带。首次生成请先配置环境，跳过依赖历史档案的比较命令。仅运行单元测试可直接参考[项目首页](../README.md)。

从仓库根目录 用 Bash 执行。依赖、权重与素材来源承接[原折布环境](FOLD_RUN.md)第 1 节及[双腕时序](../WRIST_TIMING.md)第 5 节。以下实验只读取文件、加载固定权重和运行本地仿真。没有 ROS 节点、硬件驱动、训练、真机发布器或在线推理服务。[主报告](../WRIST_APPEARANCE.md) · 独立复核页（本地生成） · 逐层验收

## 一　校验本地记录

```bash
set -euo pipefail
I="$HOME/miniconda3/envs/isaaclab/bin/python"
E="$HOME/.cache/pi1-rebuild/fold-loop"
D="$HOME/.cache/pi1-rebuild/gpu4090"
ROOT="$E/hf"
B=runs/fold_loop
W=runs/wrist_timing
A=runs/wrist_appearance
export LEROBOT_PYTHON="$HOME/miniconda3/envs/isaaclab3/bin/python"
export LEROBOT_PATH="$E/refsite:$E/sources/l071"
export PYTHONPATH="$E/physics:$D/site" PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
sha256sum --quiet -c "$W/verified.sha256"
sha256sum --quiet -c "$A"/{regions,regions-raw,camera,loop,contact,continuation,handover,first-block,verified}.sha256
"$I" -B -m unittest discover -v
```

`regions`、`camera`、`loop`、`contact` 分别锁定 PA1 到 PA4 对照。PA6 的 `continuation` 记录 O/P 开跑前的研究设计，`handover` 记录分段运行前的程序与来源。清单内相对路径均从项目根解析。生成新结果时保留本次目录。若只验证页面，从已存在的 `A` 直接到第五节。

## 二　另建输出目录，准备数据和相机

固定的 [HandUMI 权重版本](https://huggingface.co/NONHUMAN-RESEARCH/handumi-openarm-562-640-pi05/tree/86abb66ab96051f67aaca41e235adf69c6bf5b93)和[OpenArm 重定向数据](https://huggingface.co/datasets/murobotics/handumi-towel-openarm-562-640/tree/3e3ba6d1ab3b3490e4a9ced946374e84797d9860)与前一阶段相同。先备齐原版的 `$B/regions`、`$W/pass1` 及固定原始会话和标定。新增文件及校验值见 [36–67 段](appearance_sources.json)和 [68–99 段](contact_sources.json)。仅缺新增缓存时，在第一次调用 `appearance_regions` 和 `appearance_contact` 时各加 `--fetch`。不从元数据猜测未登记的挂载点。

```bash
ARCHIVE="$A"
A=$(mktemp -d "$PWD/runs/appearance-check-XXXXXXXX")
SITE=$(mktemp -d "$E/camera-check-XXXXXXXX")
printf '%s\n' "$A" "$SITE"
patch --silent --batch --output="$SITE/contact_projection.py" \
  evidence/appearance_camera.py < evidence/appearance_layers.patch
printf '0a86bcf218750efa80f208910595dc1921088c955e5ff766cd2129483c7d9f5e  %s\n' \
  "$SITE/contact_projection.py" | sha256sum -c -
"$I" -B -m evidence.appearance_regions "$ROOT" "$W" "$A/regions"
"$I" -B -m evidence.appearance_geo "$ROOT" "$E/timing-279-info.json" "$A/geometry.json"
cmp "$A/geometry.json" "$ARCHIVE/geometry.json"
"$I" -B -m evidence.appearance_replay "$ROOT" "$W" "$B" "$A" --demo
"$I" -B -m evidence.appearance_replay "$ROOT" "$W" "$B" "$A"
"$I" -B -m evidence.appearance_integrity "$ROOT" "$W" "$B" "$A" early
```

相机标定与重复渲染必须使用原始关节批形状，避免浮点运算改变个别像素。上面的小补丁只作用于新目录的模块，原相机仍在原路径。策略进程在 `isaaclab3` 中独立加载。不要在同一张 4090 同时启动两份策略。时间统计依赖当时的桌面和其他负载。

## 三　从初态运行全部闭环，再检查接管

```bash
"$I" -B -m evidence.appearance_loop "$ROOT" "$A" --stage prepare
for step in loop repeat audit; do
  "$I" -B -m evidence.appearance_loop "$ROOT" "$A" --stage "$step"
done
"$I" -B -m evidence.appearance_result "$ROOT" "$A" "$A/loop-summary.json"
PYTHONPATH="$LEROBOT_PATH" "$LEROBOT_PYTHON" -B -m evidence.appearance_tokens \
  "$ROOT" "$A" "$A/tokens.json"
"$I" -B -m evidence.appearance_reach "$A" loop
export PYTHONPATH="$SITE:$PYTHONPATH"
"$I" -B -m evidence.appearance_native "$ROOT" "$A" --stage prepare
"$I" -B -m evidence.appearance_contact "$ROOT" "$B" "$A" --check-images
"$I" -B -m evidence.appearance_contact "$ROOT" "$B" "$A"
"$I" -B -m evidence.appearance_contact_score "$ROOT" "$A"
"$I" -B -m evidence.appearance_integrity "$ROOT" "$W" "$B" "$A" contact
"$I" -B -m evidence.appearance_handover "$ROOT" "$A" --stage prepare
for step in run repeat audit; do
  "$I" -B -m evidence.appearance_native "$ROOT" "$A" --stage "$step"
done
PYTHONPATH="$LEROBOT_PATH" "$LEROBOT_PYTHON" -B -m evidence.appearance_contact_score \
  "$ROOT" "$A" --tokens
"$I" -B -m evidence.appearance_integrity "$ROOT" "$W" "$B" "$A" counts
"$I" -B -m evidence.appearance_reach "$A" native
for step in run repeat audit; do
  "$I" -B -m evidence.appearance_handover "$ROOT" "$A" --stage "$step"
done
PYTHONPATH="$LEROBOT_PATH" "$LEROBOT_PYTHON" -B -m evidence.appearance_ledger \
  "$A" tokens --root "$ROOT"
"$I" -B -m evidence.appearance_ledger "$A" handover
```

PA6 要求先有 `native.json` 证明同一行的纯几何动作、相机与物理均已重演。右手分支从零重放右侧命令，左侧保持初态。接管分支按第 100、150 或 275 帧后的第一个请求开始，取绝对周期的噪声。对 `flat` 每次按本分支更新后的关节重绘平布，`blank` 使用空任务和实际状态。保持组没有动作采样。源程序在验收时单独核对前段和策略命令，复用通用运动学与严格判分。后半段模型对照不能证明从头自主完成。

另按[释放时序复算](WRIST_RELEASE.md)核查已有 772 条轨迹，再按[拉伸与首步位移](WRIST_LOAD.md)检查其中 384 条带双持前段的轨迹。两项均只解释结果，不计入新增试次。

## 四　独立进程重算离线动作

```bash
"$I" -B -m evidence.appearance_regions "$ROOT" "$W" "$A/replica/regions"
"$I" -B -m evidence.appearance_replay "$ROOT" "$W" "$B" "$A" --output replica/camera
"$I" -B -m evidence.appearance_offline "$A" "$W" "$A/offline.json" --repeat "$A/replica"
cp -n "$A/mount.json" "$A/replica/mount.json"
cmp "$A/mount.json" "$A/replica/mount.json"
"$I" -B -m evidence.appearance_contact "$ROOT" "$B" "$A/replica"
"$I" -B -m evidence.appearance_ledger "$A" copies
```

原始输入摘要、所有归档字段和预测字节均比较。重复数不增加样本量。同一进程内的多种对照共享噪声与场景。模型计时、显存单独记录，不用于判定重复性。中断后先检查已经写成的 `report.json`、数组摘要和临时目录。清单、标定和准备阶段只需生成一次。推理程序按完整的批次目录复查，保留未完成的临时文件供排查，不混入正式计数。

闭环全部条件的第二次计算按[独立复跑清单](APPEARANCE_RECHECK.md)执行。现有数据可单独运行最后一节的逐数组比较，无需启动模型。

## 五　生成与检查离线复核页

```bash
PROOF=$(mktemp -d "$PWD/runs/appearance-page-XXXXXXXX")
"$I" -B -m evidence.appearance_page "$A" "$PROOF/WRIST_APPEARANCE.html"
test ! -f WRIST_APPEARANCE.html || cmp WRIST_APPEARANCE.html "$PROOF/WRIST_APPEARANCE.html"
export NODE_PATH="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules"
export PLAYWRIGHT_EXE="$HOME/.cache/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-linux64/chrome-headless-shell"
node evidence/check_appearance_page.cjs "$PROOF/WRIST_APPEARANCE.html" "$PROOF/page.json"
```

上述浏览器路径对应这台机器。交付页将数值按组压缩并嵌入，不依赖原视频或外部地址。普通查看用支持 `DecompressionStream` 的现代浏览器。检查程序使用离线无头 Chromium，在 320、390、740、1024、1440 像素宽度验证数据、播放、事件位置和页面溢出。在本机相同依赖下生成页面时，文件应可逐字节复现。

## 六　单卡分批用时

只读原始 16 行一批的运行，排除几何、保持和重复批。每次同时处理 16 行，`ms` 在每行各存一次，只计一次。去掉各批第一个调用后先取批内前向中位数，再跨批统计。模型的峰值分配是 [独立模型进程](fold_policy.py) 的 PyTorch 统计，未包含桌面和求解器。运行秒数是批次内部时钟，不含加载权重和事后复核。不同阶段与时段没有随机交错，不能解释成分辨率的因果耗时差。

```bash
"$I" -B - "$A" <<'PY'
import json,sys
from pathlib import Path
from statistics import median
import numpy as np
from evidence.fold_quality import load
from evidence.appearance_offline import write_json
p = Path(sys.argv[1])
runs={}
for folder, counts in [('loop',56),('native',32),('handover',36)]:
    rows={}
    for sub in sorted((p/folder).glob('*/*/report.json')):
        if sub.parent.name.endswith('.partial'):
            raise ValueError("unfinished batch")
        t,r=load(sub.parent)
        if '.clock.' in sub.parent.name or sub.parent.name.endswith('.hold'):
            assert 'ms' not in t or not t['ms'].any()
            continue
        a=t['ms']
        assert a.shape[0]==16 and a.shape[1]>1 and np.all(a==a[:1])
        assert np.isfinite(a).all() and a.min()>0
        seconds=r["config"]["seconds"]
        rows[str(sub.parent.relative_to(p))] = dict(cycles=a.shape[1], full_s=seconds,
            median_ms=median(a[0,1:]), max_ms=float(np.max(a[0,1:])),
            peak_GiB=int(t["peak_bytes"].max()) / 2**30)
    assert len(rows)==counts
    v=[r["median_ms"] for r in rows.values()]
    w=[r["full_s"] for r in rows.values()]
    runs[folder] = dict(n=len(v), batches=rows, calls=sum(r['cycles'] for r in rows.values()),
        median_ms=median(v), min_ms=min(v), max_ms=max(v), median_s=median(w),
        peak_GiB=max(r["peak_GiB"] for r in rows.values()))
    print(folder, {k:h for k,h in runs[folder].items() if k!='batches'})
write_json(p / "inference-cost.json",runs)
PY
```

## 七　从同一初态交叉重放首块

对照依据见[首块研究](WRIST_PREFIX_SOURCES.md)与验证计划。只需同一版仿真和已完成的 O/P 几何及接管输出，不加载模型。原始文件 `$A/first-block.sha256` 使用项目根相对路径。若在另一个目录重新推理，计时会使归档摘要变化。先按第三节完成新目录的来源核对，再为新目录单独生成清单，不能替换原档。以下首段只用于新目录。

```bash
test ! -e "$A/first-block.sha256"
sha256sum evidence/appearance_block.py tests/test_appearance_block.py evidence/WRIST_PREFIX_SOURCES.md unit_tests/pi1/appearance_first_block.md "$A"/{handover.sha256,handover.json,native.json,ledger-handover.json} > "$A/first-block.sha256"
sha256sum -c "$A/first-block.sha256"
sha256sum "$A/first-block.sha256"
```

正式计算的两次调用在独立进程里先后执行。要单独核对本机已有结果，保留摘要核对并只执行带 `--verify` 的一行，去掉日志重定向和 `tee`，避免改变已经留档的日志。

```bash
sha256sum --quiet -c "$A/first-block.sha256"
"$I" -B -m evidence.appearance_block "$A" 2>&1|tee -a "$A/first-block.log"
"$I" -B -m evidence.appearance_block "$A" --verify 2>&1|tee -a "$A/first-block-repeat.log"
sha256sum --quiet -c "$A/first-block.sha256"
```

每行指标和来源按布尺寸、时点和输出来源分组。每行的 `delta` 只统计该次 25 步，`at_end_mm` 取最后提交步，`pair_mm` 取另保持 30 步后的时刻。前缀和整段的超限量分别列出。第 275 帧切入才有 `screen` 与 `strict`，仅表示截短的停止对照。复算结果比较每批原始数组的字段名、数据类型、形状、全部字节、归档摘要和整份逐行结论。

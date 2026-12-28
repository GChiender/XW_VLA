# 左爪为什么没有张开

2026-12-27 · RTX 4090 · HandUMI π₀.₅ · [逐段检查开度](WRIST_TIMING.html) · [计分原件](runs/wrist_timing/score.json) · [回放时钟](runs/wrist_timing/reference.json) · [标定与图像](runs/wrist_timing/pixels.json)

**原始闭环的左爪在首次张开之前已卡住。** 重算[上一轮](FOLD_LOOP.md)的 C、D 两批大布直控轨迹，32 条都从双爪闭合开始。右爪 32 条都先张开再闭合，左爪 0 条达到 12 毫米。两只手都没有抓住布。左爪在原始指令前缀和执行状态中的最大开度同为 **5.683 毫米**。在这个指标上，未见执行器把达到阈值的指令截掉。

**启动和闭合需要分开验证。** 固定示教状态时，换成同段较早的左腕画面会显著推迟左爪启动。把右腕真实中心补到双腕合成图上也能触发左开，但往往太早。左右闭合则都对本侧中心的图像变化敏感。还不能确定具体视觉线索，保持控制器不变。

## 1　闭环与离线回放的区别

旧闭环为 36×48 厘米布、无横移、两批各 16 条。按 30 Hz 模拟，每次预测 50 步，取前 25 步执行，26 轮后保持 30 帧。[核验程序](evidence/fold_audit.py)从原始模型输出复算命令、关节执行、双阈值与抓取标志。只有 C 的第 5 条、D 的第 0 和 6 条在未采用的后 25 步内预测过左爪张开，最先出现于各自第 20、15、13 轮的第 50、50、47 步。轮和轨迹从 0 计，动作从 1 计。延长执行会改变后续观测，没有据此推断成功率。

本次新测把记录状态固定，只改送入模型的两路图像。每个观察点的 4 个噪声种子在 12 种输入间对应，每个观察点之间另取种子。[模型](https://huggingface.co/NONHUMAN-RESEARCH/handumi-openarm-562-640-pi05/tree/86abb66ab96051f67aaca41e235adf69c6bf5b93)和[重定向数据](https://huggingface.co/datasets/murobotics/handumi-towel-openarm-562-640/tree/3e3ba6d1ab3b3490e4a9ced946374e84797d9860)与上轮一致。录像来自手持夹具，OpenArm V1 的关节由逆解得到。此次没有训练、真机动作、新闭环轨迹或 Isaac Sim 物理仿真。使用公开 π₀.₅ 作外部对照，未使用官方 π₁ 权重。

前 36 段是左右腕首个视频分片的完整交集。0–9 为已测段，10–35 为扩展段，全部在训练来源内。**一格为 36 段 × 4 次，共 144 次采样，独立录像最多 36 段。** 实录中右爪首次闭合比左爪首次张开早 28–85 帧。左爪在两个观察点开度均为零。故用同一段的两张腕图互换，避免仅凭左爪已张开来区分阶段。

## 2　左爪启动的两个观察点

按[事前记录](unit_tests/pi1/wrist_timing.md)，首个达到 12 毫米的预测步从 1 计。提前 13 帧观察，首次达到落在第 8–18 步算按时。提前 32 帧观察，第 1–25 步达到均算过早。表中两列分别希望高、低。末列为事后检查，同段 4 次均按时且早窗口 4 次均未提前的段数。两个观察点的噪声不绑定，未把两次预测拼成连续动作。

| 腕图输入 | 按时 /144 | 过早 /144 | 两项都满足 /36 |
|---|---:|---:|---:|
| 原实录 | 133 | 1 | 30 |
| 另一时刻左腕整图 | 2 | 127 | 0 |
| 另一时刻右腕整图 | 131 | 1 | 30 |
| 另一时刻双腕 | 2 | 134 | 0 |
| 另一时刻左腕中心 | 107 | 7 | 16 |
| 另一时刻右腕中心 | 130 | 1 | 29 |
| 合成左腕中心 | 122 | 9 | 21 |
| 合成左腕整图 | 124 | 68 | 10 |
| 合成右腕整图 | 27 | 1 | 1 |
| 合成双腕 | 5 | 1 | 0 |
| 合成双腕补回真实左腕中心 | 9 | 0 | 0 |
| 合成双腕补回真实右腕中心 | 115 | 79 | 2 |

- **左腕整图提供了时机线索。** 把观察点换成早 19 帧的左腕图，配对后丢失 131 次按时张开，新增 0 次。首次达到阈值的中位数从第 14 步推迟到第 26 步。67 次在前 25 步内越阈，77 次延至后半段。反向替换在更早的观察点使用了未来图，仅作离线诊断。只替换左腕中心仍有 107 次按时，整幅变化的影响更大。没有单独把作用分配给某个像素或物体。
- **右腕的合成差异需要单独查。** 右腕换成早 19 帧的实录仍有 131 次按时，换成合成整图只剩 27 次。双腕合成时补回右腕中心，按时从 5 次增到 115 次，过早从 1 次增到 79 次，后者涉及 26 段。仅按启动次数会得出错误的改进方向。
- **扩展段复核。** 原图在前 10 段为 31/40，另 26 段为 102/104。左腕换早图分别为 2/40、0/104。合成双腕补回右腕中心分别为 26/40、89/104，过早分别为 24/40、55/104。原图仍有 2、4、6、13、33 号段的部分采样偏晚。只有零基第 6 段的左开两观察点跨右合，右爪从 14.84 毫米变为 0.62 毫米。剔除这段后原图和换早左腕分别为 133/140 与 2/140，正文保留原分母。

## 3　首次闭合更依赖本侧中心

闭合阈值为 7 毫米及以下。提前 13 帧观察，同样按第 8–18 步算按时。目标腕指正在判分的一侧。合成图基于当前记录关节和平铺布假设，腕机与手指外观沿用旧版估计。中心均为 320×240 上横向 [112,208)、纵向 [72,168) 的矩形。

| 输入 | 左合 /144 | 右合 /144 |
|---|---:|---:|
| 原实录 | 144 | 141 |
| 早 19 帧的目标腕整图 | 0 | 0 |
| 早 19 帧的目标腕中心 | 0 | 1 |
| 早 19 帧的另一腕中心 | 144 | 141 |
| 合成目标腕中心 | 0 | 0 |
| 合成双腕 | 12 | 1 |
| 合成双腕补回真实目标腕中心 | 107 | 138 |
| 合成双腕补回真实另一腕中心 | 0 | 4 |

另一腕中心互换同样产生拼接边界，按时次数保持。整体替换目标腕没有矩形拼接边界，仍出现延迟。这些对照减弱了“全由拼接缝引起”的解释。图中同时变化的手指、布边、遮挡、光照与视角尚未拆开。越阈也不能确认抓住。

## 4　独立核验图像和记录时钟

按[锁定的原始记录与扩展段](evidence/wrist_timing_sources.json)和[原有视频文件](evidence/fold_sources.json)复核。36 段重定向数据共 14,763 行，每段补回最后一个动作指向的状态，共 14,799 行。原始 Feetech 归一值乘以 0.088 米后，两手与对应开度逐值相同。将段内帧号加上各自视频起始时间乘 30，以 PTS 解码，避免逐段少一行带来的错位。

- 双腕减去 Feetech 的记录采样时间范围为 −32.66 至 +23.74 毫秒。左、右腕段内采样序号各有 213、263 次重复，顶视为 51 次。报告里的 `skips` 只指相邻序号差大于 1 的间隔数，多速率采集时不能解作丢帧数。设备标记健康不能证明同时曝光。
- 左开前两观察点的实际腕机采样间隔为 629.19–667.68 毫秒，中位数 633.35 毫秒。将[顶视相机](https://github.com/murobotics-ai/handumi-sw/blob/55e1e6e1f2a490029dec2548d754a28bd7d2ba64/src/handumi/cameras/zedmini.py#L23-L39)留在策略输入之外，按既有[黄色阈值](evidence/fold_lens.py)对 646 个不重复帧取可见掩膜。左开前相隔 19 帧的交并比中位数为 0.9921，与相邻一帧的 0.9973 相近，36 段中有 35 段前者较低。左合、右合的 19 帧中位数分别为 0.9881、0.9880。顶视与左右腕记录时差最大分别为 37.69、35.06 毫秒。整体投影大部分重合仍可能局部移动，遮挡、颜色和曝光都影响结果。
- [对应会话的标定](evidence/WRIST_TIMING_SOURCES.md)与本地原始姿态变换核对后，用 OpenCV 鱼眼投影复算工具中心。左为 (165.17, 118.19)，右为 (162.11, 123.31)，均在既定中心区域。手眼拟合平移 RMS 分别为 3.535 和 3.370 毫米，仅描述拟合残差。没有经过同步布角或接触实测的校正。不能直接给重定向的 OpenArm 关节再乘一次手持设备的外参。

**下一步。** 固定同一右腕的夹爪间距与拍摄姿态，分别对照手指轮廓、布边遮挡和背景，连同左腕时序一起测。只有同时检查提前和按时两个窗口，才能区分“更常张开”和“张开时机更准”。当前 36 段已用于分析。新的闭环主张仍需未参与选择的场景、独立的抓取与布形记录，并与原始直控和纯几何基线比较。

独立重建了 144 个观察点 × 12 种输入 × 2 路的 3,456 幅腕图，核对了每次替换的像素区域和存档摘要。左闭合前 13 帧的目标中心共 9,216 像素，黄色像素中位数由实录 3,467 降为合成 2,425.5。右闭合对应为 4,357.5 和 2,238.5。这说明颜色或可见面积存在差异，不能仅凭计数归因为布形错误。

## 5　复核入口

[研究与版本](evidence/WRIST_TIMING_SOURCES.md) · [实验约定](unit_tests/pi1/wrist_timing.md) · [两次输出](runs/wrist_timing/pass1/report.json) · [第二次](runs/wrist_timing/pass2/report.json) · [逐段统计](runs/wrist_timing/score.json) · [测试留证](unit_tests/pi1/wrist_results.md)

两次分别启动进程。每次 36 段 × 4 观察点 × 12 输入 × 4 噪声，计 6,912 个 50×16 动作块。两次 NPZ 逐字节一致，7 个数组逐项核对，第二次不增加样本数。原 10 段闭合的 20 个观察点 × 5 输入 × 4 次采样，共 400 个既有输出均重现。主环境 isaaclab 使用 PyTorch 2.7.0+cu128，isaaclab3 策略进程使用 2.11.0+cu130、LeRobot 0.7.1、Transformers 5.22.2。每次 432 批，每批 16 个动作块。去除首批后模型前向中位数为 733.33 和 737.02 毫秒，策略进程 PyTorch 峰值分配均为 10.40 GiB。这些数值不包含完整闭环开销。

运行时推理脚本的[冻结副本](runs/wrist_timing/wrist_timing.py.frozen)按原始摘要保留。复跑后仅移除未用的 SIDES 导入并格式化，剔除该导入后已核对语法树一致。original.sha256 将旧清单中脚本路径改指冻结副本，verified.sha256 覆盖现用代码与结果。

### 只用仓库内的记录复算

在仓库根目录运行，使用装有 NumPy 和 PyTorch 的 Python。下列命令无需下载录像和权重。这里选入了上一版的两份闭合预测与 C/D 两批直控轨迹。两次新推理都保留，计数只用一次。测试日志中的本机路径已替换，公开清单按替换后的文件计算。归档中的 frozen.sha256 对应推理时源文件，核验请用指向当时副本的 original.sha256。

```bash
set -euo pipefail
W=runs/wrist_timing
sha256sum --quiet -c "$W/original.sha256" "$W/verified.sha256"
cmp "$W/pass1/samples.npz" "$W/pass2/samples.npz"
python -B - <<'PYTHON'
from pathlib import Path
import json
from evidence.fold_regions import prior
from evidence.wrist_score import direct, score, sensitivity
from evidence.wrist_page import build
w = Path("runs/wrist_timing")
r = json.loads((w / "score.json").read_text())
a = prior(w / "pass1")[1]
assert score(a) == (r["summary"], r["rows"])
assert direct(Path("runs/fold_loop")) == r["direct"]
assert sensitivity(a, a["ids"][0::4, 2] - a["ids"][3::4, 2]) == r["post_hoc"]
assert build(w) == Path("WRIST_TIMING.html").read_text()
print("144 observations, 6912 action chunks, 32 direct rollouts and HTML verified")
PYTHON
```

### 在 4090 上重新推理

在当前仓库根目录按[折布复核第 1 节](evidence/FOLD_RUN.md)设定 Bash 环境并按其第 3 节准备原有固定权重和数据。保持工作目录为当前克隆，所需旧结果已随仓库提供。推理与图像复核分开运行。首次需要补取扩展数据时在 `wrist_timing` 命令后加 `--fetch`，缺上游标定时在 `wrist_pixels` 后加同一参数。只下载清单中固定版本并核对 SHA-256。本地原始图像与权重不随报告分发。

```bash
W=runs/wrist_timing
sha256sum --quiet -c "$W/original.sha256"
sha256sum --quiet -c "$W/verified.sha256"
"$I" -B -m unittest discover -v
OUT=$(mktemp -d "$PWD/runs/wrist-check-XXXXXX")
for i in 1 2; do
  "$I" -B -m evidence.wrist_timing "$ROOT" "$B" "$OUT/pass$i"
done
"$I" -B -m evidence.wrist_reference "$ROOT" "$OUT/reference.json"
"$I" -B -m evidence.wrist_pixels "$ROOT" "$B" "$OUT" "$E/timing-279-info.json"
"$I" -B -m evidence.wrist_score "$ROOT" "$B" "$OUT"
"$I" -B -m evidence.wrist_page "$OUT" "$OUT/widths.html"
cmp "$W/reference.json" "$OUT/reference.json"
cmp "$W/pixels.json" "$OUT/pixels.json"
cmp "$W/pass1/samples.npz" "$OUT/pass1/samples.npz"
cmp WRIST_TIMING.html "$OUT/widths.html"
```

只复核现有预测时，将两个 `pass` 目录链接到新建的 `OUT` 内，跳过双次推理。两次计时与内存记录分别保留，不要求相等。

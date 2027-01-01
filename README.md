# XW_VLA · π₁ 原理重建与 OpenArm 离线实验

从 [Physical Intelligence 于 2026-12-16 发布的 π₁](https://www.pi.website/blog/pi1) 出发，检验模型能否按指令选取视觉目标，用同一生成专家同时学习动作和未来画面，执行时再去掉视频分支。

本工程用 PyTorch 从随机初始化训练了 **321,677 个参数**的缩小版。附带的权重只适用于这里的红蓝目标任务。没有取得 π₁ 权重、私有训练数据或 API 轨迹，无法检验与官方模型逐输入一致，也未做真实机器人测试。官方 [OpenPI](https://github.com/Physical-Intelligence/openpi) 目前列出的公开模型到 π₀.₅。

## 落点可达性、下降拉伸与减少几何辅助

在同一批 64 个仿真场景中，修正落点和下降路径后，完整通过从 59 条增至 64 条。把落点引导推迟到第 375 帧，引导行程占比降至 55.36%，仍通过 64 条。撤掉末段落点运动后，43 条曾平面对齐，全部 64 条都未松手。控制器仍有预抓、方向和开度约束。

[分组结果与局限](LANDING.md) · [几何推导](evidence/LANDING_SOURCES.md) · [复算 2,464 条记录](evidence/landing_20270101/public_recompute.py) · [运动函数](evidence/landing_20270101/controller.py)

## 双角越过折线、对齐和双爪释放

双臂暂停 75 帧后，在同一批 16 个场景中，固定时刻允许松手完整通过 11/16，等两爪到位并收到双侧开爪请求后同步释放为 16/16。全程有几何预抓与翻折辅助。原随动策略持续双持越线仍为 0/64。

[验证报告](CREASE_RELEASE.md) · [数据和复算说明](evidence/crease_release_20261229/README.md) · [联动控制代码](evidence/crease_release_20261229/controller.py) · [两张配对图（HTML）](evidence/crease_release_20261229/charts.html)

## 双抓后左臂接管与双臂随动

在 48 个预置双抓的配对场景中，固定三维爪距、按模型幅度上抬左爪，首帧 0/48 超过拉伸上限。固定高度、按模型幅度拉开两爪，48/48 超限。随动控制让这批仿真全程超限降到 0/48，但最终对齐误差增大，严格折布仍为 0/48。

[验证报告和图表](TAKEOVER.md) · [接管代码](evidence/takeover_20261229/bridge.py) · [双臂随动代码](evidence/takeover_20261229/carry.py) · [逐行数据](evidence/takeover_20261229/public_rows.json) · [复算脚本](evidence/takeover_20261229/public_recompute.py)

## 左臂下降与右爪持续抓持

在 32 个配对场景、256 条辅助轨迹中，右侧连续抓持 132 条，模型完成左侧新抓 0 条。另用几何路径先抓住两角，模型接手左臂的首帧，32 条全部超过 15% 的局部拉伸上限。只把左臂七轴改为保持原位或延续几何路径，两组当帧均未超限。辅助实验均未通过完整折布判据。

[协同验证](HOLD_DESCENT.md) · [逐行数据](evidence/hold_descent_20261229/public_rows.json) · [标准库复算](evidence/hold_descent_20261229/public_recompute.py)

## 双腕抓角验证 · 位置与闭合时机

两批 32 条自主仿真均未抓住布角。左爪从未进入 9 毫米抓取范围，右爪经过范围时仍张开。对 3 条轨迹中的 19 个时刻逐个回放，单帧改令产生 8 次短暂附着，全部在下一帧松开，布面没有移动。

[验证报告](GRASP_WINDOW.md) · [逐条数据](evidence/grasp_window_20261229/public_rows.json) · [标准库复算](evidence/grasp_window_20261229/public_recompute.py)

## 双腕折布配对验证 · 自适应交换夹爪指令

在两组仿真中，原策略和干预组各自从相同的画面、状态、噪声和首轮模型输出开始。**两组均未实现双抓。** 在新种子下，左爪最大开度从 1.55 毫米增至 38.04 毫米，却仍未抓住布料。右爪记录到的 82 个抓持帧全部来自同一条轨迹。

[配对报告](evidence/windows_20261229_b/README.md) · [逐行评分](evidence/windows_20261229_b/strict_score_recompute_all.json) · [抓持与指令计数](evidence/windows_20261229_b/count_audit.json)

当模型预测的 50 步中左爪最大开度不足 12 毫米、右爪达到 12 毫米时，干预组交换两路开度指令，执行前 25 步后重新观测。干预只用于诊断。新增 48 条轨迹，另复用历史基线 16 条配对。可执行 `python -I -B evidence/windows_20261229_b/public_recompute.py` 复核随附数据。

## Windows 双腕折布验证 · RTX 5060 Ti

冻结的 HandUMI π₀.₅ 策略在新种子的 16 条仿真轨迹中严格通过 **0/16**。左爪最大开度仅 1.67 毫米。用历史基线的种子交换两路夹爪开度指令后，左爪能开合，双抓仍为 0/16。加入顶视 RGB 布角定位和几何控制后，辅助组严格通过 **16/16**。这组结果只说明辅助控制在这些仿真条件下有效。

[实验报告](evidence/windows_20261229/README.md) · [四组逐行评分](evidence/windows_20261229/strict_score_recompute.json) · [评分复算说明](evidence/windows_20261229/REPRODUCTION.md)

本次新增 3 组共 48 条记录，另有历史基线 16 条。可在仓库根目录用 `python -I -B evidence/windows_20261229/public_recompute.py` 复核 64 条记录。公开包仅含复算所需的摘要和脚本，完整推理和仿真仍需另备环境、原始输入和权重。

## 双腕成像、抓取与分段接管

[实验报告](WRIST_APPEARANCE.md) · [复算步骤](evidence/APPEARANCE_RUN.md) · [抓取后的拉伸](evidence/WRIST_LOAD.md) · [松爪与重新闭合](evidence/WRIST_RELEASE.md)

分辨率为 640 时，实录中左手按时合爪 116/128 次，替换左腕中心区域后只有 1/128 次。闭环中，主候选在两个阶段、两种布尺寸下均为 0/32 严格通过。对照实验把到达、闭合、抓住和释放分开统计，便于区分视觉线索和实际抓取效果。实验仅用固定模型和仿真。

已按原折布环境安装依赖时，可在仓库根目录执行 `python -B -m unittest discover -s tests -p 'test_*appearance*.py' -v` 检查新增的离线逻辑。

## 双腕时序验证 · 左爪何时启动

复核 32 条直接控制轨迹，**左爪的执行开度最高只有 5.68 毫米，全部未达到 12 毫米的张开阈值**。把左腕图换成同段早 19 帧的实录后，按时张开的预测从 133/144 降到 2/144。双腕合成时，补回右腕的真实中心能提高按时张开次数，也使过早张开从 1/144 增到 79/144，暂不用于控制。

36 段手持示教来自公开 HandUMI π₀.₅ 的训练来源，每段各采样 4 次。两次 4090 复跑各输出 6,912 个动作块，归档逐字节一致。这里验证离线动作时机，仍未证明自主折布。仓库内包含复算本轮结果所需的数值记录，未附原始录像和第三方权重。

[实验报告与复算命令](WRIST_TIMING.md) · [开度曲线，下载后离线打开](WRIST_TIMING.html) · [按段记录](runs/wrist_timing/score.json) · [标定和文献](evidence/WRIST_TIMING_SOURCES.md) · [测试结果](unit_tests/pi1/wrist_results.md)

## 双腕折布闭环验证 · RTX 4090

**在 32 个新的大布巾仿真场景里，直接执行 HandUMI π₀.₅ 的动作，双手同时抓住布角 0 次。** 加入实时双腕定位、轨迹规划和逆运动学后，32 次都通过了对折与释放检查。去掉模型的定时几何控制也通过了 32 次。实验验证了辅助控制的效果，仍未证明模型能独立折布。

[实验报告与失败分析](FOLD_LOOP.md) · [完整实验包，约 889 MiB](https://github.com/GChiender/XW_VLA/releases/download/v0.2.0-fold-loop/XW_VLA-fold-loop.zip) · [SHA-256](XW_VLA-fold-loop.zip.sha256) · [复核命令](evidence/FOLD_RUN.md) · [数据来源与许可](evidence/FOLD_SOURCES.md)

| 同一组场景中的对照 | 结果 | 记录 |
|---|---|---|
| C/D 大布巾横移 30 毫米 | 实时定位通过 32/32，定位冻结在首帧通过 0/32 | [横移与对照](runs/fold_loop/transfer-summary.json) |
| G/H 两手首次都抓空 | 使用相同视觉辅助时，模型建议与固定张合信号各通过 32/32，各补抓 64/64 手，均无误放 | [补抓结果](runs/fold_loop/fixed-summary.json) |
| G/H 两手抓空后，模型加辅助控制 | 两半平均水平间距 9.26 毫米，最高点平均仍为 61.12 毫米。通过几何检查不能说明布已铺平 | [网格与高度](runs/fold_loop/grid.json) |

下载 [横移回放](https://github.com/GChiender/XW_VLA/releases/download/v0.2.0-fold-loop/FOLD_LOOP.html) 或 [补抓对照回放](https://github.com/GChiender/XW_VLA/releases/download/v0.2.0-fold-loop/FOLD_RECOVERY.html)，用浏览器离线打开。下图取自 [四路同步视频](FOLD_LOOP.mp4) 的 A 组小布巾场景，展示同一时刻的四种控制条件。

![A 组第 332 帧的双腕视图、布面状态和夹持结果](runs/fold_loop/preview.jpg)

共记录 2,176 条含开发与对照的轨迹、44,096 次在线模型查询。多种条件复用同一场景。完整包提供原始数值轨迹和冻结清单，Git 仓库保留代码、逐场指标和回放。[独立解包核验](XW_VLA-fold-loop.verified.json)包括 278 项测试和 [14 批复跑](runs/fold_package_8f4204f7741a/key/replication.json)。本轮用公开的 π₀.₅ 权重和简化布料仿真，没有微调或操作实体机械臂。

## 上一阶段 · RTX 4090 单卡推理和布巾仿真

[完整离线包，含 200 段合成示教](https://github.com/GChiender/XW_VLA/releases/download/v0.1.0-4090/XW_VLA-4090.zip) · [SHA-256](https://github.com/GChiender/XW_VLA/releases/download/v0.1.0-4090/XW_VLA-4090.zip.sha256) · [实验报告与复跑命令](VLA4090.md) · [离线交互回放](VLA4090.html) · [SimWeaver 论文与开源项目核查](evidence/SIMWEAVER_SOURCES.md)

本地 π₁ 原型在二维任务完成 512/512 次正常回合。公开 OpenArm SmolVLA 在 40 条实录上归一化动作误差 6.27%，单例模型前向中位数 58.68 ms。该版用几何规划生成 200 条三机位折布示教，作为后续双腕闭环的基准。

解压完整包后，直接打开 `VLA4090.html` 查看 4 种抓取条件。Git 主分支保留代码、逐场指标、交互回放和复跑说明。合成视频与张量可从上方完整包获取。

![折布仿真与三机位对照](runs/vla4090/preview.png)

## 上一阶段　双机位纠错与公开 OpenArm 示教

点击[下载仓库 ZIP](https://github.com/GChiender/XW_VLA/archive/refs/heads/main.zip)，解压后用浏览器打开 [MULTIVIEW_DEMO.html](MULTIVIEW_DEMO.html)，可逐帧回放、查看闭环结果、检索实录并切换模型诊断。所有图表均可离线使用，原始数据和第三方权重另行获取。

| 问题 | 实验结果 | 复查入口 |
| --- | --- | --- |
| 第二个机位能否补回滑落的物体 | 最初两批仅侧面可见时，正面单路恢复 0/1024，两路合并恢复 1024/1024。后续试验仍有视觉漏判。两路全遮挡仍无法恢复 | [合成闭环与反例](MULTIVIEW.md) |
| 同一画面让三个模型投票有用吗 | 新的 2048 条任务中，真实滑落多恢复 1 条，侧路虚报也多误扣 1 条。投票保留为对照 | [单模型与多数票](runs/multiview/gates.json) |
| 公开 OpenArm 示教能否用于动作预测 | 单臂 250 条、双臂 50 条。双臂后 40 条的 315 次查询上，半秒动作归一化绝对误差为状态加图像检索 8.22%、完整 SmolVLA 6.27% | [数据划分和逐项对照](OPENARM_REPLAY.md) |
| 能否从缓存重算动作 | 读取公开 SmolVLA 的 16 层键值，调用原速度场重写积分。80 个观测的整块动作最大差约 0.00001121。直接复用前一秒的缓存，40 条示教各自的平均误差都变大 | [REA 核查、积分与闭环](CACHE.md) |

这些观测来自两套实验。闭环使用二维合成场景。该阶段的真实示教只做 CPU 离线预测，误差不能当作真机成功率。公开 SmolVLA 用于检验可观察的生成机制，和本地 π₁ 缩小原型分别计分。没有使用私有 π₁ 参数或控制真实机械臂。

下图展示公开 SmolVLA 在双臂交接任务上的输入对照。固定噪声和观测时刻，每次只改变一个条件。柱越短，预测越接近半秒后记录的指令。

![完整输入的误差为 6.27%，屏蔽全部图像后为 12.16%，把状态改为参考均值后为 21.79%](evidence/openarm_diagnosis.png)

[近三年论文和开源项目](RESEARCH.md) · [测试与复核记录](unit_tests/pi1/multiview.md) · [逐项复现摘要](evidence/multiview_replay.txt)

## 数量、误装取回与执行前核验

[交互回放](QUANTITY_DEMO.html) · [数量与纠错实验](QUANTITY.md) · [部分遮挡](VISIBILITY.md) · [画面边缘定位](EDGE.md) · [OpenArm 数据要求与 4090](OPENARM.md) · [近三年检索与调整依据](RESEARCH.md)

固定模型权重和三次尝试预算。新的 512 条配对样本里，计数、取回与绕行使常规完成数由 499 增至 512，可见滑落由 480 增至 512。完全看不到滑落时仍然全部失败。跨短时缺图推断仅供对照。上述控制规则为本地设计，未改变下方原始模型与旧基准。每个新研发阶段按本地日期重新查近三年的原文和开源实现，再用同输入与新样本做取舍。

在下文 Python 环境中，运行 `"$PY" -B -m pi1.evaluate_packing --methods binary detour peak --scenarios ordinary slip --seed 7020319` 可比较两位记忆、计数绕行和贴边定位。完整复核用 `"$PY" -B -m evidence.replay_quantity --jobs 4`，逐字节检查 14 份记录与页面。

## 视觉记忆与滑落纠错

[逐帧回放](RECALL_DEMO.html) · [实验报告和复跑命令](RECALL.md) · [12 个模型的对照设计](unit_tests/pi1/memory.md) · [首次触碰闭环](runs/recall_wide/loop.json)

新增的实验从相邻 RGB 图像学习红蓝占用记录。与旧基准分开评估，保留原权重。回放默认停在第 16 帧，此时两条轨迹的最近六帧完全相同。可切换场景观察偏移与基于灰色箱沿的对齐效果。

## π₁ 原理逆向

[离线报告](PI1_REVERSE.html) · [Markdown 原文](PI1_REVERSE.md) · [结构图](evidence/pi1_dataflow.png) · [机制复核数据](evidence/mechanisms.json)

报告第 4 节比较官方消融实验，第 5 节复核本地策略。原有闭环任务由模拟器提供进度。保持其他输入和标签不变，只反转进度标记，单步子任务选择从 256/256 降到 0/256。闭环成绩无法证明模型能够自主维护长期记忆。

## 直接运行

从 GitHub 克隆后在仓库根目录执行。离线 HTML 请下载后用浏览器打开。GitHub 代码页不会执行页面脚本。第三方权重和原始录像需要按各自的使用条款另行获取。

```bash
git clone https://github.com/GChiender/XW_VLA.git
cd XW_VLA
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.7.0+cpu"
OPENCV_BUILD=86
python -m pip install -r requirements.txt numpy==1.26.0 warp-lang==1.17.0 "opencv-python-headless==4.11.0.$OPENCV_BUILD" safetensors==0.8.0
```

基础小模型需要 Python 3.11、PyTorch 2.7 CPU 和 NumPy。上述命令还安装了折布测试所用的 Warp、OpenCV 和 safetensors。单元测试和小模型推理可离线执行。复算公开示教和单卡折布另见 [OpenArm 离线回放](OPENARM_REPLAY.md) 与 [折布复核环境](evidence/FOLD_RUN.md)。

```bash
PY=python
"$PY" -m pi1.demo
"$PY" -m pi1.evaluate --seed 261216 --episodes 256 --q 0.5
OMP_NUM_THREADS=2 "$PY" -m unittest discover -v
```

快速核对附带结果时，在 Linux 上执行以下命令。两份记录共有 40 个文件哈希。要从模型重新生成结果，请使用[合成闭环复算](MULTIVIEW.md)、[实录复算](OPENARM_REPLAY.md)和[缓存复算](CACHE.md)中的命令。

```bash
awk '$1 == "OK" {print $3 "  " $2}' evidence/multiview_legacy.txt evidence/multiview_replay.txt | sha256sum -c -
```

[模型权重](runs/gqa/model.pt) · [评估原始记录](runs/gqa/evaluation.json) · [逐步轨迹](runs/gqa/demo.txt) · [训练日志](runs/gqa/training.jsonl) · [REA 静态分析与复核](evidence/REA.md)

示例采用同一张桌面、起点与随机噪声，只交换目标顺序。中文是两个指令编号的显示名称，模型接收离散编号。生成下图需另装 Matplotlib 和中文字体，可运行 `python -m pi1.demo --plot pi1-trajectory.png`。

![先红后蓝和先蓝后红的两次闭环轨迹](runs/gqa/trajectory.png)

## 哪些机制有直接证据

依据 [π₁ 论文第 3 节，图 3 和图 4](https://www.pi.website/download/pi1.pdf#page=4)，结合 [REA 观察结果](evidence/observed.json) 和 [OpenPI 的动作流实现](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L184-L274) 重建下列数据通路。

| 问题 | 公开材料所支持的结构 | 本地实现与边界 |
|---|---|---|
| 动作如何影响视觉表征 | 纯文本 Qwen3 8B 初始化，配合自训 ViT-g/16，动作参与预训练 | [小型 ViT 和 Transformer](pi1/layers.py) 从零训练。用目标关键点、任务和方向分类、离散动作及平均动作回归监督主干。没有大语言模型的语义能力 |
| 专家如何拿到上下文 | 两个专家独立参数，读取主干各层键值缓存，隔离反向梯度 | [主干](pi1/model.py) 2 层、宽 64。REA 在公开 Qwen3-8B 文件头核对了 32 个查询头和 8 个键值头，按比例缩到 4 和 1。该比例只约束本次选型 |
| 如何记住进度 | 当前多视角观测加过去 5 次 1 Hz 观测，配合计划和对象文本记忆 | 实现六帧滑窗，重算窗口特征。训练用单视角，接口支持多视角。模拟器提供已完成阶段，代替开放式文本记忆 |
| 怎样同时学动作和视频 | 冻结视频 VAE，动作与视频潜变量联合流匹配，噪声独立，视频可见动作、反向不可见 | [逐帧 VAE](pi1/codec.py) 把两个未来画面压为 8 个潜变量标记。[生成专家](pi1/experts.py) 使用时间调制 RMSNorm 与分轴旋转位置编码。未复现时序视频压缩与视频自流辅助损失 |
| 怎样利用次优动作 | 分布式时序差分学习 V 和 Q，用连续分位条件调节策略 | 21 个离散回报支点，使用下文的排序近似。官方没有给出可直接照搬的完整计算式 |
| 慢决策怎样指导快动作 | 任务、运动与动作以不同频率异步运行 | [闭环程序](pi1/evaluate.py) 用模拟时钟保持输出，任务 1 Hz、运动 4 Hz、动作 8 Hz。阶段变化时立即刷新该场景。代码同步执行，未实现异步服务、推测解码或推理预算选择 |

REA 检查了公开 Qwen3-8B 的 5 个 safetensors 文件头和 π₀.₅ 的 Orbax 元数据，没有下载这些模型的参数数据。π₀.₅ 的动作投影宽度 32 只描述前代的张量接口。详见[证据链、固定版本及哈希](evidence/REA.md)。

## 数据、训练与推理

[合成器](pi1/data.py) 在归一化平面内放置两个目标和一个光标，渲染成红色、蓝色和绿色光斑。目标间距不足 0.65 的样本会把第二个目标移到对侧。训练时随机抽取当前阶段，约 75% 的轨迹走向正确目标，约 25% 停留原地。示教动作块为四个相同的二维增量，无法检验复杂动作的时序建模。输入不含目标坐标，训练时额外提供关键点标签。

1. 先训练逐帧 VAE 600 步并冻结。策略输入为 RGB 历史、当前位置、指令编号、阶段编号和两个固定元数据字段。主干预测当前颜色，再根据颜色预测主运动方向。训练提供真实的颜色、方向作为后续条件，推理使用模型自己的预测。离散动作标签只进入因果辅助分支，传给生成专家的缓存已裁掉这些标签。
2. 令干净动作或视频潜变量为 `x`，标准高斯噪声为 `ε`。训练输入 `x_t = (1−t)x + tε`，目标速度 `u = ε−x`。动作使用 OpenPI 的 `t = 0.001 + 0.999 × Beta(1.5,1)`，视频采用本地选择的 `Beta(5,1)`。推理从纯噪声开始，用 8 步欧拉法反向积分到 0。默认跳过视频。
3. 价值专家的 V 只读观测，Q 同时读候选动作。命中给 0.5，未命中给 −0.4。将 `r + 0.9 × (1−done) × Z_V(s')` 投影到 [−1,1] 上的 21 个支点，两支用交叉熵拟合同一条观测转移的目标分布。排序近似为 `P(Z_Q > Z_V) + 0.5 P(Z_Q = Z_V)`，假设两次抽样独立。训练从 0 到该值均匀抽取条件 q，另有 20% 概率直接设为 0。q=0 提供全数据模仿对照。
4. 联合目标为任务交叉熵 + 方向交叉熵 + 0.5 × 离散动作交叉熵 + 2 × 动作均值 L1 + 10 × 关键点均方误差 + 动作流损失 + 0.3 × 视频流损失 + 0.3 × 价值损失。各项系数均为本地选择。专家损失只更新各自的网络。

复现主版本时使用新输出目录。同名目录下的日志和权重会被替换。原始开发日志使用 `--val-q 0.8`，只影响定期验证。观察到该值超出合成数据常见的训练条件范围后，正式推理和留出评估固定为 0.5。现有权重无需重训。

```bash
"$PY" -m pi1.train --out runs/replay --steps 3200 --codec-steps 600 --batch 32 \
  --threads 4 --seed 17 --lr 0.002 --kv-heads 1 --val-q 0.8
"$PY" -m pi1.evaluate --checkpoint runs/replay/model.pt --seed 261216 --episodes 256 --q 0.5
```

[训练器](pi1/train.py) 使用 AdamW、50 步预热、余弦衰减，逐模块裁剪梯度，步数固定。每 200 步覆盖最新策略权重，不保存优化器状态。[早期版本](runs/reference/training.jsonl) 使用 4 个键值头和 2400 步，与主版本的训练预算不同，不能据此归因注意力结构的效果。

## 本机验收与局限

训练种子 17，开发验证种子 14521。最终单步评估种子 261216，闭环使用 261217，均为同一合成分布的新样本。每次只执行动作块第一步，分量裁剪到 [−1,1] 后乘 0.5，更新位置并重新观测。与当前指定目标距离不超过 0.18 即算命中，32 步内依次命中两个目标算完成。先经过另一个目标不扣分。三组共用相同的 256 个场景和噪声序列，失败计满 32 步。

| 条件 | 完成数 | 平均控制步数 | 单步场景中整个动作块的均方误差 |
|---|---:|---:|---:|
| 完整观测，q=0.5 | 256/256 | 14.95 | 0.01148 |
| 完整观测，q=0 | 247/256 | 18.82 | 0.02923 |
| 全部图像清零，q=0.5 | 0/256 | 32.00 | 0.10468 |

固定噪声反转指令，输出相对原目标的均方误差为 0.23054，相对新目标为 0.01250。开启未来视频生成，动作最大绝对差为 2.38×10⁻⁷。两帧预测的像素均方误差为 0.00503，直接复制当前帧为 0.00579。没有做去掉视频损失后重新训练的对照，不能据此断言视频训练提升了动作成功率。

[测试代码](tests/test_policy.py) 和[回归记录](unit_tests/pi1/README.md)覆盖梯度隔离、未来信息遮蔽、缓存、分布投影、保存重载和场景独立性。本地原型的训练与控制评估均在 CPU 上完成，未验证该原型的实机控制、自然语言、多机器人迁移、机械臂动力学或硬件时延。

## 换成自己的数据

`Policy.losses(batch)` 是接入点。对照 [data.batch](pi1/data.py) 构造每条转移，先离线验证，不把本例的归一化位移直接下发设备。

- `obs` 与 `next_obs` 含 `images[B,T,V,3,16,16]`、`state[B,S]`、`goal[B]`、`memory[B]`、`metadata[B,2]`。图像为 [0,1] 浮点数，T 取最后六帧。离散字段使用 int64。
- `actions[B,H,A]` 使用有符号归一化动作，`future[B,F,3,16,16]` 取主视角后续图像，`task[B]` 和 `motion[B]` 给出两级标签，`reward[B]` 浮点，`done[B]` 布尔。可选 `points[B,3,2]` 是最新主视角三个关键点。
- 在 `Config` 中更改状态、动作维数、动作块长度和词表。现有训练器绑定合成器，换数据需要改批次来源、视觉分辨率、时间同步、归一化与奖励标定，按完整轨迹和场景划分训练和验证集，重新训练或适配权重。

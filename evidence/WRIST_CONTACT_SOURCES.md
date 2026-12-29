# 双腕成像、夹指阴影与接触形变如何分别验证

**先在同一仿真状态下对照三条成像路径，再把夹指轮廓和近场暗化拆开。** PA2 的实录原图使左爪更常按时张开，却也带来新的闭合错误。PA2 的合成图仅测试了 320×240。现有证据无法将差距归给布面形变，也不能据此承诺闭环抓取改善。

检索窗口为洛杉矶 2023-12-27 至 2026-12-27，代码日期按 UTC。检索词包括 `VLA wrist camera resolution`、`simulation shadow cues`、`cloth manipulation contact benchmark`。补充[前次成像核对](WRIST_APPEARANCE_SOURCES.md)，只查原文、静态源码和既有数值，未运行第三方项目、模型或设备。

## 既有动作块的成对复算

用 Python 标准库逐份核对 36 段和 32 段 的同目录 `samples.npz` 与清单 SHA-256，按段、事件、提前帧数和噪声序号配对。每行 68 段 × 4 次 = 272 对，四次噪声共用一段示教。表中 320 和 640 分别指 320×240 和 640×480。按[原判据](wrist_score.py#L15-L21)在 `prediction` 第 7、15 列（零基）找首次张开 ≥12 mm 或闭合 ≤7 mm。提前 13 帧的窗口要求第 8–18 步越阈，提前 32 帧时第 1–25 步张开算误触发。

| 事件 | 实录 320 | 实录 640 | 仅 640 发生 | 仅 320 发生 | 合成 full 320 |
|---|---:|---:|---:|---:|---:|
| 左按时开 | 246 | 271 | 25 | 0 | 35 |
| 左过早开 | 1 | 0 | 0 | 1 | 4 |
| 左按时合 | 267 | 263 | 1 | 5 | 0 |
| 右按时合 | 221 | 230 | 12 | 3 | 0 |

从 320 切至 640，左爪按时闭合次数有 1 段增加、3 段减少，右爪有 9 段增加、2 段减少。段号从 0 起算。第 42 段左合、第 43 段右合的第 3 次采样均从按时变为未按时，第 66 段左合的第 3 次相反。以上是示教来源内的单次查询，[合成对照用平铺布面](appearance_replay.py#L40-L58)，没有对齐录像里真实的三维布形。

## 输入实际经过哪些变换

[HandUMI 配置](https://huggingface.co/NONHUMAN-RESEARCH/handumi-openarm-562-640-pi05/blob/86abb66ab96051f67aaca41e235adf69c6bf5b93/config.json)与[前处理](https://huggingface.co/NONHUMAN-RESEARCH/handumi-openarm-562-640-pi05/blob/86abb66ab96051f67aaca41e235adf69c6bf5b93/policy_preprocessor.json)两份文件及以下四份 LeRobot 源文件均同本机缓存逐字一致。LeRobot 0.7.1 为 [2026-12-10 提交，Apache-2.0](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/LICENSE)。

- [双腕同帧解码及半幅缩小](appearance_regions.py#L114-L134)先做 2×2 均值、取整，再转回字节。原图省去这步。[模型进程](fold_policy.py#L106-L127)将字节除以 255。[PI05 图像入口](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/src/lerobot/policies/pi05/modeling_pi05.py#L1378-L1424)和[缩放函数](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/src/lerobot/policies/common/vla_utils.py#L173-L209)都将 4∶3 图等比缩至 224×168，上下各补 28 行，再映射到 [−1, 1]。双线性插值设置 `align_corners=False`，[策略端 PyTorch 2.11.0，2026-03-21](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/torch/nn/functional.py#L4614-L4622)默认 `antialias=False`（[许可](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/LICENSE)）。两路进模型的尺寸相同，采样和量化过程不同。黑图仍占用对应相机的有效输入位置。
- [分位数归一](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/src/lerobot/processor/normalize_processor.py#L389-L404)没有截断，[状态写入提示词](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/src/lerobot/policies/pi05/processor_pi05.py#L50-L91)采用 256 个递增左边界，归一值低于 −1 时可编码为 −1。[清空任务与冻结腕图](../pi1/fold_env.py#L138-L164)均保留当前执行状态。做同帧对照需固定状态、任务、噪声和完整编码，闭环分叉后则按[各自实际状态重算](appearance_tokens.py#L15-L56)。

## 四项一手核查与取舍

1. **阴影与前景分开。** [Lo 等，RobotArena∞ 360，2026-12-09，§4.3 图 4](https://arxiv.org/html/2612.15479v1#S4.SS3)和[附录 A.6](https://arxiv.org/html/2612.15479v1#A1.SS6)中，每项任务的每个条件只测 3 回，换投影平面同时改变桌面保真度与阴影强度，策略响应方向不一。[2026-12-22 明暗估计](https://github.com/pcseanlo/RobotArena360/blob/2b1a6e586a524fd1ce83480b08f5ac28de4b5777/robotarena360/render/nyx_shadow_composite.py#L322-L357)只用接收面的像素估计局部变化，[合成函数](https://github.com/pcseanlo/RobotArena360/blob/2b1a6e586a524fd1ce83480b08f5ac28de4b5777/robotarena360/render/nyx_shadow_composite.py#L410-L441)只改变掩膜内部。[README 声明代码为 MIT](https://github.com/pcseanlo/RobotArena360/blob/2b1a6e586a524fd1ce83480b08f5ac28de4b5777/README.md#L628-L646)，场景另有归属。借鉴分层检查，不拟合高斯场景或把掩膜交给策略。
2. **核实任务内容。** [Zhu 等，VISER，2026-05-07，§3.2 表 3](https://arxiv.org/html/2605.06311v1#S3.SS2)报告勺子放到毛巾上的成功率，无影 12%、硬影 0%、软影 49%。无影组还用了背景合成。[2026-07-27 作者实现](https://github.com/yixinzhu042/VISER-A-visually-realistic-benchmark-for-evaluating-robot-manipulation-in-simulation/blob/a9914114ec23e1e4b8b9eed62c3ea97087187505/VISER_env/sim2real_pot_bridge_env.py#L801-L855)中，同名任务实际加载胡萝卜和盘子，[任务文字仍写勺子和毛巾](https://github.com/yixinzhu042/VISER-A-visually-realistic-benchmark-for-evaluating-robot-manipulation-in-simulation/blob/a9914114ec23e1e4b8b9eed62c3ea97087187505/VISER_env/sim2real_pot_bridge_env.py#L921-L941)。该[提交](https://github.com/yixinzhu042/VISER-A-visually-realistic-benchmark-for-evaluating-robot-manipulation-in-simulation/tree/a9914114ec23e1e4b8b9eed62c3ea97087187505)未查到明确代码许可。仅保留阴影分组思路，不能把这一入口当成表 3 的复现。
3. **布局与光照分组。** [Yang 等，RoboLab v4，2026-08-14，§IV-C 表 II](https://arxiv.org/html/2604.09860v4#S4.SS3)在两项刚体任务中，π₀.₅ 的阴影扰动成功率为 100%，腕相机位姿扰动为 60%。两组改变的因素和范围不同，不能相减当成阴影收益。[2026-12-11 相机扰动](https://github.com/NVlabs/RoboLab/blob/364f1b8888b6e15f45a87bc918f815cc5ac845ab/policies/pi0_family/run_camera_pose_variation.py#L89-L120)与[灯光记录](https://github.com/NVlabs/RoboLab/blob/364f1b8888b6e15f45a87bc918f815cc5ac845ab/policies/pi0_family/run_lighting.py#L192-L212)分开，[软硬阴影配置](https://github.com/NVlabs/RoboLab/blob/364f1b8888b6e15f45a87bc918f815cc5ac845ab/robolab/variations/lighting_selections.py#L113-L134)也改变光源种类与环境补光。[框架 Apache-2.0](https://github.com/NVlabs/RoboLab/blob/364f1b8888b6e15f45a87bc918f815cc5ac845ab/LICENSE)。采用分组方式，保留本地双腕及位置扰动，不引入其训练式后验估计。
4. **布形需要独立量测。** [Blanco-Mulero 等，2024-01-25 修订版，页 3–4、式 2–3](https://arxiv.org/pdf/2310.09543v2#page=4)将动态轨迹截到触桌前，准静态拖布用全段。按每个模拟顶点到实测点云最近点的 L1 距离取均值和最大值。[2025-05-26 评分入口](https://github.com/dblanm/benchmarking_cloth/blob/178a9b9722191c51cf0dcbc3cf0dc03701b09eb3/bcm/__main__.py#L49-L77)显式指定单向 Chamfer 的 L1 范数，Hausdorff 调用未显式指定范数。[截断分支](https://github.com/dblanm/benchmarking_cloth/blob/178a9b9722191c51cf0dcbc3cf0dc03701b09eb3/bcm/__main__.py#L105-L144)的 1000 是跳过标志。[代码 GPL-3.0](https://github.com/dblanm/benchmarking_cloth/blob/178a9b9722191c51cf0dcbc3cf0dc03701b09eb3/LICENSE)。该文测布与桌面接触。当前无同步实测三维布面，不能把二维轮廓一致度当作指尖压布量。

## 资料核对时的补试建议

以下保留查阅资料时提出的对照。实际执行范围见原生分辨率与外观、分段接管及[实验结果](../WRIST_APPEARANCE.md)。接管时只替换当前腕姿下呈现的布形，接手后的轨迹可以各自演化。没有使用依赖碰撞真值的伪造压痕。

1. 对同一[鱼眼模型](appearance_geo.py#L16-L41)、网格、腕姿和开度生成 A 原生 320，B 原生 640 经既有均值缩至 320，C 同一张 640 直入。B 与 C 比较额外缩小步骤，A 与 B 比较同尺寸下单点射线和多点平均。保留实录两路作离线参照。逐腕对照模型入口有效区及中心区的平均绝对像素差、前 25 步开度差和上表四个事件。合成分辨率变化即使有效，也不能推断实录剩余差距由接触导致。
2. [夹指开关](appearance_camera.py#L117-L149)同时控制轮廓与按距离暗化。固定布、桌和镜头，分别给新旧轮廓开关暗化。先核对旧轮廓无暗化复现 `lens`，新轮廓有暗化复现 `fingers`。按每个事件保留四组配对计数，比较两种轮廓下暗化各自带来的净变化。[细织纹](appearance_camera.py#L90-L116)使用世界坐标，同一材料点沿 x 平移 30 mm 会变相位 1745 × 0.03 = 52.35 rad。补做关闭细织纹的位移对照，排查纹理相位混入位置响应。
3. [当前求解器](../pi1/cloth4090.py#L171-L236)在初始化或由开转闭时判断近角附着，没有独立指腹挤压模型。固定关节轨迹，对比当前网格和仅供渲染、同布局的初始平面，最多可测可见布形的影响。若附着前网格未变，两路不能检验压痕。禁止按抓取标签画褶皱。冻结方案后用未参与选择的场景按PA3重验，策略仅收当前双腕 RGB、已执行状态、任务与噪声，真值仅用于独立判分。保留双侧抓取、释放和严格通过的原口径。

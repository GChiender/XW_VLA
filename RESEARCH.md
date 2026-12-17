# π₁ 原理重建的阶段检索

每进入一个新研发阶段，先查最近三年的论文、技术文章和相关开源项目。问题从上一阶段能复现的错误出发。保留[官方原理证据](PI1_REVERSE.md)、本地假设、实测结果三个层次，防止将新增的控制规则误写成 π₁ 的内部设计。

## 后续阶段怎么做

1. **固定起点。** 写清失败轨迹、输入、现有权重、评价分母和资源上限。给出足以推翻改动的反例。记录本地检索日，向前推三个日历年。新一阶段重新检索，即便研究问题相似。
2. **找一手证据。** 从任务、失效方式和候选机制出发，查原论文、修订版、作者技术说明和实际仓库。跟到调用处、评测器、许可证与具体提交，检查能否得到所需的输入。没有公开代码或许可时注明。老项目只把窗口内可定位的版本作为补充。
3. **把证据变成决定。** 分别写明采用、改造、暂缓的理由，列出额外传感器、训练成本、对真值的依赖与不可类比处。缺少关键输入时，先做受控干预。源码可读不等于可随意搬入工程。
4. **用对照决定是否保留。** 在旧错误上复现，逐项移除候选组件，同种子、同预算比较。锁定规则后换新场景，记录退化、失败索引和负对照。验证旧入口、重放、评审和打包结果。只在证据覆盖的场景内推荐使用。
5. **留下接续入口。** 按下方格式追加阶段、时间窗、查询词、证据与决策，链接到本地改动、原始结果和未解决的反例。只在项目研发进入下一阶段时执行，不做后台定时搜索。

## 2026-12-16 · 同色计数、误装取回与执行前核验

采用洛杉矶本地日期，窗口为 2023-12-16 至 2026-12-16。用 arXiv、会议论文集、作者项目页和 GitHub 核对版本及相关实现。检索词包括 `robot memory counting repeated objects BinFill`、`null event pause VLA`、`line crossing count direction`、`wrong object recovery`、`action verification robot manipulation`。以下为针对具体错误的选取，未做全量综述。没有运行外部模型或引入项目依赖。

**问题源于[旧版样本 12](runs/recall_wide/loop.json)。** 两次进蓝、一次出蓝后应剩一蓝。若没有那次滑落，还必须取出多余的一蓝。用[同一场景的两条分支](QUANTITY_DEMO.html)分别检验，两者所需动作不同。

| 研究问题 | 核查过的一手材料 | 本地决定 |
| --- | --- | --- |
| 什么叫任务完成 | [RoboMME，ICML 2026](https://proceedings.mlr.press/v306/dai26c.html) 的 [BinFill，附录 E.1](https://arxiv.org/html/2603.04639v3) 要求按颜色装足指定件数再按按钮。[任务生成](https://github.com/RoboMME/robomme_benchmark/blob/b49191ae45c147f3f545ced8f795ea77514b09c7/src/robomme/robomme_env/BinFill.py#L233-L297)与[分阶段判分](https://github.com/RoboMME/robomme_benchmark/blob/b49191ae45c147f3f545ced8f795ea77514b09c7/src/robomme/robomme_env/BinFill.py#L428-L469)有独立的失败记录。[Apache-2.0](https://github.com/RoboMME/robomme_benchmark/blob/b49191ae45c147f3f545ced8f795ea77514b09c7/LICENSE)，提交为本地 12 月 16 日。 | 用真实件数恰好符合配额且策略主动停止判分。简化为两色和软件停机，允许预算内纠错。本任务不计为 RoboMME 成绩。 |
| 要不要显式加减 | [ReCAT，2026 年 9 月预印本，表 IV 与 RQ3](https://arxiv.org/html/2609.35200v1) 讨论重复任务的加性写入，作者没有直接测量内部计数器。[项目页](https://intuitive-robots.github.io/ReCAT/)核查时将代码标为待发布。 | 把有无状态、加减计数、带图像复核的计数分开评估。保留冻结视觉编码器，无需声称复现其循环网络。 |
| 等待是否被当成进度 | [Is Your Robot’s Memory Just a Clock?，2026 年 11 月预印本，§6 与附录 I](https://arxiv.org/html/2611.14488v1) 区分暂停与有动作但无任务进展的干扰。[作者评测代码](https://github.com/bennidict23/memory-clock/blob/b7842fe156fea0660c3b4e525a7d686cd04f13b2/memory_clock/eval_client.py#L187-L228) 还涉及构型、场景和接触信息。[MIT](https://github.com/bennidict23/memory-clock/blob/b7842fe156fea0660c3b4e525a7d686cd04f13b2/LICENSE)。 | 引入 17 帧暂停和箱外运动，逐帧检查。没有把时间或接触标签传入计数器，也没有实现论文的完整记忆索引。 |
| 如何阻止不存在的出箱 | [Supervision 的 LineZone](https://github.com/roboflow/supervision/blob/321683d262a83ef50f527d108dc1a76f3ddce8a5/src/supervision/detection/zones/line_zone.py#L167-L227) 根据跟踪身份与参考线两侧的位置判别方向。项目建于 2022 年，仅补充参考 2026-12-16 的实现。[MIT](https://github.com/roboflow/supervision/blob/321683d262a83ef50f527d108dc1a76f3ddce8a5/LICENSE.md)。 | 单光斑条件下，网络预测与相邻两帧跨越箱沿的方向要一致。多物遮挡和身份关联超出这一假设。 |
| 错抓和错放如何区分 | [Guardian、VoLo、ReKep、FailSafe、RecoverBench 的原文与实现逐项核查](evidence/RECOVERY_SOURCES.md)覆盖计划核验、执行核验、回退、错误注入和评估。 | 分开记录首次触碰、可取物、投放许可、实际进出与干扰。已装入的物件要经过另一次取回，取消动作不能减账。 |
| 执行前能检查什么 | [VeriSpace，2026 年 6 月，图 1 与 §3.4](https://arxiv.org/html/2606.10568v1) 考察候选动作的空间可行性与目标进度。[PIER，2026 年 10 月](https://arxiv.org/html/2610.12123v1)研究证据不足时的执行判定。 | 在二维图像中测算到另一目标的距离，仅在原动作被拦截时比较 16 个替代步。缺图时暂停。独立改变持物图，检验许可是否随图像改变。没有三维避碰保证。 |
| 是否直接改造生成专家 | [HardFlow 论文 v3](https://arxiv.org/abs/2511.08425v3)及[作者仓库](https://github.com/azizanlab/HardFlow/tree/a85105080dd0a28dca76b49ac0414f275de146ed)将约束放入采样优化过程。核查该提交时未见根目录许可文件。 | 暂缓。改变采样器会把动作生成和执行前核验的收益混在一起。先固定旧权重与噪声，量出外部检查的增量。 |

**本阶段产出**见[实验表与反例](QUANTITY.md)、[逐帧干预](runs/quantity/probes.json)、[独立配对记录](runs/quantity/holdout.json)和[验收记录](unit_tests/pi1/quantity.md)。下一项需要解释的是滑落过程有多少帧不可见时，现有证据还足不足以扣减。

## 2026-12-16 · 部分遮挡、停顿与身份误判

窗口重新按 2023-12-16 至 2026-12-16 检索。上一阶段的[完全隐去滑落](runs/quantity/holdout.json)令组合策略错误停机 512 次。先问能否从同一幅画面推断两种不同结果，再决定要不要延长记忆。查询词包括 `online tracking point causal visibility`、`LineZone max_absent_frames occlusion`、`VLA frame dropping` 和 `history counterfactual`。

- **采用成对干预。** [CronusVLA 的表 7](https://arxiv.org/html/2506.19816v2#A1.T7)与 [SimX-OR 的评测器](https://github.com/LiHaoHN/SimX-OR/blob/e0d09fe8af265933bcdae760982c4596fb88ef84/experiments/SimplerEnv/simpler_env/evaluation/maniskill2_evaluator.py#L93-L102)帮助区分复用旧图和整帧置黑。分别加上仅遮物体的对照。[逐项来源和许可](evidence/OCCLUSION_SOURCES.md)还覆盖 LIBERO-Occ、SimpleMemVLA 和 MIKASA-Robo-VLA。仅引入实验问题，保留本地的渲染和判分。没有删帧或生成第二机位。
- **调整保留时间。** [Supervision 在 2026-11-04 合入的 #2873](https://github.com/roboflow/supervision/pull/2873)说明短时消失如何丢掉越线事件，也指出重复使用编号的风险。[具体实现](https://github.com/roboflow/supervision/blob/321683d262a83ef50f527d108dc1a76f3ddce8a5/src/supervision/detection/zones/line_zone.py#L363-L417)按跟踪 ID 保留已确认的一侧，离开过久再清空。这里没有 ID。仅试验保留两帧，比较跨任意空白和只跨黑帧，并用同色换物主动挑战这个假设。
- **暂缓点跟踪。** [TAPNext，ICCV 2025，论文 v2](https://arxiv.org/html/2504.05579v2)直接讨论因果点跟踪。[位置与可见度输出](https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/tapnext/tapnext_torch.py#L227-L246)和[历史状态](https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/tapnext/tapnext_torch.py#L286-L334)分别可查。该项目源自 2022 年，本次参考 2026-11-02 的 [Apache-2.0 源码](https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/LICENSE)。即使采用更强的跟踪器，两个逐像素相同且历史相同的输入仍缺少区分真值的信息。

[遮挡报告](VISIBILITY.md)及[16 种掩码的逐项结果](runs/visibility/matrix.json)支持保留实验开关，暂不自动跨缺失帧记账。一次完整黑屏不能推出一次滑落。两侧颜色相同也不能证明是同一件物品。

## 2026-12-16 · 画面边缘定位

窗口为 2023-12-16 至 2026-12-16。独立评审找到了质心被裁切拉偏、非目标物体距离被高估的反例。按 `Gaussian centroid truncation`、`subpixel Gaussian peak localization` 和 `perception uncertainty collision calibration` 检索。目标是在相同接触半径下量出漏拦和误拦。

- [2026 年 6 月的光斑定位论文](https://doi.org/10.3390/photonics13060594)讨论高斯拟合、边界信息与噪声的影响。文中有多尺度与边缘重建。本地只有独立的理想高斯色通道，先用三个采样点求对数二次函数顶点。
- [OpenPIV 的公开实现](https://github.com/OpenPIV/openpiv-python/blob/107f852bdf9ff3b951ad737b96dfea375f995662/openpiv/pyprocess.py#L412-L509)提供了不同峰值定位方法及边缘检查。老项目补充采用 2026-12-05 的版本作为概念核对。它处理相关峰，输入与本例不同。其[许可为 GPL-3.0](https://github.com/OpenPIV/openpiv-python/blob/107f852bdf9ff3b951ad737b96dfea375f995662/LICENSE.txt)。本工程从自身渲染公式独立推导，没有导入、移植或分发该项目代码。
- [Perceive With Confidence，2024 首发，2025 年 v3，§V](https://arxiv.org/html/2403.08185v3)研究如何独立校准感知误差再用于规划。本地把标定网格与评价路径分开。8 位试验直接传播取整区间，未实现论文的保形预测，结果不提供安全认证或统计覆盖保证。

[边缘评估](EDGE.md)显示浮点画面下新定位方法改善了定向压力测试，普通闭环完成数不变。因此新增可显式选择的 `peak`，保留原协议。8 位余量仅在压力测试使用，不能直接外推到相机。

## 2026-12-16 · 本机 OpenArm 的离线数据接入

按 2023-12-16 至 2026-12-16 检索 `OpenArm bimanual LeRobot`、`robot state action camera timestamp DROID`、`SmolVLA hardware`、`OpenPI GPU requirements`。要判断能否用真实日志验证遮挡，先查实际采集与写入路径。

- [DROID 论文，2024 首发，2025 年 v2](https://arxiv.org/html/2403.12945v2)及[作者记录结构，2025-09-15 提交](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/docs/the-droid-dataset.md#L48-L101)区分图像、测量状态和已发指令。仅用于比对字段。没有核实允许复用其代码的根目录许可文件，未引入代码或数据。
- [LeRobot 的 OpenArm 文档](https://huggingface.co/docs/lerobot/en/openarm)和 [2026-12-16 的双臂封装](https://github.com/huggingface/lerobot/blob/97683c4d08f458efd27f6fa67425fddfed0ca6c3/src/lerobot/robots/bi_openarm_follower/bi_openarm_follower.py#L101-L125)明确区分电机和相机特征。[写入器](https://github.com/huggingface/lerobot/blob/97683c4d08f458efd27f6fa67425fddfed0ca6c3/src/lerobot/datasets/dataset_writer.py#L202-L227)会计算规则时间戳。[Apache-2.0](https://github.com/huggingface/lerobot/blob/97683c4d08f458efd27f6fa67425fddfed0ca6c3/LICENSE)。本地只实现反馈的因果对齐，不伪造视频、控制目标或语言标注。
- [SmolVLA 论文，2025](https://arxiv.org/abs/2506.01844v1)和 [OpenPI 资源要求](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/README.md#L22-L32)用于区分模型候选与本机可用性。[OpenPI 代码许可](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/LICENSE)只说明代码的条款。

[反馈接口](OPENARM.md)可验证因果采样，还需要图像和动作的同期证据。本阶段不把配置或电机反馈推定为成功示教，不启动微调。

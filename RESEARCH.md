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

## 2026-12-16 · 从全遮挡失败到多视角判断

检索窗口为洛杉矶日期 2023-12-16 至 2026-12-16。查询词包括 `VLA multi camera occlusion viewpoint robustness`、`bimanual multi-view tracking`、`robot multi camera capture latency timestamp` 和 `real time chunking`。上轮完全遮挡时所有滑落都漏记。新问题是增加互补视角能否在不重复扣减的情况下提供证据。

- [LIBERO-VPro](https://arxiv.org/html/2609.24350v1#S4.SS4)、[MAIL-Bench](https://arxiv.org/html/2609.35003v1#S3)、[MV-TAP](https://arxiv.org/html/2512.02006v1#S3.T3) 与 [VersaCamVLA](https://arxiv.org/html/2610.12451v1#S3.T4)给出了位置、遮挡、对应关系和机位数量的不同干预。每项的日期、版本、许可与代码位置见[逐项核查](evidence/MULTIVIEW_SOURCES.md)。采用逐路屏蔽、复制同一来源、交换可见性与反事实对照。未引入带标定的三维跟踪，现有二维输入无法验证同一时刻出现多件同色物体时的身份。
- [UMI，2024 首发，v3](https://arxiv.org/html/2402.10329v3)与[2026-05-26 双臂接口，MIT](https://github.com/real-stanford/universal_manipulation_interface/blob/d095ba9590df789df5189eea5ee7e431689038a6/umi/real_world/bimanual_umi_env.py#L383-L445)把多路观测放到统一时间轴。这里把采集时刻与到达时刻分开，到期后不补未来帧。真实数据逐帧核对存储时间戳，缺少硬件曝光时间时保留未知项。
- [RTC 原文](https://arxiv.org/abs/2506.07339)、[作者技术说明，2025-06-09](https://www.pi.website/research/real_time_chunking)和[LeRobot v0.7.1 实现，2026-12-10，Apache-2.0](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/src/lerobot/policies/rtc/modeling_rtc.py#L135-L158)处理推理期间已承诺的动作前缀。本地只采用按下一次决策时刻限制可用观测的思路，未移植动作补全算法。[对照](MULTIVIEW.md)保留原有两帧等待上限。延迟 8 个时刻时更长的可用窗口有效，延迟 9 个时刻时无效。单路虚报与真实滑落可以给出完全相同的像素，故保留两路一致、单路放行和缺包暂停三种取舍。

## 2026-12-16 · 公开 OpenArm 示教与冻结模型

同一滚动窗口，查询 `OpenArm real bimanual LeRobot dataset SmolVLA`、`How Much of Your VLA Is kNN`、`robot proprioception history action retrieval`、`critical interval offline evaluation`。目标是检验现有表征能否支持实录动作预测，并用同一任务的公开权重交叉检查。没有上传本机电机日志。

- [LeRobotDataset v3](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3)与 [2026-12-16 的读取器](https://github.com/huggingface/lerobot/blob/97683c4d08f458efd27f6fa67425fddfed0ca6c3/src/lerobot/datasets/dataset_reader.py#L436-L439)通过示教元数据连接聚合文件。固定[单臂 250 条](https://huggingface.co/datasets/anvil-robotics/openarm-pick-and-place-ikea-red-block)、[双臂 10 条](https://huggingface.co/datasets/ethanCSL/openarm_pringles_lerobot_real_10_v00)和[双臂 50 条](https://huggingface.co/datasets/ethanCSL/openarm_pringles_lerobot_real_v00)的提交与完整哈希。作者的[混合版说明](https://huggingface.co/datasets/ethanCSL/openarm_pringles_lerobot_real_and_sim_10_3cam_v00)用于辨别划分，未在评测中混入模拟数据。[PackingBench 的 Isaac Sim 数据](https://huggingface.co/datasets/Cybernetic-Labs/openarm-packingbench-v2-groot-lerobot)不作真实滑落证据。
- [How Much of Your VLA Is kNN，2026-11-09](https://arxiv.org/abs/2611.13160v1)、[作者策略说明](https://github.com/sereact/lerobot_knn/blob/1a2bb47c67ec9572a4085b60b9d257c456941c23/docs/policy.md)和[参考库实现，2026-11-12，Apache-2.0](https://github.com/sereact/lerobot_knn/blob/1a2bb47c67ec9572a4085b60b9d257c456941c23/src/lerobot_policy_knn/memory.py#L87-L120)促使我们把检索作为独立对照。采用每路特征与参考库独立标准化，固定最近的一个邻居。未照搬作者的机器人环境或得分。[DINOv2-S/14 带寄存器的发布版本，2024-12-23](https://huggingface.co/facebook/dinov2-with-registers-small)与 [Transformers 4.56.2 源码，2025-09-17，Apache-2.0](https://github.com/huggingface/transformers/blob/cd74917ffc3e8f84e4a886052c5ab32b7ac623cc/src/transformers/models/dinov2_with_registers/modeling_dinov2_with_registers.py#L547-L562)用于分开检验视觉编码和输入分辨率。
- [Chronos，2026-06](https://arxiv.org/html/2606.30318v1)将过去观测和本体状态用于时序建模。本实验先保留相同参考候选，只加入向过去半秒的关节差。状态单独使用与加入三机位后结论不同，不能笼统宣称历史有益。没有训练时序网络。
- [SmolVLA 原文，2025-06](https://arxiv.org/abs/2506.01844v1)和[作者文章](https://huggingface.co/blog/smolvla)用于确认动作专家输入。[同任务权重，2026-10-21](https://huggingface.co/ethanCSL/openarm_pringles_lerobot_real_smolvla_10_v00)的训练来源、预处理配置和归一化统计决定本轮参考集及通道顺序。[LeRobot 的预处理与动作入口](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/src/lerobot/policies/smolvla/modeling_smolvla.py#L197-L255)在 CPU 上实际执行。所用公开数据、权重和处理器的发布页标注 Apache-2.0，精确版本见[数据清单](evidence/openarm_sources.json)、[编码器清单](evidence/openarm_encoder.json)、[策略与扩展集清单](evidence/openarm_smol_sources.json)。第三方原始文件不进归档。
- [OpenArm 开发者记录](https://stanleychueh.com/projects/OpenArm-vla/)所链接的[仓库，2026-12-12](https://github.com/StanleyChueh/lerobot_openarm/blob/02ccc44aaf1fff1c6aed9447dacc7c79d80d715c/README.md#L159-L164)可核对相机映射。[离线评分脚本](https://github.com/StanleyChueh/lerobot_openarm/blob/02ccc44aaf1fff1c6aed9447dacc7c79d80d715c/offline_policy_eval.py#L37-L64)分开统计机械臂和夹爪，[仓库许可](https://github.com/StanleyChueh/lerobot_openarm/blob/02ccc44aaf1fff1c6aed9447dacc7c79d80d715c/LICENSE)为 MIT。脚本所用开合阈值对应另一版接口，本轮左右夹爪的命令范围不同。只依据各自参考动作范围的中点定义命令切换窗口。
- [Does Validation Loss Predict Real-Robot Success，2026-10-30](https://arxiv.org/abs/2611.00283)与 [Critical Interval MSE，2026-10-13 v2](https://arxiv.org/abs/2606.29898v2)提示整体误差会掩盖关键时段。本地按时间和夹爪变化分组，使用归一化绝对误差，不声称复现两篇文章的评价指标或完成实际操作。详见[实录方法与结果](OPENARM_REPLAY.md)。

## 2026-12-17 · 用可运行的模型复算动作专家

按 2023-12-17 至 2026-12-17 检索 `SmolVLA prefix key value cache inference`、`π1 action expert KV cache` 和 `flow matching steps activation patching VLA`。问题由上一阶段的输入干预引出。把图像截掉会改变动作，但不能据此判定动作专家如何使用键值缓存。

- 重读 [π₁ 原文 §3.3](https://www.pi.website/download/pi1.pdf#page=5)与 [SmolVLA 原文](https://arxiv.org/html/2506.01844v1)。两者都能用上下文调节连续动作生成。选用已加载的 SmolVLA 检验可以直接观察的部分，保留[π₁ 原理重建](PI1_REVERSE.md)中关于联合视频生成、价值分位和训练梯度的证据边界。
- 以 [LeRobot v0.7.1 的前缀与去噪入口](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/src/lerobot/policies/smolvla/modeling_smolvla.py#L776-L866)、[逐层注意力实现](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L428-L478)和 [Euler 积分](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/src/lerobot/policies/common/flow_matching.py#L256-L351)作核验，版本为 2026-12-10，[Apache-2.0](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/LICENSE)。读实际缓存，另写 Euler 外层循环，动作速度场仍由冻结的官方专家计算。
- [Goodfire，2026-08-02](https://docs.goodfire.com/assets/reports/vla-interface.html)将激活替换和层消融用于其他机器人模型。此处把同一条示教中上一秒的键值按连续四层替换，保留完整旧缓存与仅重抽噪声两个对照。不会将其层区间结论移植给 SmolVLA。[Fewer Steps, Better Actions，2026-09-18](https://arxiv.org/abs/2609.21216)用学习到的校正器改变积分预算。本地仅比较 10、5、2、1 步的冻结策略，不训练校正器。实现与限制见[缓存复算](CACHE.md)。

## 2026-12-17 · 越沿方向明确时为什么仍然漏记

本地窗口 2023-12-17 至 2026-12-17。按 `robot imitation learning failure detection disagreement runtime`、`ensemble voting classifier hard voting` 和 `failure prediction action chunk uncertainty` 查询。触发问题是[步数复验](runs/multiview/step_budget.json)中两个不同积分预算在相同行失败。复核相邻帧显示箱沿方向正确，冻结分类器却判为保持。

- [FIPER 论文，NeurIPS 2025](https://arxiv.org/abs/2510.09459)、[作者技术说明](https://tum-lsy.github.io/fiper_website/)及[2025-11-03 的训练与评估入口](https://github.com/learnsyslab/fiper/blob/13d79c5c3069def843e454787ff128defc249838/scripts/run_fiper.py#L60-L120)，[MIT](https://github.com/learnsyslab/fiper/blob/13d79c5c3069def843e454787ff128defc249838/LICENSE)。作者将观测分布偏移和动作分布不确定性分开测量并校准。这里仅分开检查可见性、分类器分歧和动作结果。没有训练随机网络蒸馏模型或校准失败概率。
- [Rewind-IL，2026-09-30 v2](https://arxiv.org/abs/2604.16683v2)检查相邻动作块在重叠时间内是否一致，并讨论如何恢复。这里物品可能已经离开，直接回滚库存会把真实变化抹掉。暂缓采用恢复机制，保留失败行做同输入重放。仅参考论文，未使用其实现。
- [scikit-learn 1.7.2，2025-09-09](https://pypi.org/project/scikit-learn/1.7.2/)、[多数表决技术说明](https://scikit-learn.org/stable/modules/ensemble.html#voting-classifier)、[该版投票实现](https://github.com/scikit-learn/scikit-learn/blob/1.7.2/sklearn/ensemble/_voting.py#L375-L397)，[BSD-3-Clause](https://github.com/scikit-learn/scikit-learn/blob/1.7.2/COPYING)。项目早于窗口，仅参考该版本的按类别计票。用 PyTorch 自行实现严格多数，分颜色、分机位处理三份已有权重，三种判断各一票时不改账。没有加入新依赖。分类器看到相同图像，不视作相互独立的传感器。

[新的对照](MULTIVIEW.md)表明，三票能减少部分单个模型的漏判，但另两份单模型在所测相邻帧上同样没有错误。真实滑落多恢复一条的同时，侧路虚报多误扣一次。保留投票为诊断选项，继续使用原单模型作为基线。

## 2026-12-17　RTX 4090 推理与 SimWeaver 原理重建

[三年检索原件、版本、许可及取舍](evidence/SIMWEAVER_SOURCES.md)覆盖 2023-12-17 至 2026-12-17。为验证上一阶段 CPU 结果能否在 isaaclab 复算，保留原版 LeRobot 0.7.1 参考环境，独立实现指定 SmolVLA 权重的前向。对齐同一批 315 个查询和七个条件，另查单个观测的完整动作。归一化误差和首条动作都通过数值比对，采用该实现作为单卡离线推理入口。

[实测报告](VLA4090.md)记录另一条独立路线。SimWeaver 作者仓库核查时只有 README。按论文缩小到已知矩形上的双点抓取、轨迹回放与视觉扰动，采用 PyTorch 约束求解、Warp 三机位渲染。保留已知角点和颜色定位基准。灰度补救在同输入和独立种子上验证后仍有拒识，单独保留。真实材料、自碰撞、双臂运动学和策略闭环留待有配套证据时验证。

## 2026-12-17　公开 HandUMI π₀.₅ 与 OpenArm 双腕折布闭环

沿用单卡原有合成布面与基准。按 2023-12-17 至 2026-12-17 的滚动窗口检查了公开模型、作者标定、关节和腕图顺序、视觉干预、受限逆运动学、主动试提、几何质量、网格和动作执行间隔。每次围绕上一组失败或不能区分的因素制定对照，[十二组来源与版本](evidence/FOLD_SOURCES.md)列出实际取舍及许可。直接策略使用公开的任务专用 π₀.₅。没有取得官方 π₁ 权重。

[首轮实验与独立复验](FOLD_LOOP.md)中，双腕定位、受限轨迹和单手补抓支持当前平铺矩形的反馈恢复。直接策略未完成对折，换用逐次固定的张合建议仍能驱动同一视觉辅助。已保留无模型、无反馈、指令、首次抓空、外观错配和时间间隔对照。未将几何控制的成功算作 VLA 的独立能力。网格加密和降低弯曲约束会改变表面高度，未经材料标定暂不替换基准。下一步取决于训练来源外的双腕图像和物体状态能否同时标定。见[完整命令](evidence/FOLD_RUN.md)、[动作与轨迹回执](runs/fold_loop/verification.json)和[补充结果](runs/fold_loop/supplement.json)。

## 2026-12-27 · 左爪首次张开与双腕闭合的时间对照

洛杉矶 2023-12-27 至 2026-12-27。检索 `wrist camera joint swap`、`HandUMI calibration`、`VLA stale observation counterfactual`。检索起点是[直接控制没有抓住布且旧实验只查闭合](FOLD_LOOP.md)。[核查记录](evidence/WRIST_TIMING_SOURCES.md)列出作者实现、版本、标定公式、数据集与许可范围。

- [UMI 2024](https://arxiv.org/abs/2402.10329)讨论延迟对齐。[DEFLECT 第三版图 4](https://arxiv.org/html/2605.19294v3)给出相同噪声下新旧观测比较的思路。这里把同一事件前 32 与 13 帧成对，保留原始采样时间。19 帧是主动选择的任务阶段差，不能当成摄像头延迟。未迁入外部训练代码。
- 采用 [HandUMI 采集与手眼标定实现](https://github.com/murobotics-ai/handumi-sw/blob/55e1e6e1f2a490029dec2548d754a28bd7d2ba64/src/handumi/calibration/spatial.py#L399-L428)的坐标约定，按会话标定独立投影。另用未提供给策略的 [ZED Mini 左半幅](https://github.com/murobotics-ai/handumi-sw/blob/55e1e6e1f2a490029dec2548d754a28bd7d2ba64/src/handumi/cameras/zedmini.py#L23-L39)检查黄色投影的变化。单路顶视不能补出指尖接触与三维布形。
- 保留原模型、渲染器、阈值与执行步数。加入分手、分区和提前窗口对照。补回真实右腕中心会同时提高左爪按时和过早张开的次数，因此不把这项干预交给控制器。新增 26 段仍来自训练来源。详见[实测与后续判据](WRIST_TIMING.md)。

## 2026-12-27 · 双腕成像与合爪时机

[腕图对照](WRIST_APPEARANCE.md)分开统计查询和整段轨迹。合成画面的布面投影改善后，扩展组按时左开仍只有 2/128 次查询。另一组 32 段实录中，640 分辨率下按时左合为 116/128，替换左腕中心后降至 1/128。两项分别测张开和闭合，不能合并计分。小布仿真中，右手有 7/32 条轨迹到过近角，合爪瞬间仍在角旁的为 0/32。

复核顺序为[腕图与安装](evidence/WRIST_APPEARANCE_SOURCES.md)、[分辨率与接触](evidence/WRIST_CONTACT_SOURCES.md)、[接管起点](evidence/WRIST_HANDOVER_SOURCES.md)和[动作前缀](evidence/WRIST_PREFIX_SOURCES.md)。在相同起点交叉回放已执行的 25 步，分别检查臂位和开度。几何辅助完成的前段单独计分。

## 2026-12-29 · 从近角到首次附着

[首次抓取](GRASP_WINDOW.md)的 32 条自主仿真中，左爪从未进入可抓范围，任一布角附着为 0/32。事后从 3 条轨迹挑出 19 帧，逐帧只改一次开度命令。8 次附着集中在 2 条轨迹上，每次只持续单帧，没有带动布面。复核时同时保留轨迹编号、当前帧和下一帧，避免把同一窗口中的相邻帧当作独立试验。[方法依据](evidence/GRASP_WINDOW_SOURCES.md) · [逐帧复算](evidence/grasp_window_20261229/public_recompute.py)

## 2026-12-29 · 右侧持有与左侧新抓

[持有对照](HOLD_DESCENT.md)覆盖 32 个场景，辅助轨迹中左侧新抓为 0/256。另用几何路径预先建立双抓，从同一个第 175 帧状态分支，只替换左臂七轴命令，保持右臂和两爪开度命令不变。第 176 帧最大网格边拉伸超过 15% 的比例，模型接管为 32/32，原位保持和延续几何路径各为 0/32。这一帧三组仍全部双持，单查附着状态会漏掉拉伸突变。[方法依据](evidence/HOLD_DESCENT_SOURCES.md) · [分支复算](evidence/hold_descent_20261229/public_recompute.py)

## 2026-12-29 · 接管首帧与全程结果

[接管对照](TAKEOVER.md)在 48 个场景各测 18 个条件。保持原方位和三维爪距、全幅上抬时，首帧超限为 0/48。保持原方位和高度、全幅拉开时为 48/48。全程统计中，原始接管、组合限制后直接撤除、组合限制后双臂随动的超限数依次为 48/48、30/48、0/48。

随动组峰值为 11.85%，连续双持至第 275 帧为 29/48，严格折布通过 0/48。复核时分列首帧拉伸、整段峰值、连续持有和最终折布质量。以上为仿真诊断，默认策略未变。[方法依据](evidence/TAKEOVER_SOURCES.md) · [配对复算](evidence/takeover_20261229/public_recompute.py)

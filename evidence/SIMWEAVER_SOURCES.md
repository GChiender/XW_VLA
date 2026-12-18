# RTX 4090 上能验证哪些 SimWeaver 与 π₁ 机制

2026-12-17，洛杉矶。按[阶段检索规则](../RESEARCH.md)回查 2023-12-17 至 2026-12-17 的论文、作者资料和源代码。关键词包括 `SimWeaver deformable manipulation`、`RGBench GarmentDynamics`、`Newton VBD cloth`、`libuipc cloth`、`π1 action video` 和 `OpenArm SmolVLA`。下列版本日期按来源记录，代码链接固定到提交。本文说明采用依据和验证方法，数值来自所引原文或明确列出的计算。

**首先分开三个问题。** 在已知布面几何下，双夹爪是否能把近边折到远边？本地 π₁ 缩小模型的动作是否依赖图像和目标编号？公开 SmolVLA 权重在真实示教上的动作能否从 CPU 移到 GPU？这三项即使分别成立，也还需要为折布任务建立相机、机器人和动作对应关系，才能测试由 RGB 策略控制的折布闭环。

## 1　原作的公开边界

[SimWeaver 论文 v1，2026-06-13](https://arxiv.org/abs/2606.15338v1)与[作者项目页](https://simweaver.github.io/)介绍了资产、物理、轨迹和部署流程。[官方仓库，2026-06-21](https://github.com/simWeaver/SimWeaver/tree/57ddf727889cd5869bdd47b0c0bfb537ed9cbdc5)在核查时只有 README，[发布说明](https://github.com/simWeaver/SimWeaver/blob/57ddf727889cd5869bdd47b0c0bfb537ed9cbdc5/README.md#L9-L17)仍将代码、资产和检查点列为待发布，未见仓库许可。[附录 K](https://arxiv.org/html/2606.15338v1#A11)还区分了计划公开的样本和需许可的工业资产。论文的 [arXiv 分发许可](https://arxiv.org/licenses/nonexclusive-distrib/1.0/)不能当作软件或资产许可。本阶段按公开原理独立重建小型算例。

原作在两台六自由度 Piper 上使用平行夹爪、一台俯视和两台腕部 D435i。五项任务为装袋后提起、折 T 恤、展平 T 恤、展开丝绸、抓起丝绸。每项用 200 条模拟示教分别全参数微调 π₀.₅，再进行 23 次真机试验。[表 3 和图 3](https://arxiv.org/html/2606.15338v1#S7.SS4)说明各任务使用不同的检查点。按表中比例换算，五项累计成功 20+21+19+22+23 = 105 次，共 115 次，约 91.30%。**矩形毛巾半折是本地简化题，不能沿用该成功率。**

## 2　从公开方法到毛巾半折

| 原文依据 | 本阶段取舍和可证伪检查 |
| --- | --- |
| [资产 §6](https://arxiv.org/html/2606.15338v1#S6)把三角网格与面密度、弯曲、拉伸和摩擦等实测材料属性关联。 | [布面模型](../pi1/cloth4090.py)用程序生成的矩形网格和已知角点。对同一组初值先改变平移、偏航和摩擦，再用独立种子复核。约束权重与实测织物常数分开记录。 |
| [求解器 §3](https://arxiv.org/html/2606.15338v1#S3)在 RGBench 上按夹爪开度调整布料自碰撞区域，抑制夹紧时的抖动，并处理离开该区域前的交叠。 | 轻量模型用距离投影、重力、桌面摩擦和局部双层支撑近似。满足捕获条件后固定角点，释放后观察自由运动。报告桌面穿透、最大伸长、最终速度及两层对应点距离。即使桌面穿透为零，布料仍可能自穿，理想附着也无法证明夹紧力或防滑。 |
| [选择式 §4](https://arxiv.org/html/2606.15338v1#S4.E1)和[附录 E](https://arxiv.org/html/2606.15338v1#A5)在规范网格上建立相邻抓点图。矩形取四角与边中点，四对相邻角可选，排除对角。还要检查可达性、交叉、间距、外露、遮挡和多层。 | 先固定已知近边的相邻两角。遮挡检查应排除网格近邻，避免把自身曲率当成另一层。固定边选取仅验证一组可用抓点，不能推断能从任意皱褶、RGB 图像或机器人关节限制中选点。 |
| [附录 D](https://arxiv.org/html/2606.15338v1#A4)要求抓后重新观察，保留已抓侧，失败侧重选，尝试耗尽后中止。[表 2](https://arxiv.org/html/2606.15338v1#S7.T2)把独立合成轨迹的通过率和同一条成功轨迹的 100 次重放分开。 | 先固定初值和夹爪路径，只改双侧闭合、单侧漏抓或均不闭合。比较实际附着记录和整片布的错位，避免仅凭两个角点接近就判定成功。若后续加入重试，必须对同一失败状态和相同尝试预算计分，重复一条轨迹不增加独立样本数。 |
| [§5](https://arxiv.org/html/2606.15338v1#S5)和[附录 B、C](https://arxiv.org/html/2606.15338v1#A2)考虑褶皱、相机色偏和增益漂移，并报告渲染画面可落后控制 1–2 步。 | 保持顶点轨迹不变，单独更换成像条件或延迟画面，检查 RGB 变化是否影响策略。相机变化不能改写物理真值。没有本机标定和实拍对应数据时，只能称为合成扰动。 |

**容易漏掉的反例。** 落下后整片毛巾一起滑走，两层仍能局部对齐。建议在成对错位之外，额外比较远边相对初始位置的位移和释放后的残余运动。若模型只在固定角点时有效，应保留为轨迹示教器，不能据此承诺视觉自主抓取。

## 3　VLA 的输入和输出能否对上

| 对象 | 可核实的约定 | 可比较的量 |
| --- | --- | --- |
| 公开 π₁ | [2026-12-16 发布页](https://www.pi.website/blog/pi1)与[论文 §3.2–3.3](https://www.pi.website/download/pi1.pdf#page=5)描述当前多视角观测和过去五个 1 Hz 时刻。生成专家读取主干缓存，未来视频能看动作，动作不能看未来视频。 | [OpenPI 的模型清单，2026-08-24](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/README.md#L61-L81)列到 π₀.₅，未见 π₁ 权重。其 [Apache-2.0](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/LICENSE) 对应所列仓库代码。现有证据支持检验信息流，无法做原模型逐输入对齐。 |
| 本地 π₁ 缩小原型 | [合成观测](../pi1/data.py)给出红蓝目标图像、二维状态、目标编号和阶段。[策略](../pi1/model.py)输出四步二维动作，可选预测未来画面。 | [配对评测入口](prototype4090.py)共享 CPU 生成的输入和噪声。比较原图、清空 RGB、反转目标及启闭视频预测时的动作变化，分别报告一步误差和闭环结果。编号选择不等于自然语言理解。 |
| 公开 OpenArm SmolVLA | [SmolVLA 论文，2025-06-02](https://arxiv.org/abs/2506.01844v1)给出一般方法。本项目使用 [2026-10-21 特定权重](https://huggingface.co/ethanCSL/openarm_pringles_lerobot_real_smolvla_10_v00/tree/8593bf2539eb663a536aac77c2ab6f33219a54ba)和 [2026-10-08 双臂记录](https://huggingface.co/datasets/ethanCSL/openarm_pringles_lerobot_real_v00/tree/2c1bc860347c44fc0fbae7567469d36ee49baa8d)，均标 Apache-2.0。[固定文件清单](openarm_smol_sources.json)包含摘要。 | 沿用 [CPU 基准](openarm_smol.py)的右腕、左腕、机身相机顺序、16 维状态和原任务文本。排除重复的前 10 条示教，在后 40 条的 315 个观测上，以相同噪声和归一化[比较逐次预测误差](vla4090.py)。还原后动作块为 50×16，在 30 Hz 序列取从零数第 15 项，对应半秒。误差接近不能推出完整动作块逐元素一致或机器人执行成功。 |
| SimWeaver 报告的 π₀.₅ | [附录 J](https://arxiv.org/html/2606.15338v1#A10)使用三路 RGB 和双臂关节状态。物理 500 Hz，控制和采样 25 Hz，输出 50 步关节动作块。 | 50 步的名义跨度为 2 秒。同样的步数在 30 Hz 约为 1.67 秒。虚拟夹爪的三维位置与开合标记缺少到双臂关节的映射。直接补零到 16 维、替换任务文字或交换相机后得到数值，均不能证明策略能折布。 |

[LeRobot 0.7.1，2026-12-10](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/pyproject.toml#L28-L32)声明 Python ≥3.12。目标 `isaaclab` 使用 Python 3.11，故保留独立的 CPU 参考环境。对照 [LeRobot 的前缀缓存与去噪](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/src/lerobot/policies/smolvla/modeling_smolvla.py#L776-L862)和 [Transformers 5.22.2 的视觉连接层，2026-11-06](https://github.com/huggingface/transformers/blob/6d195c6262a0ac2ef44f7b9a308617562286ff45/src/transformers/models/smolvlm/modeling_smolvlm.py#L410-L441)，检查[本地推理实现](../pi1/smol4090.py)的分组次序、注意力掩码和输出差值。两项参考代码分别采用 [LeRobot 许可](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/LICENSE)和 [Transformers 许可](https://github.com/huggingface/transformers/blob/6d195c6262a0ac2ef44f7b9a308617562286ff45/LICENSE)，均为 Apache-2.0。

## 4　单卡预算与替代实现

[NVIDIA 标准 RTX 4090](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/)配 24 GB 显存。SimWeaver [附录 J](https://arxiv.org/html/2606.15338v1#A10)报告 4 卡、每卡 48 GB、全参微调 30,000 步，显存规格与标准卡不符，文中没有解释原因。[附录 I](https://arxiv.org/html/2606.15338v1#A9.T11)另按 8 卡服务器计算示教成本。两组数字都无法推出这台机器的单卡吞吐。[OpenPI 资源表](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/README.md#L22-L32)对全参微调列出超过 70 GB。本阶段优先做冻结权重推理与小网格物理验证。

以 [SmolVLA 固定参数量](../pi1/smol4090.py)计算，450,046,176 个 FP32 参数仅权重就占约 1.68 GiB，计算式为参数量 × 4 ÷ 2³⁰。注意力中间张量、缓存、解码和其他进程另计。测速先预热，再在测量区间前后[同步 GPU](https://docs.pytorch.org/docs/2.7/generated/torch.cuda.synchronize.html)。[张量分配峰值](https://docs.pytorch.org/docs/2.7/generated/torch.cuda.max_memory_allocated.html)与[整卡剩余显存](https://docs.pytorch.org/docs/2.7/generated/torch.cuda.mem_get_info.html)分开报告。仅模型耗时不包含相机采集、视频解码、状态预处理及动作下发。

| 近三年的公开实现 | 采用或暂缓依据 |
| --- | --- |
| [RGBench 论文 v2，2025-11-12](https://arxiv.org/abs/2511.06434v2)及[作者代码，2026-07-30](https://github.com/hwk0809/RGBench/blob/5cc3d07209362b3bfdbfbc067168dea9a791690a/README.md#L281-L290) | 优先参考固定点与机器人分开测量的协议。后续有配准点云时可比较[两个方向的 Chamfer 距离](https://github.com/hwk0809/RGBench/blob/5cc3d07209362b3bfdbfbc067168dea9a791690a/rgbench/metrics.py#L17-L124)。该版 GarmentDynamics 求解器待发布。[代码 MIT、采集数据 CC BY 4.0、工业服装样本限非商业研究](https://github.com/hwk0809/RGBench/blob/5cc3d07209362b3bfdbfbc067168dea9a791690a/README.md#L426-L433)，本阶段用自建网格。 |
| [Warp 1.20.1，2026-12-12](https://github.com/NVIDIA/warp/releases/tag/v1.20.1)的 [PyTorch 弹簧基准](https://github.com/NVIDIA/warp/blob/74026ae841bef9dd2d33328078cd34da60c8ec2a/warp/examples/benchmarks/benchmark_cloth_pytorch.py#L7-L80)，[Apache-2.0](https://github.com/NVIDIA/warp/blob/74026ae841bef9dd2d33328078cd34da60c8ec2a/LICENSE.md) | 参考张量批处理和子步计时。弹簧力积分与距离投影的材料参数不能直接互换。只比较同一网格、同样物理时长下的变形、误差和耗时。 |
| [Newton 1.9.0，2026-12-10](https://github.com/newton-physics/newton/releases/tag/v1.9.0)，[Apache-2.0](https://github.com/newton-physics/newton/blob/56dd2bfd51de05685693de631222687bfb5676ea/LICENSE.md) | [Franka 布料示例](https://github.com/newton-physics/newton/blob/56dd2bfd51de05685693de631222687bfb5676ea/newton/examples/cloth/example_cloth_franka.py#L207-L237)分开求解机器人和 VBD 布料，并启用自接触。可作为后续接触基线。[安装要求](https://github.com/newton-physics/newton/blob/56dd2bfd51de05685693de631222687bfb5676ea/pyproject.toml#L28-L36)含 Warp ≥1.19，应独立验证依赖。不能把论文对旧版特定场景的失败率套到此版本。 |
| [libuipc 1.0.1，2026-12-15](https://github.com/spiriMirror/libuipc/releases/tag/v1.0.1)，[Apache-2.0](https://github.com/spiriMirror/libuipc/blob/94ada6c6bf6d8c496276aa2b3561d457eda4c64a/LICENSE) | [CUDA 薄壳教程](https://github.com/spiriMirror/libuipc/blob/94ada6c6bf6d8c496276aa2b3561d457eda4c64a/docs/tutorial/code/cloth.py#L23-L75)包括限应变、弯曲、固定点与地面接触。可用作高精度对照候选。教程只有两个三角形，不能据此宣称多层抓取或实时性能，原作也未披露使用这一后端。 |

上述物理求解器只作源码与方法核查。实际实验用本机 Warp 1.17.0 渲染，物理求解由 PyTorch 完成，见[运行记录](../VLA4090.md)。若进入材料校准阶段，应先锁定网格、物理时间、抓取路径和真实布面参考，再逐个替换求解器。只拿最终画面或每秒步数排名，会漏掉接触失效和时间步差异。

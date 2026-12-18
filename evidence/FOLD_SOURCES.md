# 折布闭环的资料来源与采用依据

检索日为洛杉矶时间 2026-12-17。窗口为 2023-12-17 至 2026-12-17。按[阶段要求](../RESEARCH.md)从可复现的限制继续查找原文和实现。版本日期指下文引用的提交、模型或原文版本。论文未授权的内容仅用于提取公开原理。第三方权重与视频都留在本机缓存。具体的推理输入和校验值见[来源清单](fold_sources.json)。

## 一　如何把几何示教换成可验证的双臂动作

- [π₁ 原文，2026-12-16](https://www.pi.website/blog/pi1)是项目研究目标。[本地缩小原型](../PI1_REVERSE.html)能在二维任务检验若干机制，动作维度与 OpenArm 不同。没有取得官方 π₁ 权重、未公开数据或教师轨迹。折布选用与 [π₀.₅，2025-04-22](https://www.pi.website/blog/pi05) 同系列的公开任务权重。所有结果按实际模型标注。
- [NONHUMAN-RESEARCH 的 HandUMI π₀.₅，2026-11-02](https://huggingface.co/NONHUMAN-RESEARCH/handumi-openarm-562-640-pi05/tree/86abb66ab96051f67aaca41e235adf69c6bf5b93) 标注 Apache-2.0。采用双腕输入、绝对关节动作、10 步采样、50 帧预测和 25 帧执行。模型卡报告 LeRobot 0.6.2，实测使用 0.7.1。换版本后只报告该实现的结果。没有做新训练或微调。
- [murobotics 的配套数据及归属说明，2026-11-01](https://huggingface.co/datasets/murobotics/handumi-towel-openarm-562-640/tree/3e3ba6d1ab3b3490e4a9ced946374e84797d9860) 标注 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。手持 HandUMI 录像来自 NONHUMAN 社区，由发布方转为 OpenArm v1 关节目标。共 562 段、200,835 帧。本地读前十段，采双腕帧、核对下一帧动作、提取关节链及桌面变换，并计算误差。原作者披露部分重定向有大误差。真实拍摄的腕图和计算出的关节目标都不能替代机械臂实测反馈。前十段属于模型训练来源，另用随机仿真检验迁移。
- 采用 [LeRobot 0.7.1，2026-12-10](https://pypi.org/project/lerobot/0.7.1/) 的官方 [PI05Policy](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/src/lerobot/policies/pi05/modeling_pi05.py) 与预处理、后处理实现，[Apache-2.0](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/LICENSE)。依赖 [Transformers 5.22.2，2026-11-06](https://pypi.org/project/transformers/5.22.2/) 的 Apache-2.0 版本。只在独立进程加载，严格核对权重名称、元素、数值和类型。没有把源码从第三方仓库拷进本项目。
- 对照 [OpenArm MuJoCo v1，2026-12-08](https://github.com/enactic/openarm_mujoco/tree/e7deadedb4efab16f7ae9dae0261bcefc726ae6e/v1)，[Apache-2.0](https://github.com/enactic/openarm_mujoco/blob/e7deadedb4efab16f7ae9dae0261bcefc726ae6e/LICENSE)。检查到末端参考点用 0.1951 m，配套 URDF 为 0.186 m。9.1 mm 的差距已超过本地理想点抓取半径 9 mm。按数据所用 URDF 建链，用 [MuJoCo 3.4.0，2025-12-05](https://pypi.org/project/mujoco/3.4.0/) 的 Apache-2.0 实现独立算正运动学。这个核对验证对同一模型的解释一致，不能验证真实长度与标定。

## 二　视觉反馈和辅助规划分别贡献了什么

- [SimWeaver v1，2026-06-13](https://arxiv.org/html/2606.15338v1) 与[作者仓库 2026-06-21](https://github.com/simWeaver/SimWeaver/tree/57ddf727889cd5869bdd47b0c0bfb537ed9cbdc5)说明研究方向。所查提交只有 README，未见可复跑的完整实现或代码许可。沿用[上版独立重建](SIMWEAVER_SOURCES.md)的简化约束与双层支撑。新增在线逐步求解，每次重新渲染当前双腕画面。原论文的材料测量、完整自碰撞、双臂碰撞与实机部署未复现。
- [BiFold v2，2025-06-16](https://arxiv.org/abs/2501.16458v2) 与[作者仓库 2025-06-26](https://github.com/Barbany/bifold/tree/0b763d16ef494ba01428f224c657845d3a2e3872)（MIT）把双手取放与语言目标关联。[FoldNet v6，2026-03-19](https://arxiv.org/abs/2505.09109v6) 和[作者说明](https://pku-epic.github.io/FoldNet/)提出关键点驱动的闭环。借鉴取放分解与重新观察。在桌上平铺阶段从双腕颜色轮廓估计矩形，首次尝试抓角后锁定。由于约定对折方向，必须保留纯几何和清空提示词的对照。未使用上述模型参数。
- [ActionGround，2026-09-27](https://arxiv.org/abs/2609.33256)、[Kinematic Re-Anchoring，2026-12-14](https://arxiv.org/abs/2612.22954) 将策略输出和空间目标分开处理。对照 [BAS-VLA 标定实现，2026-10-17](https://github.com/NEBULIS-Lab/Beyond-Appearance-Shifts/blob/51f0dab5b2edab6539f3bccda7a04b3cb1d52a6c/bas_vla/runtime/calibration.py)（MIT）。本项目只借鉴运行时几何约束思路，独立实现双腕反投影、按提议推进的取放控制器与独立的定时几何对照。新镜头参数提高右腕颜色轮廓重合度，未提高抓取，故保留初始配置。
- [VLCP，2026-08-17](https://arxiv.org/abs/2608.16978) 和 [RA-VLA v2，2026-10-07](https://arxiv.org/abs/2608.25585v2)分别提供重规划与检索增强的思路。本阶段不用额外语言模型、运行时生成代码或相似示教检索。这样能隔离单个冻结检查点与辅助几何的效果。

## 三　为什么大布巾能抓住却不能稳定放下

- [mink 1.1.0 关节限制，2026-02-19](https://github.com/kevinzakka/mink/blob/74b011f92369c715f15320b731e60cd671fdbd98/src/mink/limits/configuration_limit.py)（Apache-2.0）将关节范围作为逆解约束。这里只参考约束形式。采用固定轮次的投影阻尼最小二乘，保留最小误差解。在肩部第一、第三轴趋近共线前限制逆解分支。求解器有局部近似，不保证全局可达。另对近肩抬升限高，独立记录与原目标的差。
- [VLA 响应性实验，2026-11-11](https://arxiv.org/abs/2611.15491)讨论预测与实际执行窗口。[How Far Next，2026-12-10](https://arxiv.org/abs/2612.16123)讨论交互反馈和动作块长度。[StaKe，2026-06-25](https://arxiv.org/abs/2606.26801)使用抓取转换作为关键事件。结合前述 LeRobot 完整动作块接口，只读同一条预测中后半块的闭爪信号来调整尝试时机。前半块的执行预算、推理次数、提示词和原始落盘输出不变。未接入训练头或额外的真实未来状态。对新增的时机、限高和分支控制分别做对照。

## 四　如何区分抓取意图和抓取结果

- [SimWeaver 附录 D](https://arxiv.org/html/2606.15338v1#A4)描述保留抓取成功一侧的恢复机制。[FoldBack v1，2026-10-07，§III-B](https://arxiv.org/html/2610.10462v1)在提起后检验，保留成功侧并修正失败段。它使用点云和学习式判别。这里只采用事件时机与单侧补抓原则。用已知相机模型和已观测平面布角，比较试提后观测的黄色像素与仍平铺时应有的范围。没有引入深度流、接触真值、学习式判别或新训练。
- [IsaacSimFolding 的失败分析脚本，2026-10-15](https://github.com/joses2017smjh/IsaacSimFolding/blob/547f19c208981c1fd0037100b8b14be1aabe9f52/campaigns/20260921-horizon-pilot/analysis/failure-instrumentation/build_failure_analysis.py#L75-L137)（Apache-2.0）区分接近、运动耦合及有证据的接触。这里区分预测、下发给仿真器的闭合、模拟附着和末态质量。对照组包括仅试提与无条件双手重抓。评判阶段可读仿真器标志，决策阶段仅收到当前关节、图像、候选动作和执行长度。
- [Touch G.O.G.，2026-03-11](https://arxiv.org/abs/2603.10609)研究基于视觉触觉传感器的布料抓取。工程没有该触觉通道。保留双腕输入，不把已执行的手指开度等同于夹持力或实际接触。

## 五　试提后图像异常会不会导致错误补抓

[Blackout vs. Freeze，2026-12-04 v2](https://arxiv.org/abs/2609.39145v2)把相机黑屏与冻结分开干预。[图像退化与恢复研究，2026-02-01](https://arxiv.org/abs/2602.01158)讨论图像质量下降。核读 [LeRobot 0.7.1，2026-12-10 的 OpenCV 相机读帧实现](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/src/lerobot/cameras/opencv/camera_opencv.py#L545-L580)（Apache-2.0），区分有新帧到达和图像内容本身是否变化。此诊断只在预期有运动时比较双腕，不访问相机、不插帧、不训练图像恢复器。E 组开发发现同一路画面重复会绕过单视图检查，增加双路一致性和交换测试后冻结，在 F 组独立复查。[检查范围](../docs/superpowers/specs/2026-12-17-fold-guard.md)限于一次补抓决策，没有把离线拒绝等同于设备停机。

## 六　允许任意抓点是否足以解释直接策略失败

[Flat'n'Fold，2024-09-26](https://arxiv.org/abs/2409.18297)提供不同衣物和人机示范上的感知与操作基准。[ICRA 2024 Cloth Competition 数据与评测，2026-01-31 v2](https://arxiv.org/abs/2508.16749v2)单独评价悬空展布的抓姿选择。结合前述 [BiFold 取放代码，MIT](https://github.com/Barbany/bifold/tree/0b763d16ef494ba01428f224c657845d3a2e3872)，将选点、到达、在适当时刻闭合和最终对折分开测。没有移用其他任务的阈值或抓取器。在已有直接策略记录上算第一次闭合至指定角、近边和整个平面布面最短距离。放宽到连续平面只给出首次接触的机会，不推演得到接触之后的动作。

## 七　同一关节状态下两路腕图各有什么影响

[YUBI-Real2Sim，2026-12-06 v2](https://arxiv.org/abs/2610.17521v2)研究双腕鱼眼场景的重建误差和策略表现。[SIMPLER，2024-05-09](https://arxiv.org/abs/2405.05941)与[作者说明及图像入口，2026-09-30](https://github.com/simpler-env/SimplerEnv/blob/eddb5690749a1e34267807c0f7b5eede323918d7/simpler_env/utils/env/observation_utils.py)（[MIT](https://github.com/simpler-env/SimplerEnv/tree/eddb5690749a1e34267807c0f7b5eede323918d7)）启发了外观对照。这里不拟合 3D 高斯、不引入其他平台动作映射。用同一时刻的关节和相同采样噪声，左右腕分别在实录和虚拟视图间切换。虚拟画面使用近似标定和平铺矩形，整路替换同时改变背景、肌理、视角及可见布形。离线干预只能识别该路替换的净影响，不能分辨单一视觉因素。

[验证设计](../docs/superpowers/specs/2026-12-17-fold-loop-design.md) · [原始评价](../docs/superpowers/specs/2026-12-17-fold-evaluation.md) · [尺寸迁移](../docs/superpowers/specs/2026-12-17-fold-transfer.md) · [单侧抓空](../docs/superpowers/specs/2026-12-17-fold-recovery.md) · [结论与限制](../FOLD_LOOP.md)

## 八　同一份固定输入能否驱动补抓

[动作块稳定性研究，2026-10-01](https://arxiv.org/abs/2610.01626)把原有动作序列与扰动后重新查询分开比较。[A2C2，2025-09-27](https://arxiv.org/abs/2509.23224)研究在基础控制器之外加入逐步修正。核对上节所列 [LeRobot 0.7.1 的动作块接口](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/src/lerobot/policies/pi05/modeling_pi05.py)（Apache-2.0）。本项目保留同一双腕视觉辅助和试提纠正，只干预动作建议来源。用完全相同的固定张合信号代替模型，验证实时推理在当前控制器中的必要性。固定输入组的控制器仍可从图像修正轨迹，不能标作整条开环动作回放。未使用这两篇论文的参数或算法实现。

## 九　替换腕图的中央和外部是否等效

[IMPACT-VLA，2026-09-14](https://arxiv.org/abs/2609.15005)按动作阶段施加输入干预。[WARP-VLA，2026-10-13 v2](https://arxiv.org/abs/2610.11508v2)研究腕相机安装变化。[Captum 区域替换实现，2026-08-21](https://github.com/pytorch/captum/blob/8a689170a97dd6137b2b970fb943c50f123f1122/captum/attr/_core/occlusion.py#L26-L36)（[BSD-3-Clause](https://github.com/pytorch/captum/blob/8a689170a97dd6137b2b970fb943c50f123f1122/LICENSE)）给出连续区域替换思路。保留已有 96 像素中心范围，分别换内外区域，用旧的同一组时刻复测。使用另一来源的对应像素，不使用全黑常数、混合专家训练或显著性优化。替换可能引入拼接边界，结果只能说明输入敏感性。

## 十　夹指外观与近距离阴影的作用

[HandUMI 设备和实录说明](https://murobotics.ai/research/handumi)给出鱼眼腕摄像头与平行夹爪的关系。核对了 [2026-11-26 的硬件清单和装配](https://github.com/murobotics-ai/handumi-hw/tree/9cd734f7f2d630833876e92876a15f8c8959732c)和 [2026-12-15 的软件与夹爪宽度实现](https://github.com/murobotics-ai/handumi-sw/blob/c87344821d53df4305ba3578b82258acbeef0eea/src/handumi/feetech/gripper.py)，两个仓库均为 Apache-2.0。手持录像由 IMX335 录制，原研究实体折布结果来自 PiPER。配套的 OpenArm 状态来自重定向。只有控制器到工具的标定和估计桌面位姿，未确认原始录像每个腕镜头的精确外参和光照。没有将其他夹爪 CAD 直接当作该次采集装配。

[柔性物体仿真评估，2025-11-10 v2](https://arxiv.org/abs/2511.04665v2)和 [Re³Sim，2026-07-10 v4](https://arxiv.org/abs/2502.08645v4)分别提供将几何动力学和视觉重建分开评估的参考。此处保持网格、针点、关节运动、镜头焦距和模型全部不变，只验证简化夹指轮廓和按末端高度连续衰减的局部明暗。既没有拟合神经渲染器，也没有把真实图像贴入仿真。把按时闭合与提前闭合分开，另以独立初态实测直接策略。

## 十一　看起来对齐的布是否平整

[Wen 等，Variational r-Adaptive Cloth Simulation，2026-08-18 v1](https://arxiv.org/abs/2608.17833v1)讨论了空间分辨率和折痕、接触的关系。[FabricBench，2026-11-23 v1](https://arxiv.org/abs/2611.31577v1)区分了接触驱动的双臂操作评估和外观、形状泛化。核对了 [Newton 1.9.0，2026-12-10](https://github.com/newton-physics/newton/releases/tag/v1.9.0) 的 [布面弯曲示例](https://github.com/newton-physics/newton/blob/56dd2bfd51de05685693de631222687bfb5676ea/newton/examples/cloth/example_cloth_bending.py)（[Apache-2.0](https://github.com/newton-physics/newton/blob/56dd2bfd51de05685693de631222687bfb5676ea/LICENSE.md)）及 [VBD 求解说明](https://github.com/newton-physics/newton/blob/56dd2bfd51de05685693de631222687bfb5676ea/docs/solvers/vbd.rst)（CC BY 4.0）。保留当前实现和夹爪运动，分开检验空间分辨率与二阶邻接约束的影响。没有迁移上述论文的求解器或引入新的物理引擎。原始模型缺少通用自接触，分辨率与弯曲权重没有按材料标定。按[诊断方案](../docs/superpowers/specs/2026-12-17-fold-relief.md)只报告数值敏感性。

## 十二　直接策略是否受启动姿态或动作执行间隔限制

[Jung 与 Park，2026-08-12 v1](https://arxiv.org/abs/2608.11769v1)分析起始位姿对双臂策略用手偏好的影响。[What Makes a VLA Reactive?，2026-11-11 v1](https://arxiv.org/abs/2611.15491v1)区分了预测长度与实际执行的长度。[PICES，2026-10-18 v3](https://arxiv.org/abs/2610.19656v3)进一步研究无训练的执行长度选择。核对了 [OpenPI 的 DROID 示例第 114–137 行](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/droid/main.py#L114-L137)（2026-08-24 仓库版本，[Apache-2.0](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/LICENSE)）。本实验保留同一 LeRobot 模型、推理步数与动作解码，按[配对设计](../docs/superpowers/specs/2026-12-17-fold-cadence.md)固定两种执行间隔。仅比较仿真中的重新观测时机和起始姿态，不移用其他任务的阈值、异步服务、在线微调或自适应候选筛选。

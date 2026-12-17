# 单视角下，哪些滑落还留有证据

**先看箱沿两侧分别还剩什么，再看缺了几帧。** [单光斑渲染器](../pi1/recall_data.py#L23-L53)在 16×16 画面中给出四个含光斑的时刻，越沿前后各两个。若只遮中间两个，仍可观察到两侧的位置。若只遮最先两个，只剩单侧。两者缺帧数相同，能支持的判断不同。[原计数器的 confirmed 模式](../pi1/inventory.py#L54-L72)要求相邻两帧中光斑换边，且方向与模型判断一致。两端隔着空白帧时，这项检查无法通过。

## 论文和作者实现

检索日按洛杉矶日期为 2026-12-16，窗口从 2023-12-16 起。检索词包括 `VLA frame dropping partial occlusion`、`scene-induced occlusion`、`history interventions counterfactual`、`robot memory information gap`。论文链接固定到核读版本，提交日期按 UTC 标注。仅核对公开原文与源码，未运行第三方模型。

| 一手依据 | 可核对的机制 | 本项目取舍 |
| --- | --- | --- |
| [CronusVLA v2，附录 A 表 7](https://arxiv.org/html/2506.19816v2#A1.T7) · [SimX-OR，2025-11-04，MIT](https://github.com/LiHaoHN/SimX-OR/blob/e0d09fe8af265933bcdae760982c4596fb88ef84/LICENSE) | [整帧置黑与复用上一帧](https://github.com/LiHaoHN/SimX-OR/blob/e0d09fe8af265933bcdae760982c4596fb88ef84/experiments/SimplerEnv/simpler_env/evaluation/maniskill2_evaluator.py#L93-L102)、[圆形局部遮挡](https://github.com/LiHaoHN/SimX-OR/blob/e0d09fe8af265933bcdae760982c4596fb88ef84/experiments/SimplerEnv/simpler_env/evaluation/maniskill2_evaluator.py#L130-L143)分别实现。评测器在[环境推进后替换图像并存入历史](https://github.com/LiHaoHN/SimX-OR/blob/e0d09fe8af265933bcdae760982c4596fb88ef84/experiments/SimplerEnv/simpler_env/evaluation/maniskill2_evaluator.py#L337-L352)。 | 采用分组。原文的丢帧指重播旧图。直接删帧会把远隔的图变成相邻输入，另列。只消除光斑、仍见灰沿也单列。 |
| [LIBERO-Occ v2，§2.1–2.2](https://arxiv.org/html/2606.10862v2#S2) · [2026-06-10，MIT](https://github.com/litsh/Libero-Occ/blob/25cc040025c5001d75a5bfb3fd3bae1759d887b0/LICENSE) | 分开遮挡操作物、容器或两者，用目标分割面积相对无遮挡时的损失量化程度。[评测器](https://github.com/litsh/Libero-Occ/blob/25cc040025c5001d75a5bfb3fd3bae1759d887b0/univla/reference/RoboVLMs/eval/libero/evaluate_libero_emu_multi_gpu.py#L367-L389)读取已建场景，[发布清单](https://github.com/litsh/Libero-Occ/blob/25cc040025c5001d75a5bfb3fd3bae1759d887b0/RELEASE_MANIFEST.md#L14-L20)明确排除了生成和筛选代码。 | 借用遮挡对象的划分。分别查光斑、灰沿和无关区域。二维掩码无法验证三维遮挡或抓取可行性，生成的补充视图也不能充当独立传感器。 |
| [SimpleMemVLA v2，§4.5 图 6](https://arxiv.org/html/2609.05533v2#S4.SS5) · [2026-10-31，MIT](https://github.com/OpenBMB/SimpleMemVLA/blob/453d6ec293e63318bbc2bce545d0b9256ab1bc51/LICENSE) | 固定当前观测、指令、机器人状态及策略，遮去历史关键事件或无关片段，另换入内容相同或不同的历史。[RMBench 配置](https://github.com/OpenBMB/SimpleMemVLA/blob/453d6ec293e63318bbc2bce545d0b9256ab1bc51/simplememvla/benchmarks/rmbench.py#L34-L42)和[推理取帧](https://github.com/OpenBMB/SimpleMemVLA/blob/453d6ec293e63318bbc2bce545d0b9256ab1bc51/rmbench_sim/policy.py#L233-L280)区分头部历史与当前腕图。 | 采用配对编辑。图 6 是干预示例，上述代码只核实输入路径。多相机任务的表现不能外推到单视角。 |
| [MIKASA-Robo-VLA v1，附录 F.3 表 9](https://arxiv.org/html/2610.00604v1#A6.SS3) · [2026-12-16，MIT](https://github.com/CognitiveAISystems/MIKASA-Robo/blob/f131f80bea95d5953fc781d2aaa11a7a50b8c5ec/LICENSE) | 闪灯结束即可行动，阶段间隔为零，仍需记住先前的闪烁次数。[生成亮灭时序](https://github.com/CognitiveAISystems/MIKASA-Robo/blob/f131f80bea95d5953fc781d2aaa11a7a50b8c5ec/mikasa_robo_suite/vla/memory_envs/blink_count_button_press_vla.py#L355-L397)和[按下、释放、抬起及提交判分](https://github.com/CognitiveAISystems/MIKASA-Robo/blob/f131f80bea95d5953fc781d2aaa11a7a50b8c5ec/mikasa_robo_suite/vla/memory_envs/blink_count_button_press_vla.py#L501-L530)分开。 | 分开考察事件可见性和事后记忆时长。闪灯曾经出现，不能据此推断能恢复全程无图像线索的滑落。 |

## 最小对照与判读

以下是针对当前渲染器的验证建议。固定起点、冻结权重、动作历史和随机性，先在同一决策时刻比对记账，再单独看后续动作。

1. **改变证据位置。** 四个含斑时刻逐一保留或隐藏，共 `2⁴ = 16` 种。其中两侧均有证据的占 `(2²−1)² = 9` 种，仅一侧有证据的占 `2×(2²−1) = 6` 种，全部遮去有一种。这是掩码组合数，不能当作现场概率。凭两侧同色判定越沿，前提是同一物体连续运动且未绕过箱口。加入同侧折返、箱外经过和两个同色物体先后出现的反例，检验是否误扣。用等长无关段遮挡检查遮挡本身的影响。
2. **让两种真值对应相同观测。** [滑落分支](../pi1/packing.py#L145-L158)在 `hidden_slip` 触发时改变实物数量，画面只显示[静态箱沿](../pi1/packing.py#L36-L40)。默认普通分支少五帧。配对时让两支都经过相同的 `post_camera` 处理，逐帧比对完整输入、时间信息与缺帧标志。控制器初态相同且随机性固定时，完全相同的输入只能产生相同判断。两个真值不同，无法同时精确计数。若模型能区分，先查时长、事件标签或真值泄漏。
3. **分开计分。** 报告实际滑落中的正确扣减、无滑落中的误扣、未决和首次确认时刻，保留每组分母。若只遮住四个含斑时刻中的第一个或最后一个，中间两帧仍可能确认越沿。账目正确但拒绝停机的样本要单列。后帧才证实的滑落按确认时刻计，避免回填成越沿时已知。全程不可区分的配对单列，继续等待相同的空白图像不会增加证据。

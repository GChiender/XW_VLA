# 误装后的核验、回退与取回

**用同一条轨迹的两个分支，分别检验数量记忆和取回动作。** [旧闭环](../pi1/recall_loop.py#L43-L78)让首次触碰决定入箱画面。若要在入箱前阻止误装，还需在触碰和投放之间提供可独立观测的画面。

[上代常规场景](../RECALL.md#当误触会真正改变后续画面)中有 17/512 条首次误触并重复装入。第 12 条开始时已有一蓝，选红却又碰蓝，两个分支都以一红两蓝结束。

- [发生滑落](../runs/recall_wide/loop.json#L601)时，滑出一蓝后仍有一蓝，两位记忆却都清零。补红时已经齐全，模型仍多补一蓝。若进出事件都正确计数，此处只需补红。
- [没有滑落](../runs/recall_wide/loop.json#L67)时，箱中已有两蓝，补红后两位都亮，模型直接停机。即使数量判断正确，也要实际取出一蓝才能达标。

## 近三年的可核查依据

检索范围为 2023-12-16 至 2026-12-16，按论文首次公开或会议收录时间筛选。以下链接固定到核读的代码提交，许可指仓库根目录。仅做文献与源码核查，未运行第三方模型或复现实验。

| 研究与实现 | 原文和代码能支持的结论 | 本地适用边界 |
| --- | --- | --- |
| [Guardian，2025 预印本 §IV-A、D](https://arxiv.org/html/2512.01946v1#S4) · [a3d3fa3](https://github.com/paulpacaud/Guardian-FailCot/blob/a3d3fa36480f5be9fe085cc4ab7f679e82fa4033/examples/guardian.py#L50-L86) · [MIT](https://github.com/paulpacaud/Guardian-FailCot/blob/a3d3fa36480f5be9fe085cc4ab7f679e82fa4033/LICENSE) | `verify_plan` 用起始图、任务和计划检查可行性，`verify_subtask` 用动作前后图检查子任务结果。[抓杯示例](https://github.com/paulpacaud/Guardian-FailCot/blob/a3d3fa36480f5be9fe085cc4ab7f679e82fa4033/examples/run_example.py#L57-L124)展示了首次抓空和重试成功。 | 选红的计划即使合理，手里仍可能是蓝。持物颜色需在投放前单独核验。箱区前后皆空白时，须保留越沿过程才能区分刚入箱和空抓。 |
| [VoLo，2026 §4.2](https://arxiv.org/html/2606.07723v1#S4.SS2) · [b4e6230](https://github.com/NVlabs/VoLoAgent/blob/b4e623079ca8498a16bcd5016920d71f76c44d30/vlm_orchestrator/failure_handlers/vlm.py#L90-L122) · [Apache-2.0](https://github.com/NVlabs/VoLoAgent/blob/b4e623079ca8498a16bcd5016920d71f76c44d30/LICENSE) | 监控器可中断当前动作，抓错时改抓目标，掉落后按当前场景重排。另有[仿真真值检测器](https://github.com/NVlabs/VoLoAgent/blob/b4e623079ca8498a16bcd5016920d71f76c44d30/vlm_orchestrator/failure_handlers/gt_detector.py#L1038-L1138)读取接触对象、抓持及容器条件。 | 分开记录误触、空抓、错装和入箱后滑落。让 `touch`、`drawn` 和环境件数仅参与仿真与评分。用真值拦截只能作上限对照。 |
| [ReKep，2024 §3.3](https://arxiv.org/html/2409.01652v1#S3.SS3) · [63c43fd](https://github.com/huangwl18/ReKep/blob/63c43fdba60354980258beaeb8a7d48e088e1e3e/main.py#L118-L145) · [该提交未见根许可文件](https://github.com/huangwl18/ReKep/tree/63c43fdba60354980258beaeb8a7d48e088e1e3e) | 当前路径约束被破坏时，反向查找仍满足条件的阶段，并[清空旧动作队列](https://github.com/huangwl18/ReKep/blob/63c43fdba60354980258beaeb8a7d48e088e1e3e/main.py#L240-L253)。[官方演示](https://github.com/huangwl18/ReKep/blob/63c43fdba60354980258beaeb8a7d48e088e1e3e/README.md#L13)直接使用模拟器提供的跟踪信息。 | 保留当前估计数量，取消过期动作。若误装后恰好滑出多余的一件，取消取回。回退计划本身不会改变箱内实物。 |
| [FailSafe，2025 §III-C](https://arxiv.org/pdf/2510.01642#page=5) · [b863aae](https://github.com/Jimntu/FailSafe_code/blob/b863aaecc50407a769c191f67d79ddfaab9f6880/data/sanity_check.py#L135-L163) · [MIT](https://github.com/Jimntu/FailSafe_code/blob/b863aaecc50407a769c191f67d79ddfaab9f6880/LICENSE) | 将偏离位姿和候选纠正位姿插入原轨迹，继续执行余下任务，用最终成功信号筛选可用纠正。[抓方块验证](https://github.com/Jimntu/FailSafe_code/blob/b863aaecc50407a769c191f67d79ddfaab9f6880/failgen/sanity_solutions/check_pick_cube.py#L14-L65)从相同种子重置仿真。 | 已筛出的成功动作不能充当恢复率分母。取回失败、错取、预算耗尽都要保留，按终局计分。位姿修正不能直接证明能从箱内取出同色多件。 |
| [RecoverBench，2026 会议摘要](https://neurips.cc/virtual/2026/loc/atlanta/poster/139223) · [88f6fed](https://github.com/ErrorRecoveryBenchmark/ErrorRecoveryBenchmark/blob/88f6fedab46dd130a617e058f8d0d05a42c2ea3d/README.md#L17-L30) · [MIT](https://github.com/ErrorRecoveryBenchmark/ErrorRecoveryBenchmark/blob/88f6fedab46dd130a617e058f8d0d05a42c2ea3d/LICENSE) | 将[错抓](https://github.com/ErrorRecoveryBenchmark/ErrorRecoveryBenchmark/blob/88f6fedab46dd130a617e058f8d0d05a42c2ea3d/error_benchmark/framework/error_skills/e08_wrong_object.py#L94-L123)后放开重选与[错放](https://github.com/ErrorRecoveryBenchmark/ErrorRecoveryBenchmark/blob/88f6fedab46dd130a617e058f8d0d05a42c2ea3d/error_benchmark/framework/error_skills/e03_drop_at_wrong_place.py#L206-L245)后重新抓取分组。[评测协议](https://github.com/ErrorRecoveryBenchmark/ErrorRecoveryBenchmark/blob/88f6fedab46dd130a617e058f8d0d05a42c2ea3d/EVALUATION.md#L7-L44)分报正常起点与错误现场的成功率，默认首次满足即成功。仅核到会议摘要和官方实现。 | 从同一错误现场分支，避免把预防成功算成事后恢复。本地仍按停机时红蓝恰好各一件计分。 |

## 可推翻上述判断的对照

沿用同一冻结策略、配对初态、按尝试编号固定的外部扰动和相同动作预算。拒绝投放、重试与取回都记录成本。先复查已知失败，再冻结规则换未参与选择的种子。下列是实验开始前提出的判据。完成结果见[数量与纠错实验](../QUANTITY.md)，遮挡问题见[等时长对照](../VISIBILITY.md)。

1. **记忆能否正确扣减。** 固定画面，比较两位记忆和按颜色计数。连续进两蓝再出一蓝，应只补红。若仍补蓝，逐帧定位漏写、重复计入或多扣。箱外经过不应改变数量。
2. **预防是否依赖视觉。** 在相同候选动作上比较无核验、持物图核验及遮蔽或互换持物图。并列报告错物放行和正确物误拒。若遮蔽后仍能精确辨色，优先排查真值泄漏。
3. **取回是否改变终局。** 使用已多装且不再自行滑出的同一现场，比较仅计数与计数加取回。注入空取、取错色及取回前滑出，按实际观察到的出箱颜色更新。若只是少停机，或只在放宽预算后改善，就不能归因于取回能力。

分别报告全体成功数／全部轨迹、恢复数／实际触发轨迹、固定错误现场成功数／共同现场数，并保留重复装入、错误停机及未停机。旧版[空抓记录](../runs/recall_wide/loop.json#L219)中全体为 503/512，实际触发后为 501/510。两者回答不同问题。本页的建议只覆盖合成闭环，未验证真实抓持、物体可达性或官方 π₁ 的实现。

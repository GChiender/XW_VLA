# 阶段结果摘要

四组结果均来自已保存轨迹。本公开包修订没有重新推理或仿真。

| 组 | 基础 screen | strict | 解释 |
| --- | ---: | ---: | --- |
| prior_same_input_baseline | 0/16 | 0/16 | 历史同输入冻结策略 |
| independent_baseline | 0/16 | 0/16 | 不同种子冻结策略 |
| width_swap_diagnostic | 0/16 | 0/16 | 同输入固定通道诊断 |
| assist_corner | 16/16 | 16/16 | 同输入辅助几何控制 |

strict 是旧版 evidence/fold_quality.py 中 quality() -> conservative() 的二级工程筛选。早期归一化报告曾把缺失 strict 写成 0，辅助组的正确逐行重算为 16/16。基础 screen 与 strict 在所有文件中分列保存。

故障解释保留不确定性。现有数据支持宽度事件、接触几何和抓取时序共同参与，不能把失败归因于单一通道或单一时序因素。

原始轨迹和权重未随包提供。

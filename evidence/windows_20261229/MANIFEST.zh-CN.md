# 发布清单入口

本包包含四组、64 条逐行 strict 检查。除清单本身外，各文件的 SHA-256 见同目录 SHA256SUMS.txt。

- README.md，中文主入口
- README.zh-CN.md，中文入口副本
- PUBLIC_BASELINE.md，公开基线和边界
- MANIFEST.zh-CN.md，本清单
- REPRODUCTION.md，复算和完整复跑说明
- public_recompute.py，Python 标准库逐行校验脚本
- public_recompute_result.json，正例校验结果
- diagnosis_summary.json，历史诊断摘要
- stage_trace_audit.json，三组阶段数组审计
- stage_comparison_summary.json，四组相对证据摘要
- strict_score_recompute.json，评分器摘要、缺字段影响和 64 条逐行检查
- loader_equivalence.json，加载器等价性摘要
- source_review.md，一手论文和作者仓库链接
- experiment_results.zh-CN.md，结果摘要
- SHA256SUMS.txt，覆盖其余每个文件的哈希清单

原始轨迹、权重、会话和机器私有路径不在本包。

public_recompute.py 读取四份 JSON，包含 stage_comparison_summary.json。

# 复算与复跑说明

## 随附数据复算

在本目录执行 python -I -B public_recompute.py。脚本只使用 Python 标准库和随附 JSON，不访问 GPU、权重、相机、模拟器或私有路径。它直接从 64 个 row_checks 的 quality_inputs 计算 strict，并做组名、分母、索引、逐行、汇总、基础计数和评分器摘要交叉核验。

## 完整模型复跑

完整轨迹生成仍需要原项目环境、原始权重、输入文件和 Windows 扩展。公开包只提供可复核的轻量摘要。原始轨迹在受控工作区单独保留，没有复制到本包。

校验器输入固定为四份 JSON：stage_trace_audit.json、strict_score_recompute.json、diagnosis_summary.json、stage_comparison_summary.json。

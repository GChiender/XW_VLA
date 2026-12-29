# 公开基线与发布边界

公开仓库 main 基线：59727e167c4d9eccbc8cf7903f174f14cb408634。

该基线包含 evidence/appearance_*.py。本包不声称公开基线单独包含 Windows 专用策略文件、权重或原始轨迹。

## 可复算

它逐行复算 conservative 的八项条件：screen、open_end、paired_iou >= 0.80、support_fraction >= 0.50、max_stretch <= 0.15、worst_below_mm <= 2.0、peak_ik_mm <= 2.0、end_speed_mm_s <= 1.0。

脚本检查四组、每组 16 行、索引 0 到 15、行级 strict、汇总值和基础 screen 计数。缺项、类型异常、非有限数、组名或摘要不一致都会以非零状态退出。

## 需要外部环境

重新生成轨迹或重新运行策略需要外部环境、权重、输入文件和 Windows 扩展。原始轨迹不在本包内。包内结果只证明随附摘要的一致性，不宣称可以独立完成模型重跑。

## 校验器输入

public_recompute.py 读取四份 JSON：stage_trace_audit.json、strict_score_recompute.json、diagnosis_summary.json 和 stage_comparison_summary.json。四份数据分别用于三组审计、四组逐行 strict、历史诊断，以及基础 both/released/screen 与相对轨迹摘要交叉核验。

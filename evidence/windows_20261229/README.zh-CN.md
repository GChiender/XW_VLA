# REA Pi1 Windows VLA 公开包

这是脱敏的轻量结果包，面向公开仓库基线 59727e167c4d9eccbc8cf7903f174f14cb408634。包内不含权重、原始轨迹、私有路径、会话或凭据。

## 四组边界

| 组 | 输入边界 | 控制边界 | 基础评分 | strict |
| --- | --- | --- | ---: | ---: |
| prior_same_input_baseline | 历史同输入 | 原始冻结策略 | 0/16 | 0/16 |
| independent_baseline | 新场景、不同种子 | 原始冻结策略 | 0/16 | 0/16 |
| width_swap_diagnostic | 与历史基线同输入 | 仅交换宽度动作通道 | 0/16 | 0/16 |
| assist_corner | 与历史基线同输入 | overhead RGB 辅助几何控制 | 16/16 | 16/16 |

基础评分按 both/released/screen 记录。strict 由旧版 quality() -> conservative() 单独复算，不能把 screen 当作 strict。辅助组属于修改后的控制器结果。数据支持宽度事件、接触几何和抓取时序共同参与失败解释。

## 随附数据复算

执行 python -I -B public_recompute.py。脚本只依赖 Python 标准库和包内 JSON，逐行读取 64 个 row_checks，按 conservative 的 8 项逐一计算，检查四组名称、分母、索引、逐行结果、汇总、基本计数和评分器摘要。缺项或异常会以非零状态退出。

## 完整复跑范围

模型推理、模拟器、相机输入和 GPU 用时需要外部环境、权重、输入文件及 Windows 扩展文件。原始轨迹仅在受控工作区单独保存，本包不提供。

校验器读取四份 JSON，并对 64 条 row_checks 做逐行复算。完整模型复跑仍依赖外部环境。

# 近三年资料复核与采用决策

检索日期：2026-12-29。只记录论文页面或作者仓库的可核对链接。未确认的顶层许可证不作推断。本阶段不运行外部项目，不下载第三方大文件。

| 资料 | 一手链接 | 许可核对 | 采用与暂缓 |
| --- | --- | --- | --- |
| InterACT，双臂动作块与跨腕依赖 | https://proceedings.mlr.press/v270/lee25a.html ，论文 https://arxiv.org/abs/2409.07914 | 论文页未提供本阶段可直接复用的运行器许可 | 采用双腕动作同步和跨腕依赖审计，暂不改模型 |
| BiFold，双臂布料折叠 | https://github.com/Barbany/bifold | 本阶段未核实仓库顶层许可证 | 采用布料折叠任务分解作为问题定义参考，不复制代码 |
| SO-101 bimanual cloth fold | https://github.com/chuchugo/so101-bimanual-cloth-fold | 本阶段未核实仓库顶层许可证 | 记录其动作块与闭环服务边界，暂不运行或复制 |
| AnyBimanual | https://github.com/Tengbo-Yu/AnyBimanual | 本阶段未核实仓库顶层许可证 | 参考视觉对齐与双臂迁移问题，暂不改模型或训练 |
| OpenVLA | https://arxiv.org/abs/2406.09246 ，作者仓库 https://github.com/openvla/openvla | 仓库许可证页 https://github.com/openvla/openvla/blob/main/LICENSE | 保持状态、图像、动作和后续观测分列，当前权重不替换 |
| π0.5 / openpi | https://arxiv.org/abs/2504.16054 ，作者仓库 https://github.com/Physical-Intelligence/openpi | 仓库许可证页 https://github.com/Physical-Intelligence/openpi/blob/main/LICENSE | 保持原 HandUMI π0.5 权重和输入预处理 |

## 本阶段假设

冻结策略每个观测周期仍产生动作块。若宽度通道不对称是可修正的模型输出接口问题，则只依赖当前模型动作块的自适应通道修复应增加左腕开合事件。若抓取几何和时序仍主导失败，strict 和 held 将继续为零。

## 边界

model_width_repair 是动作干预诊断，不计作未修改 VLA 自主成功。它只读取模型输出和当前闭环批次，不读取布面真值、held、mesh、角点或外部规划器。新场景种子在执行前冻结，结果与旧同输入基线分开。

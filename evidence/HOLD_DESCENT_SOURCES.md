# 右爪持续抓持时左臂能否下降到布角

[上轮](../GRASP_WINDOW.md)改一帧开度得到的 8 次右爪附着都在下一帧消失。[旧接管](../WRIST_APPEARANCE.md)从第 150 帧右手持布、左侧保持初态开始，实时条件下左爪没有张开。**这次要看右手保持后，左爪自己是否下降、到角并新抓。** [仿真器](../pi1/cloth4090.py#L205-L215)会保留已闭合的附着点。强制闭合后的持续持有只能证明干预生效，不能证明策略学会了保持或实物不会滑脱。

检索窗口为洛杉矶 2023-12-29 至 2026-12-29，版本日期按 UTC。检索词包括 `bimanual coordination`、`CollaParte`、`semi-success replay`、`VLA counterfactual actions`。只核对论文、技术报告和源码，未运行外部项目。

## 采用哪些对照

- **分开控制两侧。** [Lee 等，CollaParte v1，2026-12-10，§3.1–3.5](https://arxiv.org/html/2612.17541v1#S3.SS1)让策略控制左臂，右臂重放动作。[作者实现](https://github.com/worv-ai/collaparte/blob/a27cc3e4fac4d8ac463cd37deab1ce9ebd0d5629/fermata/sim/partner.py#L86-L107)在物理步前分别写右臂关节和夹爪目标，[抬锅判定](https://github.com/worv-ai/collaparte/blob/a27cc3e4fac4d8ac463cd37deab1ce9ebd0d5629/fermata/sim/success.py#L160-L168)另查双侧指力。提交于 2026-12-14，[Apache-2.0](https://github.com/worv-ai/collaparte/blob/a27cc3e4fac4d8ac463cd37deab1ce9ebd0d5629/LICENSE)。本地保留双腕与双臂状态输入，仅在执行端覆盖指定右侧通道。没有指力信号，沿用点附着判据。
- **区分活动和有效抓持。** [Peng 等，BiCoord v1，2026-04-07，§3.2 式 5](https://arxiv.org/html/2604.05831v1#S3.SS2)把移动或闭爪算作活动。[§4.2](https://arxiv.org/html/2604.05831v1#S4.SS2)与[评测器](https://github.com/buaa-colalab/BiCoord-Bench/blob/c4577b8808e45c15836945ee23f01f89c8a056c3/script/eval_policy.py#L305-L340)分报阶段和最终成绩。提交于 2026-04-08，[MIT](https://github.com/buaa-colalab/BiCoord-Bench/blob/c4577b8808e45c15836945ee23f01f89c8a056c3/LICENSE)。本地逐帧查右侧 `held`，另计左侧首次附着、双持重叠与整条严格通过，保留全部试次。
- **保留前段和剩余预算。** [Larchenko，LeHome 技术报告 v3，2026-09-20，§3.2 表 1](https://arxiv.org/html/2606.27163v3#S3.SS2)将部分成功回放排除在常规成功率之外。[作者交接代码](https://github.com/IliaLarchenko/lehome_solution/blob/ca73828d82b61ad6cf60a0069f67892359a902d7/scripts/eval_worker.py#L1329-L1347)允许沿用当前动作块，提交于 2026-08-16，[Apache-2.0](https://github.com/IliaLarchenko/lehome_solution/blob/ca73828d82b61ad6cf60a0069f67892359a902d7/LICENSE)。本地沿用[连续求解和重新查询](appearance_handover.py#L97-L137)，前段计入 650 步。旧 `hold` 会固定双臂，不能充当右侧单独保持的对照。

## 如何解释闭环变化

[RESCUE v1，2026-10-09，§III-B](https://arxiv.org/html/2610.13516v1#S3.SS2)要求先验证无干预分支能复现原执行。[IMPACT-VLA v1，2026-09-14，§III-B–C](https://arxiv.org/html/2609.15005v1#S3.SS2)按查询边界干预，分支随后各自获取新观测。两文均未核实对应作者代码和许可。按[配对方案](../HOLD_DESCENT.md)借用对照方法，不引入模型或训练。

1. 同一左侧起点、同一行先核对前段、首轮腕图、状态编码、噪声和原始预测。第 151–175 帧的左侧指令应相同。若距角变了，先分解爪和布角各自的位移。左侧预测对右侧干预的反馈最早能在第 176 帧执行。
2. 第 151–275 帧比较 `width/free` 的右爪开度保持、`fixed/width` 的右臂姿态固定、`fixed/open` 的同姿态持有与松手。松手直接改变右持判据，最后一对重点比较左侧净下降、[相对上帧布角的距离](../pi1/fold_env.py#L247-L252)、[无遮挡抓取机会](../pi1/cloth4090.py#L88-L93)和新抓。布形、腕图与本体状态可能一起改变，单凭差异不能归因到某一输入。
3. 第 276 帧撤除约束后另计首次失去及完整严格成绩。若只有几何延续能双抓，仅支持该入口存在可达路径。按原场景与独立种子分别报告，所有前段辅助组都与全程自主成绩分列。

# 双腕抓布时，夹爪到达布角与闭合能否对上

[上一轮开度配对](https://github.com/GChiender/XW_VLA/blob/308f8e90e0c83b05f1d104195690df181b0726a2/evidence/windows_20261229_b/methods_and_conclusions.zh-CN.md#L5-L23)中，两对场景都未形成双抓。新增三组各 16 条，开合次数增加也没有改善严格成绩。**先查每只爪有没有进入同侧布角的可抓范围，再查进入时有没有由开转闭。** 若轨迹从未靠近角点，在原轨迹上平移闭合时刻也没有可用的抓取机会。重新查询会改变后续运动，须另做闭环对照。

洛杉矶检索窗口为 2023-12-29 至 2026-12-29，版本日期按 UTC。检索词包括 `bimanual cloth corner grasping`、`grasping volume`、`gripper closing timing frozen policy`、`Phase-Aware Chunk Execution`。以下为定向检索和源码核对，未运行外部代码。

## 采用与调整

- **区分距离与闭合。** [Nayak 等，2026-09-28，v2 §3.3](https://arxiv.org/html/2609.29340v2#S3.SS3)仅在夹爪由开转闭时选择布料节点，持有期间不重复选择。其抓取区域还检查边心与面心，[局限](https://arxiv.org/html/2609.29340v2#S5)包括无法模拟夹指内滑移。本项目沿用原来的指定角点、距离和遮挡条件，不放宽抓取范围。未核实到该文作者实现与代码许可。
- **分开记录接近、抓住和展开效果。** [De Gusseme 等，IJRR 2026，45(12)](https://biblio.ugent.be/publication/01KGSAGXT8WFJZJQZVE64P5DZB)讨论抓取成功与展开覆盖率的取舍。[竞赛官方实现，2025-01-09](https://github.com/airo-ugent/icra24-cloth-competition/commit/34dcac88c9dd1aaaccbc3fd4b06c86651a70cd0c)在[执行接近轨迹后闭合右爪](https://github.com/airo-ugent/icra24-cloth-competition/blob/34dcac88c9dd1aaaccbc3fd4b06c86651a70cd0c/cloth-tools/cloth_tools/controllers/grasp_hanging_controller.py#L156-L170)，另有[深度与掩码面积计算](https://github.com/airo-ugent/icra24-cloth-competition/blob/34dcac88c9dd1aaaccbc3fd4b06c86651a70cd0c/evaluation-service/backend/compute_area.py#L5-L38)，[MIT](https://github.com/airo-ugent/icra24-cloth-competition/blob/34dcac88c9dd1aaaccbc3fd4b06c86651a70cd0c/LICENSE)。悬挂衣物换抓不同于双腕从桌面起抓，仅借鉴分项判读。
- **保留全轨迹分母。** [Hu 等，FabricBench，2026-11-23，v1 附录 B.7](https://arxiv.org/html/2611.31577v1#A2.SS7)按手区分首次抓取、持有和释放，按轨迹计数。[表 2b](https://arxiv.org/html/2611.31577v1#S5.T2)中，同一 Diffusion Policy 在提丝巾任务换接触模型后成绩不同。本地保留原附着模型和严格评分，持有帧数另报，单点附着不能证明实物夹持稳定。[论文结论](https://arxiv.org/html/2611.31577v1#S7)称计划发布，未核实到对应实现与许可。

## 冻结策略下怎样检验时机

[本机执行器](../pi1/fold_arm.py#L101-L122)先限幅，[环境](../pi1/fold_env.py#L47-L94)按实际开度更新状态，≤7 mm 闭合、≥12 mm 张开，中间沿用前态。第 0 帧按[初始化](../pi1/cloth4090.py#L171-L178)单列。之后每步用[桌面限位后的夹爪位置](../pi1/fold_env.py#L22-L26)与[更新前的同侧布角](../pi1/cloth4090.py#L205-L215)比较，即 `jaw[t]` 对 `mesh[t−1]`。[三维半径 9 mm](../pi1/cloth4090.py#L17-L20)内还要通过[上层布料遮挡检查](../pi1/cloth4090.py#L88-L93)。已闭合的爪经过布角不会触发新的附着。逐手比较最近距离、闭合时距离、进入可抓范围且无遮挡的帧和仿真附着记录。[双抓](../pi1/fold_env.py#L206-L212)须有同一帧两手都持有，允许先后抓取。布面真值只用于事后核查。

**先保留原查询节奏。** [Nie 等，PACE，2026-11-03，v4 §3.1](https://arxiv.org/html/2606.00537v4#S3.SS1)区分预测长度和执行长度。[同日作者实现](https://github.com/niejunnan25/PACE/commit/5d0f4a92415f8899963cba7f0f929f1b9c5f75db)按[不含夹爪的关节速度选步数](https://github.com/niejunnan25/PACE/blob/5d0f4a92415f8899963cba7f0f929f1b9c5f75db/pace/src/pace/core.py#L71-L103)，[只执行所选前段并统计查询数](https://github.com/niejunnan25/PACE/blob/5d0f4a92415f8899963cba7f0f929f1b9c5f75db/pace/src/pace/rollout.py#L21-L53)，[MIT](https://github.com/niejunnan25/PACE/blob/5d0f4a92415f8899963cba7f0f929f1b9c5f75db/LICENSE)。本机[预测 50 步](../pi1/fold_env.py#L150-L156)，原配对每次[执行前 25 步](../pi1/fold_env.py#L101-L107)。未执行的预测、末尾保持段和新查询分开。作者默认双臂共 14 维，本机 16 维，不沿用其通道或示教阈值。

**暂缓训练和动态调度。** [Xu 等，BCP，2026-08-04，v1 图 1](https://arxiv.org/html/2608.03483v1#Sx1.F1)在双鞋任务保持后续执行长度相同，仅改变首次查询后的执行步数，观察到闭合失误随重规划时点改变。其完整方法冻结主策略，仍须训练决策头。[作者页](https://fleetfootwork.github.io/BCP/)的代码按钮没有指向仓库，未核实代码许可。若同一只爪多次到达可抓范围却错过闭合，可先固定权重、初态、噪声序列和总执行步数，仅移动查询时点，另报查询成本。若从未到达，优先检查臂轨迹偏差。新规则须在未参与选择的场景同时核对双抓和原严格成绩，不能用旧轨迹中事后选出的最佳帧判自主成功。

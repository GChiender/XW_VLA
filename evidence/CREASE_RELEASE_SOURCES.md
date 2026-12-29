# 双持后怎样区分越线、落点和松手偏差

[上轮随动](../TAKEOVER.md)在 O/Q/R 共 48 个几何预置双抓场景里，全程拉伸超过 15% 的为 0/48，连续双持到第 275 帧的有 29/48。最终脱离布角的有 33/48，末段双爪持续张开的仅 8/48，严格折布 0/48。**先查两角能否在持续双持时一起越线，再查最后受控位置和松手后的变化。** 只看最后两爪是否张开，无法定位哪一步先失效。

洛杉矶检索窗口为 2023-12-29 至 2026-12-29。检索词包括 `bimanual towel folding fold line trajectory release`、`cloth folding place reaching IoU`、`corner alignment fold towel`、`grasp hold release FabricBench`。下面列出与本次失效直接相关的论文、作者技术记录和源码。预印本与提交日期按 UTC。只读核对，未运行或引入外部项目。

## 哪些做法值得对照

- **路径与末端放下分开。** [De Gusseme 等，2025-03-17，Folding 与 Trial outcomes](https://journals.sagepub.com/doi/full/10.1177/17298806251322582)用四角估计折线，双臂保持爪距绕线走圆弧，终点高出起抓位 4 cm，部分开爪后缓退。首折后仍出现过布挂在单侧指尖的失败。本地可比较共用翻折进度和落点，暂不移植高度与半开动作。论文用带定制指尖的双 UR5e，本地按开度解除点附着，无法检验挂布。
- **记住初始落点，也追踪当前目标。** [Longhini 等，AdaFold v4，2024-12-20，§V-B](https://arxiv.org/html/2403.06210v4#S5.SS2)将未到落点的候选路径向目标直线延伸，[§VI-A](https://arxiv.org/html/2403.06210v4#S6.SS1)因遮挡用初始下半布面作投影重合率参照。[作者实现](https://github.com/albiLo17/Adafold/blob/a517a4850f8fcd8caebee48bb2ce30d47ee615c9/Adafold/mpc/mppi_planner.py#L170-L188)补齐候选路径，[控制循环](https://github.com/albiLo17/Adafold/blob/a517a4850f8fcd8caebee48bb2ce30d47ee615c9/Adafold/mpc/mpc_planner.py#L734-L759)结束后调用 [place](https://github.com/albiLo17/Adafold/blob/a517a4850f8fcd8caebee48bb2ce30d47ee615c9/assistive_gym/envs/half_folding_former.py#L556-L565)撤销约束、静置再计分。提交于 2025-06-15，[MIT](https://github.com/albiLo17/Adafold/blob/a517a4850f8fcd8caebee48bb2ce30d47ee615c9/LICENSE)。这是单臂、预抓起步，不能证明双爪同步最优。这里只借鉴固定参照与释放后复测，保留本地逐侧实时配对。
- **越线和终态各记一次。** [FabricBench v1，2026-11-23，附录 E.2 的 Fold T-shirt](https://arxiv.org/html/2611.31577v1#A5.SS2.SSS0.Px4)固定首次观测的衣物坐标系，用下摆越过中心及高度判阶段，双爪释放后静置 2 秒再查最终外形。本地改成逐角过线并保留原静置时长。作者采用[接触力释放](https://arxiv.org/html/2611.31577v1#S3.SS2.SSS0.Px3)，[项目网页源码](https://github.com/fabricbench/fabricbench.github.io/blob/489466f6c85213054902d8f3b2a484dba40e7fb5/index.html#L966)在 2026-11-26 仍标注评测代码待发布，未据此认定求解器可复用。
- **平均误差之外查较差的角。** [RPG v2，2026-12-22，附录 F、表 IX](https://arxiv.org/html/2610.02204v2#A0.SS6)用同一批 10 个仿真种子比较两套角对齐容差。5 cm 时 15 轮中最高 5/10，收紧到 1 cm 后每轮均为 0/10。作者列出途中丢一角、放下位置不可达等失败。[项目页](https://rpg-robot.github.io/)列出的实机指标为投影面积与边平行度，代码链接仍标为待发布。保留本地较差侧和远边漂移检查，不沿用外部容差。
- **先前达标和末帧达标分开。** [ClothDojo v1，2026-10-31，§IV-A](https://arxiv.org/html/2611.01190v1#S4.SS1)要求折叠评分持续达标。[作者评测器](https://github.com/clothdojo/clothdojo.github.io/blob/ba4cf0b87eec09e4fe49a8f65042a48e9c3f92c8/src/clothdojo/evaluation/fold_success.py#L54-L82)逐帧确认连续区间，[测试](https://github.com/clothdojo/clothdojo.github.io/blob/ba4cf0b87eec09e4fe49a8f65042a48e9c3f92c8/tests/test_fold_success.py#L19-L36)覆盖短暂中断和成功后又失败。提交于 2026-11-09，[原始代码 Apache-2.0，数据另列](https://github.com/clothdojo/clothdojo.github.io/blob/ba4cf0b87eec09e4fe49a8f65042a48e9c3f92c8/LICENSE_SCOPE.md#L7-L15)。[Himmens 双臂餐巾实测记录，2026-07-11](https://himmens.com/post/2026-07-11-linique-napkin-folding-robot/#act-exposed-the-stage-transition-problem)也区分人工起抓后的折叠与完整任务，未留统一试次数，只作分阶段的定性参考。

## 本轮建议与反例

1. **越线。** 在初始布面固定折线中心 `c` 和由近边指向远边的单位法向 `n`。对左右近角的桌面坐标 `pᵢ(t)` 分别算 `(pᵢ(t)−c)·n`。从负到正表示过线，取持续双持期间两值同时为正的首帧，另记回退。左右先后各过一次但从未同时在远侧，不能计双角越线。
2. **落点。** 在同一帧分别记近角至当前对应远角的平面距离、较差侧、两角高度和远边相对初始位置的漂移，距离用毫米。对齐瞬间若仍悬空或整布被拖动，须再查[支撑与远边漂移](../pi1/fold_env.py#L228-L287)。仿真网格只作事后诊断，使用几何信息的干预单列为辅助。
3. **释放。** [实际开度](../pi1/fold_env.py#L83-L94)达到 12 mm 时开爪，[当帧积分前即解除附着](../pi1/cloth4090.py#L205-L214)。逐侧取首次由持有转为未持有的帧 `tᵢ`，对比 `tᵢ−1`、`tᵢ` 与静置末帧。另记再次抓取、[最终脱离](../pi1/fold_env.py#L251-L271)和[末段双开](fold_quality.py#L69-L76)。两侧事件都存在才计算 `t右−t左`，缺失单列。
4. **对照。** 保留随动基线，在同一实际双臂路径下比较提前、到位同步、左先与右先松手。若开度变化同时改变爪距保护或后续轨迹，只能归为组合干预。全体与原先仍双持的子集分列，冻结候选后用新种子复验。沿用[严格判据](fold_quality.py#L39-L50)。以上来源均未在本地任务和相同路径下验证最佳释放帧差。

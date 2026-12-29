# 双抓后首个动作块的臂爪对照

**首块能检验释放前的拉伸和松手时机。双开后的再次闭合发生在后续动作块。** 按原轨迹逐行记录与[事件定义](WRIST_RELEASE.md#L54-L75)，同尺寸、同组、同行的两分支在第 275 帧均双持。两种尺寸各 32 行，几何控制均在第 277 帧完全脱手。实时模型截至第 300 帧完全脱手的有小布 32/32、大布 29/32。大布 O 组第 6 行、P 组第 5 和 12 行分别到第 302、310、301 帧才脱手，行号从 0 计。双开后任一爪首次重新闭合最早分别为小布第 312 帧、大布第 301 帧。

## 一手依据与取舍

洛杉矶 2023-12-27 至 2026-12-27，版本日期按 UTC。检索 `gripper control handover`、`arm gripper latency matching`、`phase-aware chunk execution`。本次仅查原文、静态代码和既有记录。

- **分手臂与夹爪。** [Ba 等，ContactPolicy v1，2026-10-17，§III-B 式 1、图 3](https://arxiv.org/html/2610.24485v1#S3.SS2)让视觉策略持续控制手臂，接触阶段单独切换夹爪控制。[§IV-C](https://arxiv.org/html/2610.24485v1#S4.SS3)检查臂姿对夹爪操作时机的影响。本地没有触觉和力反馈。[Luo 等，HIL-SERL v3，2025-03-20，§3.3](https://arxiv.org/html/2410.21845v3#S3.SS3)与[双臂动作拼接，2025-10-27](https://github.com/rail-berkeley/hil-serl/blob/c32939bccb65f3b8c43a9f9add3d322d4ab0264a/serl_launcher/serl_launcher/agents/continuous/sac_hybrid_dual.py#L432-L455)分开生成连续臂动作与离散爪动作，[Apache-2.0](https://github.com/rail-berkeley/hil-serl/blob/c32939bccb65f3b8c43a9f9add3d322d4ab0264a/LICENSE)。本地保留双爪连续开度。
- **保留同一时钟。** [Chi 等，UMI v3，2024-03-06，§V-B](https://arxiv.org/html/2402.10329v3#S5.SS2)在投掷中同时移除各路观测和动作的延迟补偿，观察到释放时机失配。[双臂调度，2026-05-26](https://github.com/real-stanford/universal_manipulation_interface/blob/d095ba9590df789df5189eea5ee7e431689038a6/umi/real_world/bimanual_umi_env.py#L493-L514)分别处理臂和爪的执行延迟，[MIT](https://github.com/real-stanford/universal_manipulation_interface/blob/d095ba9590df789df5189eea5ee7e431689038a6/LICENSE)。本地只按原帧比较，无法据此诊断硬件延迟。
- **只取已执行段。** [Nie 等，PACE v4，2026-11-03，§3.1–3.2](https://arxiv.org/html/2606.00537v4#S3.SS1)区分预测长度与执行步数。同日实现从[臂速计算中排除夹爪](https://github.com/niejunnan25/PACE/blob/5d0f4a92415f8899963cba7f0f929f1b9c5f75db/pace/src/pace/core.py#L79-L95)，按截点[执行完整动作向量](https://github.com/niejunnan25/PACE/blob/5d0f4a92415f8899963cba7f0f929f1b9c5f75db/pace/src/pace/rollout.py#L39-L48)，[MIT](https://github.com/niejunnan25/PACE/blob/5d0f4a92415f8899963cba7f0f929f1b9c5f75db/LICENSE)。本地固定[前 25 步](appearance_handover.py#L116-L135)，不改查询间隔。

## 本地 2×2 回放的解释

PA6-J采用 GG、GP、PG、PP 四种组合。首字母表示两臂，次字母表示双爪。G 取几何命令，P 取模型命令。第 276–300 帧仅换原命令的对应列，零基第 7、15 列为爪，其余 14 列为臂。核对[限幅](../pi1/fold_arm.py#L101-L122)后的开度。[先更新开闭状态](../pi1/fold_env.py#L76-L94)，[再按附着推进布面](../pi1/cloth4090.py#L205-L215)。分开记录前段和首块的[拉伸峰值](WRIST_LOAD.md)及所在帧、完全脱手和保持 30 帧的稳定性。第 300 帧仍有附着的行在首块内记为未完全脱手。

固定臂换爪，逐行比较 GP−GG、PP−PG。固定爪换臂，比较 PG−GG、PP−GP。对都有定义的同一指标，交互差为 PP−PG−GP+GG，表示换爪的影响如何随臂动作改变。借鉴 [Kim 与 Park，IMPACT-VLA v1，2026-09-14，§III-D 式 10](https://arxiv.org/html/2609.15005v1#S3.SS4)的四项差，原文研究跨阶段输入。ContactPolicy 与 IMPACT-VLA 未核实到对应作者代码及许可。此处四格为本地离线诊断，混合命令可能超出原策略分布，不能把保持段计为后续自主执行，也不能推断实机拉力或训练收益。

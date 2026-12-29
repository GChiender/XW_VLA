# 双腕折布的成像差异与夹指外观

洛杉矶 2026-12-27，检索窗口 2023-12-27 至 2026-12-27。提交时间按 UTC 记。检索词包括 `HandUMI OpenArm pi05 inference deployment`、`wrist camera gripper appearance transfer`、`cross-gripper policy transfer`、`fisheye real2sim`、`training-free gripper correction`。围绕[上一轮的左爪时序](../WRIST_TIMING.md)与[大布直控双侧抓取 0/32](../FOLD_LOOP.md)，筛选五项可复查的思路。只读取资料与既有结果，未运行外部研究代码、训练、推理或连接设备。

**优先分开检查相机距离和夹指轮廓。** 旧镜头离工具中心约 173 毫米，手持采集标定约为 87 和 90 毫米。旧渲染器把夹指直接画在图像坐标上，移动镜头会改变桌面和布的投影，夹指轮廓却仍由爪距决定。这允许做单因素干预，也可能造成指尖与布边的相对位置失真。已有结果只能说明换图会改变动作，尚未验证哪项修改能改善自主对折。

## 一　HandUMI 的真实部署、模型输入与标定

**实机结果只覆盖 PiPER。** [Meza 等，2026-11-17，§3.2、§4](https://arxiv.org/html/2611.22146v1)和[作者实录图 8、表 4](https://murobotics.ai/research/handumi)显示采集时使用 PiPER 指尖，部署时沿用 IMX335 双腕相机及相对于夹具的安装位置。π₀.₅ 微调后 7/20 次通过人工判断，14 维输入与动作的夹爪量为 0–1。不同模型的布位置未逐次配对。[OpenArm 模型卡，2026-11-02，Apache-2.0](https://huggingface.co/NONHUMAN-RESEARCH/handumi-openarm-562-640-pi05/blob/86abb66ab96051f67aaca41e235adf69c6bf5b93/README.md)只列带占位符的启动示例，评测栏明确为空。[重定向数据卡，2026-11-01，CC BY 4.0](https://huggingface.co/datasets/murobotics/handumi-towel-openarm-562-640/blob/3e3ba6d1ab3b3490e4a9ced946374e84797d9860/README.md)说明关节轨迹未经硬件验证。手持录像由 NONHUMAN 社区采集。

核查 [Mu Robotics 的软件入口，2026-12-26](https://github.com/murobotics-ai/handumi-sw/blob/194d8a2a656fcc36a8da6a111f25cca716d50972/src/handumi/scripts/cli.py#L44-L105)及[实机文档](https://github.com/murobotics-ai/handumi-sw/blob/194d8a2a656fcc36a8da6a111f25cca716d50972/docs/source/physical_robots/real_teleoperation.md#L170-L254)。`replay-real` 播放已有的关节记录，`teleop-real` 用手持设备遥操。上述入口、下述 LeRobot 分支及模型库中，未查到这份 OpenArm 检查点的实机闭环脚本与配对运行日志。[布局转换实现](https://github.com/murobotics-ai/handumi-sw/blob/194d8a2a656fcc36a8da6a111f25cca716d50972/src/handumi/dataset/external_layouts.py#L322-L351)区分规范数据和硬件插件。模型每侧为七个弧度关节量和一个以米计的逻辑开度，顺序先左后右。插件 `bi_openarm_follower` 的八轴用度，默认夹爪角端点为 0° 和 −60°，还需[单机开闭标定](https://github.com/murobotics-ai/handumi-sw/blob/194d8a2a656fcc36a8da6a111f25cca716d50972/src/handumi/real/openarm/gripper_calibration.py#L12-L57)。本机[仿真关节接口](../pi1/fold_arm.py)保留弧度和米。不能从模型卡示例推定两套接口可以直连。

### 图像与采样逐项对照

| 环节 | 上游与本机差异 | 本地取舍 |
|---|---|---|
| 录制与取帧 | [原文 §2、§3.1 表 2](https://arxiv.org/html/2611.22146v1)和[数据元信息](https://huggingface.co/datasets/murobotics/handumi-towel-openarm-562-640/blob/3e3ba6d1ab3b3490e4a9ced946374e84797d9860/meta/info.json)给出主机目标时刻滞后 40 毫秒、最近样本对齐、60 毫秒时差限值。原始 1280×960 腕图用 Lanczos 缩到 640×480 后按 H.264、CRF 23 编码。 | [本机按视频起始时间与帧号取 PTS](fold_data.py#L88-L123)，[14,799 个源状态的开度对齐无差异](../runs/wrist_timing/reference.json)。40 毫秒是选样规则，不能再统一平移已对齐的图像。动作第 1 步对应下一源帧。 |
| 图像入口 | [训练配置](https://huggingface.co/NONHUMAN-RESEARCH/handumi-openarm-562-640-pi05/blob/86abb66ab96051f67aaca41e235adf69c6bf5b93/train_config.json)指定 TorchCodec、不做图像增强、排除顶视。[时序试验](wrist_timing.py#L113-L131)用 PyAV 解码 RGB24，另做 2×2 平均、取整到 320×240。 | 同一 PTS、状态、噪声比较 640×480 原图直入与旧版缩小流程。两者经下述 LeRobot 实现都按比例双线性插值至 224×168，上下各补 28 行，再映射至 [−1,1]。最终大小一致不能保证边缘像素相同。解码器差别需另测。 |
| 模型与动作 | [冻结参数](https://huggingface.co/NONHUMAN-RESEARCH/handumi-openarm-562-640-pi05/blob/86abb66ab96051f67aaca41e235adf69c6bf5b93/config.json)、[前处理](https://huggingface.co/NONHUMAN-RESEARCH/handumi-openarm-562-640-pi05/blob/86abb66ab96051f67aaca41e235adf69c6bf5b93/policy_preprocessor.json)与[后处理](https://huggingface.co/NONHUMAN-RESEARCH/handumi-openarm-562-640-pi05/blob/86abb66ab96051f67aaca41e235adf69c6bf5b93/policy_postprocessor.json)规定单帧、双腕有序、视觉不作分位数归一、状态和动作按分位数处理。相对动作、视觉和本体记忆、实时动作块修正均关闭。 | [本机接口](fold_policy.py#L21-L125)显式给定每次 50×32 噪声，10 步采样，输出 50×16 绝对目标，执行前 25 步。[作者分支同步入口](https://github.com/murobotics-ai/lerobot/blob/fbb811fca92504439792b97d216f0d00c2268382/src/lerobot/rollout/inference/sync.py#L101-L127)逐次取动作，[队列实现](https://github.com/murobotics-ai/lerobot/blob/fbb811fca92504439792b97d216f0d00c2268382/src/lerobot/policies/pi05/modeling_pi05.py#L1299-L1346)也截取前 `n_action_steps`。没有作者实机时钟可比。 |

**版本核验。** Mu Robotics [公开分支 2026-09-01 自报 0.6.2](https://github.com/murobotics-ai/lerobot/blob/fbb811fca92504439792b97d216f0d00c2268382/pyproject.toml#L28)（[Apache-2.0](https://github.com/murobotics-ai/lerobot/blob/fbb811fca92504439792b97d216f0d00c2268382/LICENSE)）。以 Python 标准库静态解析，对照本机 [0.7.1，2026-12-10，Apache-2.0](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/LICENSE)。两版[缩放旧版](https://github.com/murobotics-ai/lerobot/blob/fbb811fca92504439792b97d216f0d00c2268382/src/lerobot/policies/common/vla_utils.py#L141-L215)与[新版](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/src/lerobot/policies/common/vla_utils.py#L141-L215)、[双腕整理旧版](https://github.com/murobotics-ai/lerobot/blob/fbb811fca92504439792b97d216f0d00c2268382/src/lerobot/policies/pi05/modeling_pi05.py#L1169-L1245)与[新版](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/src/lerobot/policies/pi05/modeling_pi05.py#L1357-L1433)、[归一化旧版](https://github.com/murobotics-ai/lerobot/blob/fbb811fca92504439792b97d216f0d00c2268382/src/lerobot/processor/normalize_processor.py#L266-L421)与[新版](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/src/lerobot/processor/normalize_processor.py#L269-L424)的相应函数语法树经 `ast.unparse` 输出一致。[旧采样器](https://github.com/murobotics-ai/lerobot/blob/fbb811fca92504439792b97d216f0d00c2268382/src/lerobot/policies/pi05/modeling_pi05.py#L769-L848)和[新采样器](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/src/lerobot/policies/pi05/modeling_pi05.py#L929-L1016)在显式噪声类型、注意力掩码和时间步选项上存在实现变化。没有证据证明此分支即训练提交或两个版本逐数值等价。

训练配置还写有 `eval_split=0.1` 和 `eval_split_seed=42`。[公开分支的划分](https://github.com/murobotics-ai/lerobot/blob/fbb811fca92504439792b97d216f0d00c2268382/src/lerobot/datasets/factory.py#L201-L225)按任务从末尾取样，数量向上取整，若对单任务全量按此执行，将留出末尾 ⌈562×0.1⌉ = 57 段。该函数未用这项种子，未取得实际训练段清单。原来 36 段均来自同一数据源，均已用于开发。

### 固定夹具和相机之间的几何

[构建清单](https://huggingface.co/datasets/murobotics/handumi-towel-openarm-562-640/blob/3e3ba6d1ab3b3490e4a9ced946374e84797d9860/meta/build_manifest.json)锁定 [HandUMI 软件 2026-10-27，Apache-2.0](https://github.com/murobotics-ai/handumi-sw/blob/55e1e6e1f2a490029dec2548d754a28bd7d2ba64/LICENSE)。以下三份源码的 SHA-256 均与清单相符。约定 `T_AB` 将 B 坐标变到 A，四元数为 xyzw。令 B 为机器人基坐标，T 为桌面，H 为控制器，P 为采集工具中心，C 为相机。

- [手持工具变换](https://github.com/murobotics-ai/handumi-sw/blob/55e1e6e1f2a490029dec2548d754a28bd7d2ba64/src/handumi/calibration/control_tcp.py#L350-L357)给出 `T_TP(t) = T_TH(t) × T_HP`。手持相机为 `T_TC(t) = T_TH(t) × T_HC`。原始采集位姿已知时优先从该链重建离线视角。
- [逐段首姿适配](https://github.com/murobotics-ai/handumi-sw/blob/55e1e6e1f2a490029dec2548d754a28bd7d2ba64/src/handumi/scripts/replay/replay_in_sim.py#L977-L994)与[实际乘法顺序](https://github.com/murobotics-ai/handumi-sw/blob/55e1e6e1f2a490029dec2548d754a28bd7d2ba64/src/handumi/retargeting/handumi_to_robot.py#L116-L144)表明，`G(t) = T_BT × T_TP(t)` 的右侧乘零平移旋转 `A`，其中 `R_A = R_G(0)ᵀ × R_home`，得到机械臂目标姿态。若从理想目标回推采集相机，须右乘 `A⁻¹ × T_HP⁻¹ × T_HC`。实际逆解有残差，`A` 随录像和左右手改变。新仿真场景不能查询测试录像首姿来设定相机。

[首会话原始标定，2026-10-13，许可栏为 other](https://huggingface.co/datasets/NONHUMAN-RESEARCH/yellow-towel-279/blob/3c366b4f05e0574eecd2f2f6c9298cadaf24592d/meta/info.json)与前 36 段的关联见[上次校验](WRIST_TIMING_SOURCES.md)。用 `1000 × ‖translation(T_HP) − translation(T_HC)‖₂` 计算毫米距离，焦距按 1/4 缩放，主点按 `(c+0.5)/4−0.5` 缩放。距离不受坐标系旋转影响。独立核验可对[已存相机系 TCP 向量](../runs/wrist_timing/pixels.json)取范数。

| 320×240 腕图 | 相机距工具中心，毫米 | fx、fy，像素 | 主点，像素 | 工具中心投影，像素 |
|---|---:|---|---|---|
| 采集左 | 86.675 | 97.04、96.95 | 156.23、115.28 | 165.17、118.19 |
| 采集右 | 90.183 | 93.49、92.98 | 156.46、123.81 | 162.11、123.31 |
| 原仿真左右 | 173.349 | 94.67、94.67 | 159.50、119.50 | 159.50、119.50 |

[旧版相机](../pi1/fold_camera.py#L124-L136)距离为 `√(95²+145²)` 毫米，[等距投影](../pi1/fold_camera.py#L24-L36)中心焦距为 `160/1.69` 像素。[指尖图形](../pi1/fold_camera.py#L61-L74)在 `frac=0` 时的连续内缘间距为 `320 × (2.55 × w + 0.007)` 像素，w 为米。零开度时仍有 2.24 像素，这是画法参数，不能解释为真实间隙。建议保留原仿真基线，先固定夹指画法单独改距离，再固定镜头只改夹指，最后检查耦合。采集距离可以作干预依据，不能据此宣布完成了 OpenArm 实物标定。

**开度有两套刻度。** 首会话的 `handumi.target_robot.configuration.gripper_max_width_m` 和 [PiPER 参数](https://github.com/murobotics-ai/handumi-sw/blob/55e1e6e1f2a490029dec2548d754a28bd7d2ba64/configs/robots/piper.yaml#L53-L61)为 0.066 米，[OpenArm 参数](https://github.com/murobotics-ai/handumi-sw/blob/55e1e6e1f2a490029dec2548d754a28bd7d2ba64/configs/robots/openarmv1.yaml#L34-L39)为 0.088 米。[作者转换程序](https://github.com/murobotics-ai/handumi-sw/blob/55e1e6e1f2a490029dec2548d754a28bd7d2ba64/src/handumi/scripts/conversion.py#L1140-L1168)把归一开度乘以目标最大宽度。按相同 Feetech 比例匹配轮廓时，PiPER 名义开度为 `66/88 × w_OpenArm = 0.75 × w_OpenArm`。只在解释采集外观时用这个倍率，模型状态、动作和既有 12 毫米判据均沿用 OpenArm 尺度。该换算没有测量指尖形变和实际接触间隙。

若暂定右夹指沿相机水平轴平移、处于工具中心深度且接近光轴，局部投影间距对 OpenArm 开度的斜率约 `93.49 / 90.02 × 0.75 = 0.779` 像素/毫米。90.02 毫米是[右手工具中心的相机系深度](../runs/wrist_timing/pixels.json)，与上表欧氏距离有别。旧夹指顶边斜率是 `320 × 2.55 / 1000 = 0.816` 像素/毫米。这个近似例子说明不能仅因镜头距离接近两倍就把指距图形也加倍。实际斜率还受指型、轴向、深度与畸变影响，需用不同开度的可见边界检验。

### 已有反例的事后复算

[作者逐段核验文件](https://huggingface.co/datasets/murobotics/handumi-towel-openarm-562-640/resolve/3e3ba6d1ab3b3490e4a9ced946374e84797d9860/meta/openarm_validation.json)（SHA-256 `f48a4a8055e5b06597fe30471394ed902094acf0170f9dae067584ebfea2d6d9`）共 562 段，56 段至少一次超出作者的逆解阈值。前 36 段中，零基 0、1、7、14、21、23、24、25 号共 8 段有位置误差超过 30 毫米的帧，共 42/14,799 帧，最差 158.20 毫米。前 36 段没有超过 45° 的帧。[逆解明细](https://huggingface.co/datasets/murobotics/handumi-towel-openarm-562-640/blob/3e3ba6d1ab3b3490e4a9ced946374e84797d9860/meta/ik_fidelity.json)给出段内最大值，不能确定这些帧是否落在当前观察点。

按[原有计分记录](../runs/wrist_timing/score.json)的 `rows` 取 `event=left_open`，`lead=13` 的 `first_step` 取 8–18 步，`lead=32` 取 1–25 步。每格依次为按时次数、过早次数、同段四次全按时且均无过早的段数。两窗的采样噪声分别固定，每段四次，0 表示未跨阈值。保留原分母，分层仅作敏感性分析。

| 输入 | 全部 36 段，每窗 144 次 | 未超阈 28 段，每窗 112 次 | 曾超阈 8 段，每窗 32 次 |
|---|---:|---:|---:|
| 原图 `recorded` | 133、1、30 | 101、1、22 | 32、0、8 |
| 交换左腕时刻 `time_target` | 2、127、0 | 0、96、0 | 2、31、0 |
| 合成双腕 `sim_pair` | 5、1、0 | 5、1、0 | 0、0、0 |
| 合成双腕补真实右中心 `restore_other_center` | 115、79、2 | 88、59、2 | 27、20、0 |

原图出现按时失败的 2、4、6、13、33 号均在未超阈组。右中心带来的按时和提前启动同时增加，在未超阈组仍可见。段内大误差不能单独解释该现象。较小误差与布形、接触和相机误差仍可能共存。

## 二　按开度选夹指轮廓，单列接触边缘

[Goler 等，2026-12-11，§III、§IV-C、附录 B-D](https://arxiv.org/html/2612.17795v1)用同一相机与安装座隔离指型差别，按实测开度选最接近的目标夹爪照片。§V-B 指出，外观替换可能丢失形变、阴影与物体接触处的信息。作者对不同策略分别训练扩散策略，[项目页](https://umi2umi.github.io/)仍标代码待发布，未确认可复用的实现或许可。

**改造为离线检验。** 在开发段按手和开度建立轮廓参考，不用当前受测段的未来图。固定腕姿、夹爪间距、左腕图和噪声，将指腹内部、轮廓边线、可见布边、其余背景分开。布边与轮廓相邻或相交的像素另列，避免同一像素同时算进两种解释。只替换一层并核对其余像素，增加等面积非接触区和同图复制对照。没有干净空夹具照片时，模板可能夹带布色与姿态，只能报告区域敏感性。

## 三　区分图像替换与仿真真值

[Hwang 等，2026-11-30，§IV-A、§V-C](https://arxiv.org/html/2611.41730v1)的 GripSwap 按开度选离线夹指模板，DT-Comp 则使用仿真掩膜、相机参数与无夹具场景深度比较遮挡。查阅[作者附件](https://arxiv.org/src/2611.41730v1/anc/release/README.txt)、[条件定义](https://arxiv.org/src/2611.41730v1/anc/release/configs/p2_cells.json)和[配对分析源码](https://arxiv.org/src/2611.41730v1/anc/release/analysis/paired.py)。附件提供分析与数据，未确认完整运行器和代码许可。

用标准库读取[π₀.₅ 的原始 CSV](https://arxiv.org/src/2611.41730v1/anc/release/outcomes/PI05_p2.csv)，900 行，9 个条件各 100 行，以 `suite, task_id, init, seed` 配对，键集相同且组内无重复。修正试验中 `g3` 成功 1/100，`g3_gs` 为 25/100，`g3_dt` 为 39/100。后两者同时成功 17 次、仅模板成功 8 次、仅深度合成成功 22 次、同时失败 53 次。与[作者输出](https://arxiv.org/src/2611.41730v1/anc/release/analysis/verdicts_PI05.txt)的总数相符。这是 LIBERO 刚体任务，不能据此推断布料成功率。

**采用输入边界。** 仿真器可用网格和深度形成可见 RGB。模型或在线辅助器只读当前允许的双腕 RGB、已执行状态、任务及已有采样噪声。额外使用网格标签、无夹具深度、未来帧或实录补图的条件只作诊断，接触标志与布角真值仅用于独立判分。该文 §IV-B 的响应矩阵用于相对末端增量，不套到本模型的绝对关节动作。

## 四　分开渲染背景与动态前景

[YUBI-Real2Sim v2，2026-12-06，图 2、§III](https://arxiv.org/html/2610.17521v2)在同一机器人上固定腕相机外参，用深度合成背景与动态网格。作者 2026-11-09 的[鱼眼缩放、反投影和有效射线](https://github.com/airoa-org/yubi-real2sim/blob/c1d5d416f2d42061e60c32cbb25de5cb6018f804/robosuite_env/rendering/fisheye_model.py#L34-L135)及[策略调用](https://github.com/airoa-org/yubi-real2sim/blob/c1d5d416f2d42061e60c32cbb25de5cb6018f804/robosuite_env/rollout/observe/policy_client.py#L246-L288)可供核对。仓库代码 Apache-2.0，[GaussianWrapping 仅限非商业研究和评估](https://github.com/airoa-org/yubi-real2sim/blob/c1d5d416f2d42061e60c32cbb25de5cb6018f804/README.md#L683-L718)。

**采用对照方式。** 只替换背景或布面色调时固定像素射线、网格、深度次序和爪距。分别量有效视域、边缘错位和动作变化。不要同时更换镜头和纹理，也不把图像相似度当成抓取成绩。当前不训练三维高斯背景，不引入其刚体附着规则。

## 五　分别审计图像与动作适配

[Mirage v2，2024-06-16，§V-A、§V-B](https://arxiv.org/html/2402.19249v2)将目标机器人图像中的机械结构替换为源机器人外观，并单独处理两台机器的运动响应。核查作者 2024-04-29 的[腕图处理与合成](https://github.com/BerkeleyAutomation/mirage/blob/3c8570b1bcca4c820f9a1708a2963331a762174e/mirage/mirage/ros_ws/src/gazebo_env/scripts/write_data_node_panda_gripper_to_panda_ur5_gripper_multi_real_better_wrist_early_inpaint.py#L610-L629)和[夹爪映射](https://github.com/BerkeleyAutomation/mirage/blob/3c8570b1bcca4c820f9a1708a2963331a762174e/mirage/mirage/gripper_interpolation/robosuite/gripper_interpolator.py#L44-L66)。[该提交根目录](https://github.com/BerkeleyAutomation/mirage/tree/3c8570b1bcca4c820f9a1708a2963331a762174e)未见明确的项目许可，不移植代码。

**暂缓改变动作。** [本机原闭环](../WRIST_TIMING.md)左爪动作前缀与执行开度的最大值均只有 5.683 毫米，尚未发现执行器截掉达到 12 毫米的建议。保持原前缀长度、限位与控制器，先对比原始指令、执行动作和两窗越阈，另查同一几何状态下的目标与实际工具中心残差。若将来测试动作适配，单列该组并保留纯几何和直接控制。冻结选择后再用未参与调整的场景检查双侧抓取、稳定释放和布形。提前张开增加、末端位置偏移或仅有辅助器成功，都不足以认定模型自主对折改善。

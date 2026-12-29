# 双抓后左臂接管，如何分开检验上抬和拉开

[上轮首帧](../HOLD_DESCENT.md)中，冻结 HandUMI π₀.₅ 在第 176 帧接手左臂，O、Q 各 16 个场景都同时上抬并拉开，32/32 的局部拉伸超过 15%。[原位和几何延续](hold_descent_20261229/public_rows.json)均为 0/32。三组只能定位到左臂动作改变，尚不能判定哪一项引起超限。

检索窗口为洛杉矶 2023-12-29 至 2026-12-29，版本日期按 UTC。检索词包括 `cloth competition dual arm stretching force`、`UMI inter-gripper`、`real-time chunking overlap`。以下只核对论文、作者技术文章与固定版本源码，未运行外部项目。

## 三条可借鉴的证据

- **间距和受力分开测。** [De Gusseme 等，ICRA 2024 Cloth Competition，v2，2026-01-31，§3.1 第 6 步](https://arxiv.org/html/2508.16749v2#S3.SS1)在双抓后拉开悬挂衣物。[作者控制器](https://github.com/Victorlouisdg/cloth-competition/blob/34dcac88c9dd1aaaccbc3fd4b06c86651a70cd0c/cloth-tools/cloth_tools/controllers/stretch_controller.py#L147-L245)用两侧平滑腕力的一个分量之差除以二估算张力，分别检查 2 N 张力和 0.9 m 末端间距上限。提交于 2025-01-09，[MIT](https://github.com/Victorlouisdg/cloth-competition/blob/34dcac88c9dd1aaaccbc3fd4b06c86651a70cd0c/LICENSE)。本地[求解器](../pi1/cloth4090.py#L203-L236)用爪位加抓取偏移牵引布角，另有桌面接触和摩擦。爪距、布角间距和最受拉的局部网格边可以不同。保留[原网格边判据](../pi1/fold_env.py#L237-L245)，不把应变换算成牛顿。
- **在共同坐标系里查双爪相对位置。** [Chi 等，UMI v3，2024-03-06，§V-C](https://arxiv.org/html/2402.10329v3#S5.SS3)的双臂折衣实验中，带相对位姿的策略成功 14/20，训练和评估均移除此输入后为 6/20。[观测构造](https://github.com/real-stanford/universal_manipulation_interface/blob/d095ba9590df789df5189eea5ee7e431689038a6/umi/real_world/real_inference_util.py#L119-L147)先变换两臂基座坐标，再相对另一侧末端计算位姿，见[推理调用](https://github.com/real-stanford/universal_manipulation_interface/blob/d095ba9590df789df5189eea5ee7e431689038a6/eval_real.py#L472-L481)。提交于 2026-05-26，[MIT](https://github.com/real-stanford/universal_manipulation_interface/blob/d095ba9590df789df5189eea5ee7e431689038a6/LICENSE)。本地只用实际爪位做配对检查，保留冻结模型输入。该消融没有单独检验恒定爪距对局部应变的影响。
- **检查接手后的整段动作。** [Physical Intelligence 技术文章，2025-06-09](https://www.pi.website/research/real_time_chunking)和 [Black 等，RTC v2，2025-12-05，§3.2–3.3](https://arxiv.org/html/2506.07339v2#S3.SS2)利用前后动作块的重叠部分引导新动作。[作者 Kinetix 代码](https://github.com/Physical-Intelligence/real-time-chunking-kinetix/blob/9296f31d62d5bfeb5779dcb2f9bcf71ca37f448b/src/model.py#L224-L259)对预测与前块的误差加权，[评测端](https://github.com/Physical-Intelligence/real-time-chunking-kinetix/blob/9296f31d62d5bfeb5779dcb2f9bcf71ca37f448b/src/eval_flow.py#L82-L126)按推理延迟拼接执行。提交于 2025-12-08，[MIT](https://github.com/Physical-Intelligence/real-time-chunking-kinetix/blob/9296f31d62d5bfeb5779dcb2f9bcf71ca37f448b/LICENSE)。本地从几何动作切到首次模型预测，缺少上一模型块的剩余动作。暂缓修改采样器，只借鉴连续性检查，不能据此把突变归因于推理延迟。

## 本地对照建议

从相同第 175 帧求解状态出发，保留右爪位置及双爪开度。左爪高度 `z` 和双爪三维间距 `d` 分别取接手前值、模型首步值，交叉成四组。同一水平朝向下，左爪相对右爪的水平半径为 `√(d² − (z − z右)²)`，距离统一用毫米。固定水平坐标直接抬升也会改变三维间距。若采用模型首步的水平朝向，双变量都取旧值时仍可能发生侧移，须与原位另比。记录实际达到的高度、间距、总位移和不可达情况。

按场景在相同间距下比较上抬，在相同高度下比较拉开，查看两种背景下效应是否改变。首帧下降的拉伸峰值若在后续帧重新出现，整改只延后了超限。保留原始接管与几何对照，冻结候选后再换独立场景，分别报告双持、逐帧超限和[全程严格结果](fold_quality.py#L39-L50)。几何辅助接管单列，不计自主折布成功。

# 双腕闭合时机与手持相机标定

洛杉矶 2026-12-27，检索窗口 2023-12-27 至 2026-12-27。从[上轮报告第 5 节的中央区域替换](../FOLD_LOOP.md)出发，检索 `HandUMI calibration`、`VLA stale observation counterfactual`、`wrist camera joint swap`。**前 36 段能追到采集时的双腕标定。** 这是独立于模型输出、可核对相机几何的证据。所查数据没有同步布面三维真值或逐帧夹持成功标签。

## 一　原始记录和版本

- [OpenArm π₀.₅ 模型卡，2026-11-02，Apache-2.0](https://huggingface.co/NONHUMAN-RESEARCH/handumi-openarm-562-640-pi05/blob/86abb66ab96051f67aaca41e235adf69c6bf5b93/README.md)列双腕 640×480、16 维状态和动作，训练来源覆盖 562 段。新抽录像也在训练来源内。[OpenArm 数据卡，2026-11-01](https://huggingface.co/datasets/murobotics/handumi-towel-openarm-562-640/blob/3e3ba6d1ab3b3490e4a9ced946374e84797d9860/README.md)保留原顺序，30 Hz 下 `action[t]` 对齐下一帧。每段少一行，共 201,397 − 562 = 200,835 行。关节由逆解生成，顶视 RGB 未作为模型输入。
- [OpenArm 元数据](https://huggingface.co/datasets/murobotics/handumi-towel-openarm-562-640/blob/3e3ba6d1ab3b3490e4a9ced946374e84797d9860/meta/info.json)指定的 [raw-562 原始字段，2026-10-19](https://huggingface.co/datasets/murobotics/handumi-towel-raw-562/blob/ece2ca011d2d59ae56f864cf91db8baeeaa847fd/meta/info.json)含每腕采样时间、序号、健康标志、编码器时间与开度。原始状态依次为左右控制器各 7 维桌面位姿和左右开度。两份 murobotics 数据标注 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，采集归属见[原始卡片](https://huggingface.co/datasets/murobotics/handumi-towel-raw-562)。按段号和段内帧号关联，不能按全局行号平移。
- [HandUMI v1，2026-11-17](https://arxiv.org/abs/2611.22146v1)与[作者 §4 表 2、§5 表 4](https://murobotics.ai/research/handumi)区分主机选样时差和物理延迟，实机成绩来自 PiPER。作者披露 31 段按接触高度事后修正约 +19 mm。将 `curation_324.removed_source_episode_indices` 从 0–323 剔除并重编号，源号 279–318 对应最终零基 236–266，需单列，不能再用这些接触高度独立校验桌面。

## 二　从原始会话复算夹持中心

合并版 `handumi.source_provenance[0]` 只列标定摘要。[上游 yellow-towel-279，2026-10-13](https://huggingface.co/datasets/NONHUMAN-RESEARCH/yellow-towel-279/blob/3c366b4f05e0574eecd2f2f6c9298cadaf24592d/meta/info.json) 的 `handumi.recording_sessions[0].spatial_session_calibration.spatial_calibration` 含实值。首会话覆盖源号 0–48，300 转 279 时此段仅删源号 3，324 转 270 首个删除号为 65，故最终 0–35 均可关联。会话和空间标定 SHA-256 全值与合并记录一致，前缀分别为 `32f17157`、`a09ed0a0`。三版 PICO 到工具中心的参数和摘要 `e728be9a…` 也相同。上游[卡片](https://huggingface.co/datasets/NONHUMAN-RESEARCH/yellow-towel-279/blob/3c366b4f05e0574eecd2f2f6c9298cadaf24592d/README.md)仅标 `other`，本记录只引用与复算，未分发其文件。

| 采集侧 | 鱼眼内参拟合 RMS，10 视角 | 手眼平移拟合 RMS，8 视角 | 推算 TCP 在相机系的位置，毫米 | 推算像素，320×240 |
|---|---:|---:|---|---|
| 左 | 0.254 px | 3.535 mm | (7.97, 2.59, 86.27) | (165.17, 118.19) |
| 右 | 0.244 px | 3.370 mm | (5.45, −0.48, 90.02) | (162.11, 123.31) |

按[构建清单](https://huggingface.co/datasets/murobotics/handumi-towel-openarm-562-640/blob/3e3ba6d1ab3b3490e4a9ced946374e84797d9860/meta/build_manifest.json)核对 HandUMI 2026-10-27 UTC 版的[手眼标定](https://github.com/murobotics-ai/handumi-sw/blob/55e1e6e1f2a490029dec2548d754a28bd7d2ba64/src/handumi/calibration/spatial.py#L399-L428)、[工具变换](https://github.com/murobotics-ai/handumi-sw/blob/55e1e6e1f2a490029dec2548d754a28bd7d2ba64/src/handumi/calibration/control_tcp.py#L350-L357)及[回放姿态适配](https://github.com/murobotics-ai/handumi-sw/blob/55e1e6e1f2a490029dec2548d754a28bd7d2ba64/src/handumi/scripts/replay/replay_in_sim.py#L977-L994)（[Apache-2.0](https://github.com/murobotics-ai/handumi-sw/blob/55e1e6e1f2a490029dec2548d754a28bd7d2ba64/LICENSE)）。用 `inverse(controller_from_camera) × controller_from_TCP` 的平移，按每腕矩阵和四项畸变代入 [OpenCV 4.13.0 鱼眼公式](https://docs.opencv.org/4.13.0/db/d58/group__calib3d__fisheye.html)（[2025-12-31](https://github.com/opencv/opencv/releases/tag/4.13.0)，[Apache-2.0](https://github.com/opencv/opencv/blob/4.13.0/LICENSE)），1280×960 像素坐标按 `(p+0.5)/4−0.5` 缩放。两点均在[原中央区域](fold_regions.py)内。拟合残差不代表实际接触误差。原始相机位姿用 `table_from_controller × controller_from_camera`。OpenArm 已应用 TCP 变换，且 `relative-start` 按每段首姿重定向，直接套用手持外参会漏掉姿态适配。

下列复算只读[上游 279 版的原始 JSON](https://huggingface.co/datasets/NONHUMAN-RESEARCH/yellow-towel-279/raw/3c366b4f05e0574eecd2f2f6c9298cadaf24592d/meta/info.json)，文件 SHA-256 为 `7a5cc55d07191d3ab2d1410c53e7520ea652626ae462805bf5c862d34ebb83ac`。在该文件所在目录执行。四元数顺序为 xyzw，旋转矩阵将相机系变到控制器系，故反变换用转置。两列 RMS 来自 `cameras[side].rms_px` 和 `controller_camera[side].metrics.translation_rms_mm`，分别衡量标定图像重投影和手眼拟合的一致性，未测布角与实际夹持点的偏差。

```python
import json, math
from pathlib import Path

h = json.loads(Path("info.json").read_text())["handumi"]
s = h["recording_sessions"][0]["spatial_session_calibration"]["spatial_calibration"]
for side in ("left", "right"):
    c = s["cameras"][side]
    m = s["controller_camera"][side]["controller_from_camera"]
    tip = h["controller_tcp_calibration"]["controller_to_gripper_tcp"][side]["position"]
    x, y, z, w = m["quaternion_xyzw"]
    a = 2 / (x*x + y*y + z*z + w*w)
    R = [[1-a*(y*y+z*z), a*(x*y-z*w), a*(x*z+y*w)],
         [a*(x*y+z*w), 1-a*(x*x+z*z), a*(y*z-x*w)],
         [a*(x*z-y*w), a*(y*z+x*w), 1-a*(x*x+y*y)]]
    d = [p-q for p, q in zip(tip, m["translation_m"])]
    X, Y, Z = [sum(u*v for u, v in zip(col, d)) for col in zip(*R)]
    r = math.hypot(X, Y)
    assert Z > 0 and r > 0 and c["resolution"] == [1280, 960] and c["model"] == "fisheye"
    t = math.atan2(r, Z)
    td = t * (1 + sum(k*t**(2*i+2) for i, k in enumerate(c["distortion"])))
    K = c["matrix"]
    uv = [K[i][i]*p*td/r + K[i][2] for i, p in enumerate((X, Y))]
    print(side, [1000*p for p in (X, Y, Z)], [(p+0.5)/4-0.5 for p in uv])
```

## 三　能区分什么

[DEFLECT v3，2026-10-20，图 4](https://arxiv.org/html/2605.19294v3)用同一采样噪声比较新旧观测。[Jung 与 Park，2026-08-12，图 7、表 III–IV](https://arxiv.org/html/2608.11769v1)分别干预腕图和起始关节。只借鉴配对思路。未见两文验证该检查点的真实腕图局部互换，未移用训练方法或代码。

建议沿用[既定时钟](fold_wrists.py)，固定状态、另一腕、指令和噪声，互换同段同手闭合前 32 帧与 13 帧的实录。整腕、仅中央、仅外围各与原图比较，分别记按时、提前和未闭合。19 帧约 0.63 秒，表示阶段错配，未来图仅用于离线诊断。整腕可排查拼接边界，追加同阶段异段对照可检查错配本身。即使两方向均有变化，手位、开度、遮挡与布形仍可能共同变化。按录像和手报告，不能把噪声重复计作新事件或推断闭环成功。

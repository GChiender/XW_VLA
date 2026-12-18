# OpenArm 的离线数据要求与 RTX 4090 选型

**2026-12-17 重启后单卡复核。** 原驱动 595.112.07 恢复正常，isaaclab 中已完成 [4090 推理与离线回放](VLA4090.md)。下文的 CUDA 初始化失败为重启前记录。

## 区分测量状态与动作指令

[只读反馈脚本](evidence/openarm_offline.py)和[合成用例](tests/test_openarm_offline.py)演示如何处理两条总线、每条八个通道的反馈。每行依次为主机接收完成后的相对秒数、状态、两项温度读数、速度原码、力矩原码、位置原码。只在 16 路共同覆盖的时间区间取样，每路选不晚于时刻的最新记录。独立文件的时钟原点不能直接拼接。原始反馈、设备配置和原始诊断日志未收录。

单靠电机反馈不能验证视觉滑落、动作执行或 VLA 训练。需要同一时钟下的图像、实际发出的命令、测量状态和任务边界。关节顺序、坐标系和各项单位都需要单独核对。对照 [DROID 记录结构](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/docs/the-droid-dataset.md#L48-L101) 与 [LeRobotDataset v3](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3)。[写入器](https://github.com/huggingface/lerobot/blob/97683c4d08f458efd27f6fa67425fddfed0ca6c3/src/lerobot/datasets/dataset_writer.py#L202-L227)会按帧号与 FPS 生成规则时间戳。这无法单独证明相机硬件同步。

## RTX 4090 候选

[官方 OpenPI 资源表](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/README.md#L22-L32)列出单卡推理大于 8 GB、LoRA 大于 22.5 GB、全量微调大于 70 GB，前两项示例卡为 4090。按这个量级，先考虑 [SmolVLA 450M](https://huggingface.co/blog/smolvla) 验证数据接口，再考虑 OpenPI 的 π₀、π₀-FAST 或 π₀.₅ 推理。LoRA 的显存余量有限，取决于实现和批量。原版 π₁ 的整模部署未验证。上述候选均需匹配指定机器人的观测、动作、归一化和任务训练数据。

上述选型依据公开的资源要求。本阶段新增了[推理延迟和显存实测](VLA4090.md)，真机成功率未测。

[公开示教回放和模型对比](OPENARM_REPLAY.md)

## RTX 4090 CUDA 初始化复测

2026-12-17，驱动 595.112.07 能识别 RTX 4090，但 PyTorch 2.7.0+cu128 和 2.11.0+cu130 均未通过 `torch.cuda.init()`。独立进程直接调用 `cuInit(0)` 返回 999，打开 `/dev/nvidia-uvm` 返回 `EIO`。内核先后记录 Xid 31 和 154，`nvidia-smi -q` 显示 `GPU Recovery Action` 为 `Reboot`。

[NVIDIA 恢复说明](https://docs.nvidia.com/deploy/nvidia-smi/index.html#gpu-recovery-action)要求在该状态下重启操作系统。本次未重启，矩阵乘法未执行。公开示教的推理结果仍来自 CPU。

在 Linux 上重启后，先检查目标卡的恢复状态是否为 `None`，再在各个安装了 CUDA 版 PyTorch 的环境中分别验证计算结果。

```bash
nvidia-smi -q | grep -E 'Product Name|GPU Recovery Action'
python - <<'PY'
import torch

torch.cuda.init()
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
x = torch.arange(256, dtype=torch.float32).reshape(16, 16)
gpu = x.to("cuda:0")
out = gpu @ gpu.T
torch.cuda.synchronize(0)
torch.testing.assert_close(out.cpu(), x @ x.T, rtol=0, atol=0)
print("16x16 matmul OK")
PY
```

核对输出的设备名。只有在目标卡上打印出 `16x16 matmul OK`，才表示这项基础计算通过。VLA 推理仍需单独测试。

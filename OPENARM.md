# OpenArm 的离线数据要求与 RTX 4090 选型

## 区分测量状态与动作指令

[只读反馈脚本](evidence/openarm_offline.py)和[合成用例](tests/test_openarm_offline.py)演示如何处理两条总线、每条八个通道的反馈。每行依次为主机接收完成后的相对秒数、状态、两项温度读数、速度原码、力矩原码、位置原码。只在 16 路共同覆盖的时间区间取样，每路选不晚于时刻的最新记录。独立文件的时钟原点不能直接拼接。原始反馈、设备配置和本机诊断未收录。

单靠电机反馈不能验证视觉滑落、动作执行或 VLA 训练。需要同一时钟下的图像、实际发出的命令、测量状态和任务边界。关节顺序、坐标系和各项单位都需要单独核对。对照 [DROID 记录结构](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/docs/the-droid-dataset.md#L48-L101) 与 [LeRobotDataset v3](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3)。[写入器](https://github.com/huggingface/lerobot/blob/97683c4d08f458efd27f6fa67425fddfed0ca6c3/src/lerobot/datasets/dataset_writer.py#L202-L227)会按帧号与 FPS 生成规则时间戳。这无法单独证明相机硬件同步。

## RTX 4090 候选

[官方 OpenPI 资源表](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/README.md#L22-L32)列出单卡推理大于 8 GB、LoRA 大于 22.5 GB、全量微调大于 70 GB，前两项示例卡为 4090。按这个量级，先考虑 [SmolVLA 450M](https://huggingface.co/blog/smolvla) 验证数据接口，再考虑 OpenPI 的 π₀、π₀-FAST 或 π₀.₅ 推理。LoRA 的显存余量有限，取决于实现和批量。原版 π₁ 的整模部署未验证。上述候选均需匹配指定机器人的观测、动作、归一化和任务训练数据。

这里只讨论资源要求，未测 4090 的吞吐、显存或真机成功率。

[公开示教回放和模型对比](OPENARM_REPLAY.md)

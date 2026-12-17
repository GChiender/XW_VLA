# π₁ 缩小版验证记录

2026-12-16 在 CPU 上运行。Python 3.11，PyTorch 2.7.0+cpu。训练好的主版本为 [GQA 第 3200 步](../../runs/gqa/model.pt)，SHA-256 为 `8cb98fe61ee28ffc9ef580a539a79492738087948ab31789518a8bc034bfa566`。

| 场景 | 输入与预期 | 结果 |
|---|---|---|
| 阶段切换 | 两条并行轨迹仅第一条完成阶段，第二次请求应保持第二条的运动方向 | 修复前两条都刷新。修复后仅第一条刷新 |
| 推理默认值 | 同观测同噪声，默认输出应匹配正式评估的 q=0.5 | 修复前为 0.8，修复后匹配 |
| 梯度与信息流 | 翻转未来视频、离散动作或候选动作，检查各自不可访问的分支。单独反传专家损失 | 遮蔽及反向隔离通过 |
| 其他单测 | VAE、分布投影、排序、滑窗、多相机、非法输入、权重重载 | 详见原始记录 |
| 合成闭环 | 每组 256 个场景，固定种子，最多 32 步，目标按序命中 | [评估 JSON](../../runs/gqa/evaluation.json) 中完整输入、q=0、图像清零分别完成 256、247、0 个 |

在项目目录执行以下命令。两个控制断言保留了[修复前](../../evidence/control_before.txt)和[修复后](../../evidence/control_after.txt)的原生输出。全套回归共执行 14 项，通过 14 项，失败、错误、跳过均为 0。原始运行记录 · 逐项结果

```bash
PY=python
OMP_NUM_THREADS=2 "$PY" -m unittest -v tests.test_control
OMP_NUM_THREADS=2 "$PY" -B -m unittest discover -v
"$PY" -m pi1.evaluate --seed 261216 --episodes 256 --q 0.5 --out /tmp/pi1-rebuild-check.json
diff -u runs/gqa/evaluation.json /tmp/pi1-rebuild-check.json
```

同机复测评估文件逐字节一致。没有进行原模型行为比对、真实录像回放、物理仿真、硬件接口联调或真机测试。

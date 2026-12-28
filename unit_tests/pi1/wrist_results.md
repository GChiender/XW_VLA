# 双腕时序验证留证

[原始约定](wrist_timing.md) · [阶段报告](../../WRIST_TIMING.md) · [数据与程序摘要](../../runs/wrist_timing/verified.sha256)

| 场景 | 阶段 | 通过/执行 | 断言失败 | 错误 | 跳过 | 退出码 | 原件 |
|---|---|---:|---:|---:|---:|---:|---|
| test_wrist_interventions | red | 0/1 | 1 | 0 | 0 | 1 | [日志](../../runs/wrist_timing/tests/20261228T015933353646Z-2e75268b06b446a696574ccebd2808a1/stderr.txt) · [调用](../../runs/wrist_timing/tests/20261228T015933353646Z-2e75268b06b446a696574ccebd2808a1/run.json) |
| test_wrist_interventions | green | 1/1 | 0 | 0 | 0 | 0 | [日志](../../runs/wrist_timing/tests/20261228T015946836196Z-d9b0d2faef5641eab8055359b331d4bf/stderr.txt) · [调用](../../runs/wrist_timing/tests/20261228T015946836196Z-d9b0d2faef5641eab8055359b331d4bf/run.json) |
| test_first_event | red | 0/1 | 1 | 0 | 0 | 1 | [日志](../../runs/wrist_timing/tests/20261228T020141365566Z-88ee2213cedf448590ab7b5785acfc1d/stderr.txt) · [调用](../../runs/wrist_timing/tests/20261228T020141365566Z-88ee2213cedf448590ab7b5785acfc1d/run.json) |
| test_first_event | green | 1/1 | 0 | 0 | 0 | 0 | [日志](../../runs/wrist_timing/tests/20261228T020148700040Z-1d14ec8ad3b64f33a6f6dceaea8bc869/stderr.txt) · [调用](../../runs/wrist_timing/tests/20261228T020148700040Z-1d14ec8ad3b64f33a6f6dceaea8bc869/run.json) |
| test_paired_counts_by_episode_and_draw | regression | 1/1 | 0 | 0 | 0 | 0 | [日志](../../runs/wrist_timing/tests/20261228T020935392903Z-9e676d84f61d4f95afdbc7d0abf460e6/stderr.txt) · [调用](../../runs/wrist_timing/tests/20261228T020935392903Z-9e676d84f61d4f95afdbc7d0abf460e6/run.json) |
| discover | regression | 281/281 | 0 | 0 | 0 | 0 | [日志](../../runs/wrist_timing/tests/20261228T021350093620Z-91fe4e21c61e4cc888b446f2b1e004ac/stderr.txt) · [调用](../../runs/wrist_timing/tests/20261228T021350093620Z-91fe4e21c61e4cc888b446f2b1e004ac/run.json) |

WT1 首次只生成 4 组，期望为 12 组。WT2 初次用零基下标，首次达阈值比 t+1 约定少 1。两个失败分别单独记录，修正后原断言通过。独立审查后补了三段四次的计分回归，首次即通过。它单独检验配对得失、按段净变化、未达到与第 26 步首次达到的区别。单测与公开录像的离线推理分开统计，未进行真机测试。

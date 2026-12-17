# 用 REA 核对公开模型结构

[π₁ 论文第 4 页](https://www.pi.website/download/pi1.pdf#page=4)说明语言主干从纯文本 Qwen3 8B 初始化。可以查验公开的同系列语言模型和前代机器人模型，分别验证注意力投影与动作投影的接口。没有拿到 π₁ 的检查点，无法据此确定其最终权重、初始化提交或专家尺寸。

## 1. 公开语言模型的张量声明

对照对象是 [Qwen/Qwen3-8B 固定版本](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)。用 HTTP Range 获取 5 个 safetensors 分片的文件头，共 46,056 字节。REA 会依据文件长度检查偏移范围，因此脚本将每个原始文件头写入临时稀疏文件，用服务器返回的总长度设置逻辑大小。数据区留空。执行 `rea inspect-model-artifact --hash header`，逐片核对读取字节数和文件头 SHA-256，再独立解析原始 JSON，与 REA 返回的每个名称、形状、类型交叉核对。

- 共有 399 个 BF16 张量，声明元素总数为 8,190,735,360。只验证了结构声明，没有验证权重内容。
- 逐层核对 [config.json](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json) 和实际声明，36 层的 Q 投影均为 `[4096,4096]`，K、V 投影均为 `[1024,4096]`。每头宽 128，32 个查询头共享 8 个键值头，即每组 4 个查询头。
- 若后续接入这个公开主干，逐层复用缓存时应按 8 个键值头处理。缩小版可以自定义头数，不能直接加载该权重。

## 2. 前代动作专家的投影

[OpenPI](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479) 公布了 [π₀.₅ 基础模型 Orbax 目录元数据](https://storage.googleapis.com/openpi-assets/checkpoints/pi05_base/params/_METADATA?generation=1757354310086139)。REA 7.2.0 的模型读取器对这一格式返回 `unsupported_target`。改用 `inspect-file-strings` 核对 21,402 字节文件的 SHA-256，再由 Python 解析原始 JSON 的 51 条数组记录，避免字符串预览截断。

`action_in_proj` 的写入形状为 `[32,1024]`，`action_out_proj` 为 `[1024,32]`，两层时间投影均为 `[1024,1024]`。与 [OpenPI 的投影定义](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L92-L100) 和[复用前缀 KV 的采样代码](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L237-L269)一致。这里的 32 表示前代模型的动作通道宽度，无法推出 π₁ 的动作维度、机器人自由度或时间步数。

## 复核

在本目录下运行。实测环境为 Linux、Node.js 24.22.1、Python 3.14 和 REA 7.2.0。需要联网及支持稀疏文件的文件系统。下方命令让 npm 临时提供 REA，不会全局安装。输出应与 [observed.json](observed.json) 完全一致，故 `diff` 正常时不输出内容。

```bash
set -o pipefail
npm exec --yes --ignore-scripts --omit=optional --package=rea-agents@7.2.0 -- python3 inspect_public.py | diff -u observed.json -
```

[核验脚本](inspect_public.py) 只用 Python 标准库及 REA，模型训练和离线推理无需安装 REA。若本机已安装指定版本，可直接运行 `python3 inspect_public.py --rea /path/to/rea`。每个分片记录的哈希只覆盖前 8 字节长度字段和完整 JSON 文件头。

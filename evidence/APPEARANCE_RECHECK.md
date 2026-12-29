# 闭环全条件复跑和逐数组比较

> 本页记录原实验的命令和目录约定。请使用自己的 Python 环境和空输出目录。历史校验清单、逐帧页面、运行计划与原始数据未附带。首次生成请先配置环境，跳过依赖历史档案的比较命令。仅运行单元测试可直接参考[项目首页](../README.md)。

[主报告](../WRIST_APPEARANCE.md) · [首轮与预设复跑](APPEARANCE_RUN.md) · 第二次计算的来源 · 逐数组清单

这一步补齐首轮未独立推理的条件。它不挑选超参数，不增加试次分母。136 批含 124 批策略、8 批纯几何和 4 批保持。预设已经重做的 20 批直接复用第二次的结果。其余 116 批由原入口从头算，包含 104 批实际策略调用和 12 批对照。所有模型调用都检查完整 50 步。动作块数按「一行一次查询」计，首轮应为 16 × (56 × 26 + 32 × 26 + 4 × (22 + 3 × 20 + 2 × 20 + 3 × 15)) = 47,296。预设重复的份额为 16 × (8 × 26 + 4 × 26 + 4 × (20 + 15)) = 7,232。

## 建立新目录

在项目根按[复核命令](APPEARANCE_RUN.md)设好 Bash 环境和分层渲染模块，使用含前述所有试次、预设复跑及核验的输出目录 `A`。以下命令针对本轮固定分母，要求没有额外通过严格筛查的待复跑批次。已有复核目录时直接看最后一步。只拷贝输入、计划、上游核验和真正的第二次计算记录。主实验轨迹不作复制源。

```bash
V=$A/recheck
mkdir "$V"
mkdir -p "$V/regions/original"
cp "$A"/{plan,native-plan,handover-plan,geometry,mount,native}.json "$V/"
cp "$A/regions/original/report.json" "$V/regions/original/"
cp -R "$A/repeat" "$V/loop"
cp -R "$A/native-repeat" "$V/native"
cp -R "$A/handover-repeat" "$V/handover"
"$I" -B - "$A" "$V" <<'PY'
import sys, json, hashlib
from pathlib import Path
src, dst = map(Path, sys.argv[1:])
assert dst.resolve() != src.resolve()
mapping = {"loop":"repeat", "native":"native-repeat", "handover":"handover-repeat"}
records = {}
for phase, second in mapping.items():
    refs = {f.parent.relative_to(src / second) for f in (src / second).glob("*/*/report.json")}
    assert refs == {f.parent.relative_to(dst / phase) for f in (dst / phase).glob("*/*/report.json")}
    for sub in sorted(refs):
        key = str(Path(phase)/sub)
        before = src / key / "trace.npz"
        backup = src / second / sub / "trace.npz"
        staged = dst / key / "trace.npz"
        assert not before.samefile(backup) and not before.samefile(staged)
        assert staged.read_bytes() == backup.read_bytes()
        records[key] = dict(source=str(Path(second)/sub), sha256=hashlib.sha256(staged.read_bytes()).hexdigest())
assert len(records) == 20
with (dst / "preexisting.json").open("x") as f:
    json.dump(records, f, indent=2, allow_nan=False)
    f.write("\n")
print("previously repeated batches",len(records))
PY
```

## 补齐缺少的计算

`loop`、`native` 和 `handover` 只对缺失的组启动新计算，已有组仍检查版本和数据。未结束的批次以 `.partial` 结尾，先查文件与日志。同一个目录可接着跑。本轮的 `native.json` 来自首轮审计，仅作为交接准入凭证。用于几何前段的第二次计算必须重新得到这个凭证指定的相同轨迹摘要。

```bash
V=$A/recheck
sha256sum --quiet -c "$A"/{handover,continuation,contact,loop,camera,regions,regions-raw}.sha256
"$I" -B -m evidence.appearance_loop "$ROOT" "$V" --stage loop 2>&1 | tee -a "$V/loop.log"
"$I" -B -m evidence.appearance_native "$ROOT" "$V" --stage run 2>&1 | tee -a "$V/native.log"
"$I" -B -m evidence.appearance_handover "$ROOT" "$V" --stage run 2>&1 | tee -a "$V/handover.log"
sha256sum --quiet -c "$A"/{handover,continuation,contact,loop,camera,regions,regions-raw}.sha256
```

## 从两组独立轨迹重算

检查报告的逐行计分、输入配置和各数组的字段、形状、类型与字节。只排除时间、分配峰值。归档压缩后的 SHA-256 可能因时间及显存记录而异。若有任一数组不同，停止并保留两份原始轨迹。人工抽查时按 `cases` 的相对路径查 `A` 与 `A/recheck` 下的 `report.json` 和 `trace.npz`。

```bash
"$I" -B - "$A" <<'PY'
from pathlib import Path
import sys,json
from collections import Counter
from evidence.fold_quality import load
from evidence.fold_optics import compare_trace
from evidence.appearance_offline import write_json
from evidence.fold_wrists import digest

source=Path(sys.argv[1])
dest=source/"recheck"
prev=json.loads((dest/"preexisting.json").read_text())
all_cases={}
count=Counter()
for phase, proof, n in (("loop","loop-audit",60),("native","native",36),("handover","handover",40)):
    info=json.loads((source/(proof+".json")).read_text())
    info=info.get("checks",info)
    expected={k for k in info if k.startswith(phase+"/")}
    assert len(expected)==n
    for root in (source,dest):
        assert expected=={str(f.parent.relative_to(root)) for f in (root/phase).glob("*/*/report.json")}
        assert not list((root/phase).glob("*/*.partial"))
    for k in sorted(expected):
        a,ra=load(source/k)
        b,rb=load(dest/k)
        assert not (source/k/"trace.npz").samefile(dest/k/"trace.npz")
        assert info[k]["sha256"]==ra["sha256"]
        if k in prev:
            assert rb["sha256"]==prev[k]["sha256"]
        assert ra["rows"]==rb["rows"]
        unscored={"seconds","simulation_peak_bytes","sim_peak_bytes"}
        assert {x:y for x,y in ra["config"].items() if x not in unscored}=={
            x:y for x,y in rb["config"].items() if x not in unscored}
        compare_trace(a,b)
        assert a["state"].shape==(16,681,16)
        arrays={field:digest(v) for field,v in a.items() if field not in ("ms","peak_bytes")}
        control="clock" if ".clock." in k else "hold" if k.endswith(".hold") else "policy"
        queries=int(a["sample"].shape[0]*a["sample"].shape[1]) if control=="policy" else 0
        if control=="policy":
            assert a["sample"].shape[-2:]==(50,16)
        count["batches"]+=1
        count["rows"]+=len(ra["rows"])
        count[control]+=16
        count["queries"]+=queries
        count["prior_queries" if k in prev else "extra_queries"]+=queries
        all_cases[k]=dict(first=ra["sha256"],second=rb["sha256"],prior=k in prev,
                          control=control,queries=queries,arrays=arrays)
assert prev.keys() <= all_cases.keys()
assert dict(count)==dict(batches=136,rows=2176,clock=128,hold=64,policy=1984,
                        queries=47296,prior_queries=7232,extra_queries=40064)
write_json(source/"closed-copies.json",dict(counts=dict(count),cases=all_cases))
print(dict(count))
PY
```

# 已握住时的拉伸和穿桌

先按[释放时序](WRIST_RELEASE.md)完成时钟核对。

事后核对 384 条双持交接轨迹的首次越界时刻。把两个方向的相邻网格边长分别除以原长，减一后逐帧取最大值。独立用双精度从网格重算，要求是否超过 15% 与原评分相同。穿桌以未经支撑面投影的两侧指尖最低值是否低于 −2 毫米计算。这是离散网格的边长变化与几何穿透量，不能据此推断实际拉力、损坏或碰撞力。逐条拉伸与释放

```bash
"$I" -B - "$A" <<'PY'
import json,sys
from pathlib import Path
import numpy as np
from evidence.fold_quality import load
from evidence.appearance_offline import write_json
p=Path(sys.argv[1])
audit=json.loads((p/"handover.json").read_text())
timeline=json.loads((p/"release-timing.json").read_text())["rows"]
out={}
for size in ("vary","large"):
    for stage in ("carry","release"):
        for mode in ("live","flat","blank","hold"):
            k=size+"."+stage+"."+mode
            if k not in audit["rows"]:
                continue
            cells=[]
            for g in ("O","P"):
                path="handover/"+g+"/"+k
                t,r=load(p/path)
                assert audit["checks"][path]["sha256"]==r["sha256"]
                c=r["config"]
                cut=c["at"]
                for i, mesh in enumerate(t["mesh"]):
                    score=audit["rows"][k][len(cells)]
                    ref=timeline[k][len(cells)]
                    assert (ref["group"],ref["index"],score["group"],score["index"])==(g,i,g,i)
                    extension=np.zeros(len(mesh))
                    for axis,name in ((1,"length"),(2,"width")):
                        edges=np.diff(mesh.astype(np.float64),axis=axis)
                        ratio=np.linalg.norm(edges,axis=-1).max(axis=(1,2))
                        extension=np.maximum(extension,ratio*(mesh.shape[axis]-1)/c["scene"][name]-1)
                    violation=extension>0.15
                    assert (score["max_stretch"]>0.15)==bool(violation.any())
                    tip_mm=t["tip"][i,:,:,2].min(axis=-1)*1000
                    assert (score["worst_below_mm"]>2)==bool((tip_mm < -2).any())
                    free=ref["free"]
                    first=int(np.argmax(violation)) if violation.any() else None
                    below=int(np.argmax(tip_mm < -2)) if (tip_mm < -2).any() else None
                    cells.append(dict(group=g,index=i,cut=cut,free=free,first_stretch=first,
                        first_below=below,stretch_peak=int(np.argmax(extension)),
                        max_stretch=float(extension.max()),max_before=float(extension[:cut+1].max()),
                        stretched_at_grip=bool(first is not None and t["held"][i,first].any()),
                        stretch_by_release=first is not None and free is not None and first<=free,
                        below_by_release=below is not None and free is not None and below<=free,
                        zero_release=free is None,screen=score["screen"]))
            assert len(cells)==32
            out[k]=cells
assert len(out)==12
for key,cells in out.items():
    summary=[sum(b[x] for b in cells) for x in ("stretched_at_grip","stretch_by_release","below_by_release")]
    print(key,"N",len(cells),"peak to cut",round(max(x["max_before"] for x in cells),4),
        "first stretch while attached, by release, deep penetration by release", *summary)
write_json(p/"release-load.json",out)
PY
```

## 第一个指令的手端位移

在交接前验证两路手端位置逐帧相同。取左右手中较大的原始手端位移，再对 32 行求中位数。检查最初两步原始爪宽与实际下发一致，另存限幅后的执行开度和第二步握持。这里比较的是仿真一步的位移。不能从仿真时钟推断实机速度。逐条记录

```bash
"$I" -B - "$A" <<'PY'
from pathlib import Path
import sys,json,numpy as np
from evidence.fold_quality import load
from evidence.appearance_offline import write_json
p=Path(sys.argv[1])
audit=json.loads((p/"handover.json").read_text())
data=json.loads((p/"release-load.json").read_text())
out={}
for key in data:
    size,stage,mode=key.split(".")
    cells=[]
    for g in "OP":
        path=f"handover/{g}/{key}"
        t,rec=load(p/path)
        geom,ref=load(p/"native"/g/(size+".clock.240.live"))
        assert rec['sha256']==audit["checks"][path]["sha256"]
        assert ref['sha256']==rec["config"]["clock_sha256"]
        at=rec["config"]["at"]
        assert np.array_equal(t["tip"][:,:at+1],geom["tip"][:,:at+1])
        for i in range(16):
            row=data[key][len(cells)]
            assert (row["group"],row["index"],row["cut"])==(g,i,at)
            def distances(a):
                x=a["tip"][i,at:at+2].astype(np.float64)
                return (np.linalg.norm(x[1]-x[0],axis=1)*1000).tolist()
            x,y=distances(t),distances(geom)
            delta=t["command"][i,at+1,:]-t["state"][i,at,:]
            cmd=t["command"][i,at+1:at+3][:,[7,15]]*1000
            if mode!="hold":
                assert np.array_equal(cmd,t["sample"][i,0,:2][:,[7,15]]*1000)
            cells.append(dict(group=g,index=i,at=at,raw_width_mm=cmd.tolist(),
                applied_width_mm=(t["state"][i,at+1:at+3][:,[7,15]]*1000).tolist(),
                max_command_delta_rad=float(np.abs(delta.reshape(2,8)[:,:7]).max()),
                step_mm=x,geometry_step_mm=y,still_held_two=t["held"][i,at+2].tolist(),
                range_limited=bool(t["range"][i,at+1]),slew_limited=bool(t["slew"][i,at+1]),
                stretch_first=row["first_stretch"]==at+1,below_first=row["first_below"]==at+1))
    assert len(cells)==32
    out[key]=cells
    if mode=="live":
        print(key, "N",len(cells),"median(max hand) mm",
            *[round(np.median([max(r[k]) for r in cells]),3) for k in ("step_mm","geometry_step_mm")],
            "range, slew, stretch, below", *[sum(r[k] for r in cells) for k in
                ("range_limited","slew_limited","stretch_first","below_first")],
            "both held step 2",sum(all(r["still_held_two"]) for r in cells))
write_json(p/"handover-step.json",out)
PY
```

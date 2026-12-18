from pathlib import Path
import json,re
b=Path("runs/fold_loop")
R=lambda p:json.loads((b/(p+'.json')).read_text())
doc=Path('FOLD_LOOP.md').read_text()
tables=[]
for x in doc.split('\n\n'):
 if x.startswith('|'):
  arr=[[v.strip() for v in y.split('|')[1:-1]] for y in x.splitlines()]
  assert len({len(r) for r in arr})==1
  tables.append(arr[2:])
mismatch=[]
def compare(row,want):
 if row[1:]!=want:mismatch.append((row,want))
for name,row in zip(("normal","black","empty_prompt","swap","hold"),tables[0],strict=True):
 truth=R("replay/report")["metrics"][name]
 compare(row,[f"{truth[k]['tip_mm']['mean']:.2f}" for k in ["1","15","25","50"]])
for key,row in zip([0,1,4,5,6,7,8,9],tables[1],strict=True):
 res=list(R("summary")["rollup"].values())[key]
 compare(row,[str(res[q]) for q in ["both","released","strict"]]+[f"{res['pair_mm']['mean']:.2f}"])
for res,row in zip(list(R("transfer-summary")["rollup"].values())[:7],tables[2],strict=True):
 compare(row,[str(res[q]) for q in ["both","released","screen","strict"]]+[f"{res['pair_mm']['mean']:.2f}"])
for mode,row in zip(('skip','observe','always','select'),tables[3],strict=True):
 vals=[]
 for j,fault in enumerate(("none","left","right")):
  a=R('recovery-summary')['rollup'][f"large.{mode}.{fault}"]
  vals.append(f"{a['strict']} / {a['unnecessary_releases']}")
 compare(row,vals)
for r,vals in zip(tables[4],R("fixed-summary")["results"]["fresh"].values(),strict=True):
 a=vals['rollup']['learned']; n=a['misses_seen']
 compare(r,[f"{vals['rollup'][src]['pair_mm']['mean']:.2f}" for src in ("learned","fixed")]+[f"{a['restored']}/{n}" if n else '无故障'])
for r,(fi,key) in zip(tables[5],[('wrists','recorded'),('wrists','render_target'),('wrists','render_other'),('wrists','render_both'),('regions','render_centre'),('regions','render_surround')],strict=True):
 v=R(fi+'/report')["summary"]
 compare(r,[str(v[s][key.replace('target',s).replace('other',{'left':'right','right':'left'}[s])]['within']) for s in ('left','right')])
for r,(label,v) in zip(tables[6],R("cadence/summary")["rollup"].items(),strict=True):
 compare(r,[label.split('.')[-1]]+[f"{v['left'+k]} / {v['right'+k]}" for k in ['_ever_open','_closures','_closures_scenes','']])
g=R('grid')['studies']
for r,k in zip(tables[7],list(g)[:6],strict=True):
 pair=[g[k],g[k.replace("learned","fixed")]]
 z=pair[0]; assert str(z["n"])==r[0]
 compare(r,[str(z['weight']) if z['weight'] else "0"," / ".join(f"{v['summary']['peak_mm']['mean']:.2f}" for v in pair)," / ".join(f"{v['summary']['support_fraction']['mean']:.0%}" for v in pair)," / ".join(str(sum(row['end_speed_mm_s']>1 for row in v['rows'])) for v in pair)])
control=list(R("verification")['stages'].values())+[dict(rollouts=64,exact_queries=R('optics-repeat/summary')['online_queries']),dict(rollouts=R('cadence/summary')['n'],exact_queries=R('cadence/summary')['queries'])]
for r,g in zip(tables[8],control,strict=True):
 compare(r[:1]+r[2:],[f"{g['rollouts']:,}",f"{g['exact_queries']:,}"])
print("tables",len(tables),"rows",sum(map(len,tables)),"mismatches",mismatch)
assert not mismatch

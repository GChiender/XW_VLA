"""Run from an extracted XW_VLA-fold-loop directory via python -B - CACHE NEW_OUTPUT < this_file."""
from pathlib import Path
import torch, json, sys
from evidence.fold_data import episodes, source
from evidence.fold_policy import Client
from evidence.fold_fixed import inspect, plan, Fixed
from evidence.fold_quality import load, quality
from evidence.fold_optics import compare_trace
from evidence.fold_recover import run
from evidence.fold_audit import check, verify
from evidence.fold_wrists import digest
from evidence.fold_extension import trial
from evidence.fold_transfer import check_config, first_observation, check_match

cache,out=map(Path,sys.argv[1:])
base=Path("runs/fold_loop")
out.mkdir(parents=True,exist_ok=False)
check('4090' in torch.cuda.get_device_name(),'wrong device')
torch.backends.cuda.matmul.allow_tf32=False
initial=episodes(source(cache,'data'))[0][0][0]
first={}
receipts={}
def certify(g, phase, case):
    key=phase+'/'+g["name"]+'/'+case
    old,b=load(base/key)
    current,r=load(out/key)
    compare_trace(old,current)
    check(b['rows']==r['rows'],'outcomes differ '+key)
    def cfg(x):
        return {k:v for k,v in x['config'].items() if k not in ('seconds','simulation_peak_bytes')}
    check(cfg(b)==cfg(r),'different configuration '+key)
    proof=verify(out/key,replay=True)
    if phase=='validate':
        _,model=check_config(r['config'],g,case)
        data=quality(current,r)
    else:
        model=phase=='learned'
        data=inspect(current,r,g,case,not model)
        proof.update(restored=sum(x['restored'] for x in data),
                     unnecessary_releases=sum(x['unnecessary_releases'] for x in data))
    obs=first_observation(current)
    name=g['name']
    check_match(first.setdefault(name,obs),obs,False)
    if model:
        check_match(first.setdefault(name+'_model',obs),obs,True)
    proof.update(archived_sha256=b['sha256'],action_sha256=digest(current['sample']),
                 mesh_sha256=digest(current['mesh']),paired_start=True,
                 queries=g['batch']*g['cycles'] if model else 0,
                 same_fields=sorted(set(current)-{'ms','peak_bytes'}),
                 both=sum(int(x["both"]) for x in data),
                 strict=sum(int(x["strict"]) for x in data),
                 pair_mm=sum(x['pair_mm'] for x in data)/len(data),
                 end_height_mm=sum(x['end_height_mm'] for x in data)/len(data))
    receipts[key]=proof
    with (out/key/'check.json').open('x') as fh:
        json.dump(proof,fh,allow_nan=False,indent=2)
    print('MATCH',key, proof['strict'],proof.get('restored'),proof['queries'],flush=True)

groups=json.loads((base/'validate.json').read_text())
check([g['name'] for g in groups]==['C','D'],'groups')
with Client(cache) as worker:
    for g in groups:
        shift=str(g['shift'])
        cases=['large.pi05.base.live.live.0','large.servo.branch.live.live.0',
               'large.clock.branch.live.live.0','large.servo.branch.live.live.'+shift,
               'large.servo.branch.live.frozen.'+shift]
        for case in cases:
            check(case in g['cases'],'missing')
            trial(initial,worker,g,case,out/'validate'/g['name']/case)
            certify(g,'validate',case)
    for g in plan(base)[2:]:
        case='large.select.both'
        run(initial,worker,g,case,out/'learned'/g['name']/case)
        certify(g,'learned',case)
for g in plan(base)[2:]:
    case='large.select.both'
    run(initial,Fixed(initial.numpy()),g,case,out/'fixed'/g['name']/case)
    certify(g,'fixed',case)
check(len(receipts)==14,'incomplete')
with (out/'replication.json').open('x') as fh:
    json.dump(receipts,fh,indent=2,allow_nan=False)
print('TOTAL',sum(z['n'] for z in receipts.values()),sum(z['queries'] for z in receipts.values()))

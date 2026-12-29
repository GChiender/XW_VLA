"""Follow both predicted arm paths after the fixed-right phase, in simulation."""
import torch
from pi1.fold_arm import FoldArm
from pi1.fold_env import jaw_from_tip
from .bridge import _towards, _path


@torch.no_grad()
def follow(q, raw, anchor, active):
    """active is the persistent closure history, computed from openings only."""
    if (raw.shape!=(len(q),25,16) or q.shape!=(len(q),16) or anchor.shape!=q.shape
            or active.shape!=(len(q),) or active.dtype!=torch.bool
            or not torch.isfinite(raw).all() or not torch.isfinite(anchor).all()):
        raise ValueError("bad follow input")
    arm=FoldArm()
    initial=jaw_from_tip(arm.forward(anchor)[0])
    span=(initial[:,0]-initial[:,1]).norm(dim=1,keepdim=True)
    prev=jaw_from_tip(arm.forward(q)[0])
    requested=_path(arm,q,raw)
    # Width execution is independent of seven-axis IK. A 20 mm per-frame
    # cap cannot delay crossing the 12 mm opening threshold from below.
    opened=(raw[:,:,[7,15]]>=.012).any(dim=-1)
    active=active & (q[:,[7,15]]<.012).all(1)
    paired=active[:,None] & (opened.long().cumsum(1)==0)
    mid=requested.mean(2,keepdim=True)
    clipped=_towards(mid,requested,span[:,None,None]/2)
    target=torch.where(paired[:,:,None,None],clipped,requested)
    goals=[]
    for dest in target.unbind(1):
        delta=dest-prev
        largest=delta.norm(dim=-1).amax(dim=-1)
        scale=(.002/largest.clamp_min(1e-9)).clamp_max(1)
        prev=prev+delta*scale[:,None,None]
        goals.append(prev)
    goal=torch.stack(goals,dim=1)
    cmd=arm.inverse(q[:,None].expand_as(raw),goal)
    cmd[:,:,[7,15]]=raw[:,:,[7,15]]
    actual=_path(arm,q,cmd)
    err=(actual-goal).norm(dim=-1)
    if not torch.isfinite(err).all() or (err>.002).any():
        raise ValueError(f"unreachable follow goal: {float(err.max())} m")
    return cmd,paired[:,-1],err

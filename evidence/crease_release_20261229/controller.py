"""Optional simulation only. All distances use metres, including both width channels."""
import math
import torch
import numpy as np
from pi1.fold_arm import FoldArm
from pi1.fold_env import jaw_from_tip
from pi1.fold_reach import ShoulderArm
from pi1.fold_servo import reachable
from evidence.takeover_20261229.bridge import _path

WIDTH=[7,15]
CELL=math.hypot(340,220)/12


def check(condition, message):
    if not condition:
        raise ValueError(message)


DELAYS = {"pause":(250,75,75), "left":(325,50,0), "right":(325,0,50)}


def time_map(name):
    t=np.arange(681)
    if name=="normal":
        return t,t
    f,left,right=DELAYS[name]
    return tuple(np.where(t<=f,t,np.maximum(f,t-d)) for d in (left,right))


def pose_ready(corners,q):
    near,far=corners.unbind(1)
    origin=corners.mean((1,2))
    direction=(far-near).mean(1)
    tip=FoldArm().forward(q)[0]
    goal=reachable(torch.nn.functional.pad(far,(0,1),value=.005))
    beyond=((tip[:,:,:2]-origin[:,None])*direction[:,None]).sum(-1)>0
    planar=(tip[:,:,:2]-far).norm(dim=2)
    residual=(tip-goal).norm(dim=2)
    return beyond & (planar<=CELL*.001) & (residual<=.002), residual


def nominal(corners,theta):
    near,far=corners.unbind(1)
    side=(far-near)[:,None]
    angle=theta[None]*math.pi/150
    w=(1-angle.cos())*.5
    xy=near[:,None]+side*w[...,None]
    z=.002+.003*w+.36*side.norm(dim=-1)*angle.sin()
    return reachable(torch.cat([xy,z[...,None]],dim=-1))


def wrist_arc(q,corners):
    # At the branch point the right wrist has done 25 motion steps, the left zero.
    arm=ShoulderArm()
    arm.anchor=q
    arm.carrying=torch.ones(len(q),dtype=torch.bool,device=q.device)
    tick=torch.arange(176,351,dtype=q.dtype,device=q.device)
    pair=torch.where(tick>200,25+(tick-200)*5/6,tick-175)
    theta=torch.stack([pair,pair.clamp_min(25)],-1)
    t0=q.new_tensor([[0,25]])
    error=arm.forward(q)[0]-nominal(corners,t0)[:,0]
    taper=((150-theta)/(150-t0))[None,:,:,None]
    target=nominal(corners,theta)+error[:,None]*taper
    u=arm.inverse(q[:,None].expand(-1,175,-1),target)
    u[:,:25,8:]=q[:,None,8:]
    u[:,:,WIDTH]=0
    return u,arm.target


def retime(q,corners,name):
    src,expected=wrist_arc(q,corners)
    u=src[:,-1:].expand(-1,475,-1).clone()
    goal=expected[:,-1:].expand(-1,475,-1,-1).clone()
    for j,idx in enumerate(time_map(name)):
        ix=torch.from_numpy(np.clip(idx[176:651]-176,0,174)).to(q.device)
        u[:,:,8*j:8*j+8]=src[:,ix,8*j:8*j+8]
        goal[:,:,j]=expected[:,ix,j]
    return u,goal


def rate_limited(q,raw):
    # After release, only the direction suggested by the two 7-axis commands is delegated.
    arm=FoldArm()
    proposal=raw.clone()
    proposal[:,:,WIDTH]=.030
    proposed=_path(arm,q,proposal)
    start=jaw_from_tip(arm.forward(q)[0])
    prev=start
    goals=[]
    for request in proposed.unbind(1):
        delta=request-prev
        scale=(.00199/delta.norm(dim=-1).amax(-1).clamp_min(1e-9)).clamp_max(1.0)
        prev=prev+delta*scale[:,None,None]
        goals.append(prev)
    goals=torch.stack(goals,1)
    u=arm.inverse(q[:,None].expand_as(proposal),goals)
    u[:,:,WIDTH]=.030
    return u,goals


class Timeline:
    def __init__(self,q,corners,name,mode):
        check(mode in ("timer","pose"),"unknown release policy")
        self.corners=corners
        self.mode=mode
        self.plan,self.target=retime(q,corners,name)
        self.given=torch.zeros(len(q),dtype=torch.bool,device=q.device)
        self.active=self.given.clone()
        self.seen=self.given[:,None].repeat(1,2)
        self.arm=FoldArm()

    def next(self,k,q,raw):
        check(raw.shape==(16,25,16) and torch.isfinite(raw).all(),"model block")
        f=175+25*k
        ready,rd=pose_ready(self.corners,q)
        self.given=self.given|(ready.all(-1) if self.mode=="pose" else torch.full_like(self.given,f>=350))
        self.active=self.active|(self.seen.all(1)&(q[:,WIDTH]>=.012).all(1)&ready.all(1))
        request=(raw[:,:,WIDTH]>=.012)&self.given[:,None,None]
        fired=(request.long().cumsum(1)>0)|self.seen[:,None]
        self.seen=fired[:,-1]
        u=self.plan[:,k*25:k*25+25].clone()
        goal=self.target[:,k*25:k*25+25].clone()
        u[:,:,WIDTH]=.030*fired.all(-1,keepdim=True).to(q.dtype)
        if self.active.any():
            adapted,desired=rate_limited(q,raw)
            u=torch.where(self.active[:,None,None],adapted,u)
            goal=torch.where(self.active[:,None,None,None],desired,goal)
        path=_path(self.arm,q,u)
        pos=jaw_from_tip(self.arm.forward(q)[0])
        err=(path-goal).norm(dim=-1)
        steps=torch.diff(torch.cat([pos[:,None],path],1),dim=1).norm(dim=-1)
        bad=(steps.amax((1,2))>.002)|(err.amax((1,2))>.002)
        check(torch.isfinite(err).all(),"computed motion")
        if bad.any():
            u[bad]=q[bad,None,:]
        return u,dict(grant=self.given,ready=ready,distance=rd,seen=self.seen,delegated=self.active,
                      rejected=bad,target_error=err,planned_step=steps)


FACTORS=(1.,.95,.90,.75,.50,.25)


def local_steps(q,proposal,target,mask):
    arm=FoldArm()
    out=proposal.clone()
    factors=torch.ones(q.size(0),25,dtype=q.dtype,device=q.device)
    pending=mask.clone()
    for j in range(25):
        before=jaw_from_tip(arm.forward(q)[0])
        orig=proposal[:,j]
        need=pending.clone()
        for factor in FACTORS:
            if not need.any():
                break
            candidate=orig if factor==1. else q+factor*(orig-q)
            candidate=candidate.clone()
            candidate[:,WIDTH]=.03
            after=jaw_from_tip(arm.forward(arm.execute(q,candidate)[0])[0])
            step=(after-before).norm(dim=-1).amax(-1)
            error=(after-target[:,j]).norm(dim=-1).amax(-1)
            take=need&(step<=.002)&(error<=.002)
            out[take,j]=candidate[take]
            factors[take,j]=factor
            need=need&~take
        pending=pending&~need
        q=arm.execute(q,out[:,j])[0]
    return out,factors,pending


def candidate(control,k,q,raw):
    cmd,aux=control.next(k,q,raw)
    old=aux["rejected"]
    original_step=aux["planned_step"]
    original_error=aux["target_error"]
    at_risk=old&aux["delegated"]
    factors=q.new_ones((len(q),25))
    if at_risk.any():
        check((q[at_risk][:,WIDTH]>=.012).all(),"requires two open grippers")
        proposal,goal=rate_limited(q,raw)
        revised,factors,possible=local_steps(q,proposal,goal,at_risk)
        arm=FoldArm()
        start=jaw_from_tip(arm.forward(q)[0])
        path=_path(arm,q,revised)
        steps=torch.diff(torch.cat([start[:,None],path],1),dim=1).norm(dim=-1)
        err=(path-goal).norm(dim=-1)
        use=possible&(steps.amax((1,2))<=.002)&(err.amax((1,2))<=.002)
        check((~use|at_risk).all(),"scope")
        cmd[use]=revised[use]
        aux["rejected"]=old&~use
        aux["planned_step"]=torch.where(use[:,None,None],steps,original_step)
        aux["target_error"]=torch.where(use[:,None,None],err,original_error)
    aux.update(original_rejected=old,original_error=original_error,original_step=original_step,factor=factors)
    return cmd,aux

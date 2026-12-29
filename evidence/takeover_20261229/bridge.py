"""Opt-in simulation treatment during the fixed-right-arm handover only."""
import torch
from pi1.fold_arm import FoldArm
from pi1.fold_env import jaw_from_tip


def _towards(origin, dest, limit):
    v = dest - origin
    fraction = (limit / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp_max(1)
    return origin + v * fraction


def _path(arm, q, u):
    states = []
    for proposal in u.unbind(1):
        q, _ = arm.execute(q, proposal)
        states.append(q)
    return jaw_from_tip(arm.forward(torch.stack(states, dim=1))[0])


@torch.no_grad()
def adapt(q, raw, anchor, mode):
    """Return submitted 25-step block and left positional error (metres).

    q is current proprioception, anchor is fixed at frame 175. Only the
    fixed-right portion of the rollout may call this treatment.
    """
    if (mode not in ('raw', 'rate', 'span', 'both') or q.ndim != 2 or
            q.shape != (len(q), 16) or anchor.shape != q.shape or
            raw.shape != (len(q), 25, 16) or not torch.isfinite(raw).all()
            or not torch.isfinite(anchor).all() or not torch.equal(q[:,8:], anchor[:,8:])):
        raise ValueError("expected finite block and stationary right arm")
    cmd = raw.clone()
    cmd[:,:,8:] = anchor[:,None,8:]
    if mode == 'raw':
        return cmd, q.new_zeros(len(q),25)
    arm = FoldArm()
    start = jaw_from_tip(arm.forward(anchor)[0])
    tip = jaw_from_tip(arm.forward(q)[0])
    span = (start[:,0] - start[:,1]).norm(dim=-1, keepdim=True)
    goal = _path(arm, q, cmd)
    if mode in ('span', 'both'):
        goal[:,:,0] = _towards(goal[:,:,1], goal[:,:,0], span[:,None])
    if mode in ('rate', 'both'):
        prev = tip[:,0]
        for j in range(25):
            prev = _towards(prev, goal[:,j,0], .002)
            goal[:,j,0] = prev
    proposed = arm.inverse(q[:,None].expand_as(cmd),goal)
    cmd[:,:,:7] = proposed[:,:,:7]
    actual = _path(arm,q,cmd)
    err = (actual[:,:,0] - goal[:,:,0]).norm(dim=-1)
    if not torch.isfinite(err).all() or (err > .002).any():
        raise ValueError("unreachable handover goal")
    return cmd, err

"""Landing experiment. Cartesian kernels only, distances in metres.

All inputs to one call must share device and floating dtype. Two arms, left
then right. The caller must still check reach, step and IK residuals.
"""
import math

import torch

CAP = .00199
PLANAR = math.hypot(.340, .220) / 12
RESIDUAL = .002
RADIUS = .618


def reachable(path):
    """Approximate position envelope only. Individual joint limits still apply.

    Effective shoulder, elbow and wrist axes intersect. Fully extended length
    is .220 + .216 + .186 m. Leave 4 mm before the straight-arm singularity.
    Preserve x to avoid pulling the grippers apart. Allow a low drop, then cap y.
    """
    x, y, z = path.unbind(-1)
    shoulder = x.new_tensor([-0.1535, 0.1535])
    r2 = (0.618**2 - (x - shoulder).square()).clamp_min(0.0)
    minimum = 0.298 - (r2 - (y + 0.306).square()).clamp_min(0.0).sqrt()
    raised = torch.maximum(z, minimum.clamp_max(0.040))
    limit = (r2 - (raised - 0.298).square()).clamp_min(0.0).sqrt() - 0.306
    return torch.stack([x, torch.minimum(y, limit), raised], -1)


def shelf(start, end, proposed, mode):
    if mode != "place":
        raise ValueError("unknown placement")
    steps = proposed.size(1)
    common = (proposed[:, -1] - start).mean(1)
    pace = (common.norm(dim=-1) / steps).clamp_max(CAP)
    budget = pace[:, None].expand(-1, steps)
    d = budget.cumsum(1)
    waypoint = end.clone()
    waypoint[..., 2] = torch.maximum(start[..., 2], end[..., 2])
    run = (waypoint - start).norm(dim=-1).amax(1, keepdim=True)
    drop = (end - waypoint).norm(dim=-1).amax(1, keepdim=True)
    along = (d / run.clamp_min(1.e-9)).clamp_max(1.)
    down = ((d - run) / drop.clamp_min(1.e-9)).clamp(0., 1.)
    carried = torch.lerp(start[:, None], waypoint[:, None], along[:, :, None, None])
    return torch.lerp(carried, end[:, None], down[:, :, None, None]), budget


def endpoint(request):
    """Keep x. Recompute z only where the old y truncation consumes the reserve."""
    if (request.ndim != 3 or request.shape[1:] != (2, 3)
            or not request.is_floating_point() or not torch.isfinite(request).all()
            or not (request[..., 2] == .005).all()):
        raise ValueError("expected finite wrist estimates and nominal z of 5 mm")
    prior = reachable(request)
    x, y, _ = request.unbind(-1)
    bound = y - (PLANAR - RESIDUAL)
    dx = x - x.new_tensor([-.1535, .1535])
    spare = RADIUS**2 - dx.square() - (bound + .306).square()
    z = .298 - spare.clamp_min(0).sqrt()
    revised = torch.stack((x, bound, z), -1)
    change = (prior[..., 1] < bound) & (spare >= 0)
    return torch.where(change[..., None], revised, prior)


def delivery(start, end, proposed, mode="place", *, reserve=.220/12):
    """Spend the former two-arm budget on a level run then a diagonal landing.

    'reserve' is a prior (one nominal cell), not an observed fabric state.
    At the next observation the remaining level run is recomputed, even if zero.
    """
    if (mode != "place" or not math.isfinite(reserve) or reserve < 0
            or start.ndim != 3 or start.shape[1:] != (2,3) or end.shape != start.shape
            or proposed.shape != (len(start),25,2,3)
            or not all(x.is_floating_point() and torch.isfinite(x).all() for x in (start,end,proposed))):
        raise ValueError("invalid placement inputs")
    if reserve == 0:
        return shelf(start, end, proposed, mode)
    steps = proposed.size(1)
    common = (proposed[:, -1] - start).mean(1)
    budget = (common.norm(dim=-1, keepdim=True) / steps).clamp_max(CAP).expand(-1, steps)
    distance = budget.cumsum(1)
    waypoint = end.clone()
    waypoint[...,2] = torch.maximum(start[...,2], end[...,2])

    def length(v):
        return v.norm(dim=-1).amax(1, keepdim=True)

    # Shorten the common first leg, never go backwards if already on the last leg.
    phase = (1 - reserve / length(waypoint - start).clamp_min(1e-9)).clamp_min(0)
    waypoint = torch.lerp(start, waypoint, phase[...,None])
    first = length(waypoint - start)
    last = length(end - waypoint)
    a = (distance / first.clamp_min(1e-9)).clamp_max(1)
    b = ((distance - first) / last.clamp_min(1e-9)).clamp(0,1)
    approach = torch.lerp(start[:,None], waypoint[:,None], a[...,None,None])
    return torch.lerp(approach, end[:,None], b[...,None,None]), budget


def shared(start, proposed, axis, slope, rule):
    """Translate both grippers by the positive planar part of the model's own steps."""
    if (start.ndim != 3 or start.shape[1:] != (2,3) or proposed.shape != (len(start),25,2,3)
            or axis.shape != (len(start),3) or slope.shape != (len(start),1)
            or rule not in ("center","lead","wait") or (slope<=0).any()
            or not all(x.device==start.device and x.dtype==start.dtype and x.is_floating_point()
                       and torch.isfinite(x).all() for x in (start, proposed, axis, slope))
            or (axis[:,2]!=0).any() or ((axis.norm(dim=-1)-1).abs()>1.e-5).any()):
        raise ValueError("invalid carry reference or proposal")
    if rule=="wait":
        return start[:,None].expand_as(proposed), start.new_zeros(len(start),25)
    steps = torch.diff(torch.cat([start[:,None], proposed],1),dim=1)
    normal = axis[:,None]
    if rule == "lead":
        right = ((steps[:,:,1]-steps[:,:,0])*normal).sum(-1,keepdim=True)>0
        velocity = torch.where(right,steps[:,:,1],steps[:,:,0])
    else:
        velocity = steps.mean(2)
    lateral = torch.stack((axis[:,1],-axis[:,0],axis[:,2]),1)[:,None]
    forward = (velocity*normal).sum(-1).clamp_min(0.)
    limit = forward*slope
    side = (velocity*lateral).sum(-1).clamp(-limit,limit)
    translation = forward[...,None]*normal + side[...,None]*lateral
    scale = (CAP/translation.norm(dim=-1).clamp_min(1e-9)).clamp_max(1.)
    move = translation*scale[...,None]
    return start[:,None]+move.cumsum(1)[:,:,None], move.norm(dim=-1)


def along(start, proposed, axis, slope):
    path,_ = shared(start, proposed, axis, slope, "lead")
    # Keep exactly the forward component after the common cap. Never recycle
    # lateral, vertical or rejected motion as extra forward travel.
    translation = torch.diff(torch.cat([start[:,None],path],1),dim=1).mean(2)
    pace = (translation * axis[:,None]).sum(-1).clamp_min(0)
    distance = pace.cumsum(1)[:,:,None,None]
    return start[:,None]+distance*axis[:,None,None], pace


def signed(start,proposed,n,slope,mode):
    """Hold the first midpoint sign for the chunk. No rectification toward the far side."""
    if (start.ndim!=3 or start.shape[1:]!=(2,3) or proposed.shape!=(len(start),25,2,3)
            or n.shape!=(len(start),3) or not (n[:,2]==0).all()
            or not all(x.is_floating_point() and torch.isfinite(x).all() for x in (start,proposed,n))
            or ((n.norm(dim=-1)-1).abs()>1.e-5).any()):
        raise ValueError("invalid translation input")
    change=torch.diff(torch.cat([start[:,None],proposed],1),dim=1).mean(2)
    common=(change*n[:,None]).sum(-1)
    if mode=="literal":
        step=common.clamp(-CAP,CAP)
    elif mode in ("signed","permit"):
        # A small first proposal cannot license a larger step later in this chunk.
        head=common[:,:1]
        step=head.sign()*torch.minimum(common.abs(),head.abs()).clamp_max(CAP)
        if mode=="permit":
            step=step.clamp_min(0.)
    else:
        raise ValueError("unrecognized sign treatment")
    return start[:,None]+step.cumsum(1)[:,:,None,None]*n[:,None,None],step.abs()


def beyond(corners,tip):
    near, far=corners.unbind(1)
    origin=corners.mean((1,2))
    direction=(far-near).mean(1)
    return (((tip[...,:2]-origin[:,None])*direction[:,None]).sum(-1)>0).all(1)

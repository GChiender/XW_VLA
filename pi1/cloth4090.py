"""Small tensor cloth demo for a *known* near-edge half fold.

Coordinates in metres, z up, table at zero. Closing within the capture radius
creates an ideal sticking pin. The solver projects lengths, including soft
two-hop bending links. No jaw geometry, CCD or general self-contact.

Inspired by SimWeaver (arXiv:2606.15338, §4) with a single semantic edge
and an occlusion check at closure. No pair reselection or robot kinematics.
The parameters below define this synthetic example, without fabric calibration.
"""

import math

import torch


WIDTH, LENGTH = 0.36, 0.48
CAPTURE = 0.009  # m, synthetic jaw radius
DT = 1 / 30
THICKNESS = 0.002  # m, two-layer support proxy


def _scene(batch, seed, device, n):
    # Draw once on CPU to share scene parameters between CPU and CUDA.
    rng = torch.Generator(device="cpu").manual_seed(seed)
    samples = torch.rand((batch, 4), generator=rng, device="cpu").to(device)
    center = (samples[:, :2] - 0.5) * 0.06
    yaw = (samples[:, 2] - 0.5) * 0.48
    friction = samples[:, 3] * 0.35 + 0.65
    u = torch.linspace(-0.5, 0.5, n, device=device)
    y, x = torch.meshgrid(u * LENGTH, u * WIDTH, indexing="ij")
    c, s = yaw.cos()[:, None], yaw.sin()[:, None]
    x, y = x.flatten(), y.flatten()
    xy = torch.stack((x * c - y * s, x * s + y * c), -1) + center[:, None]
    return torch.nn.functional.pad(xy, (0, 1)), center, yaw, friction


def _trajectory(rest, n, steps):
    # Canonical adjacency (0,0)--(0,n-1), target the opposite edge.
    a = rest[:, None, : n : n - 1]
    b = rest[:, None, -n :: n - 1]
    phase = torch.linspace(0, 1, steps, device=rest.device)[None, :, None, None]
    u = ((phase - 0.15) / 0.56).clamp(0, 1)
    theta = math.pi * u.square() * (3 - 2 * u)
    blend = (1 - theta.cos()) / 2
    p = torch.lerp(a, b, blend)
    approach = (1 - phase / 0.1).clamp(0, 1)
    depart = ((phase - 0.76) / 0.14).clamp(0, 1)
    height = LENGTH / 2 * theta.sin() + 0.004 * blend + 0.07 * (approach + depart)
    p[..., 2] = height[..., 0]
    close = ((phase >= 0.115) & (phase < 0.75)).squeeze(-1)
    return p, close.expand(len(rest), -1, 2).clone()


def _links(n, device):
    row, col = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    offsets = torch.tensor(
        [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-1, -1),
            (1, 1),
            (-1, 1),
            (1, -1),
            (-2, 0),
            (2, 0),
            (0, -2),
            (0, 2),
        ]
    )
    ij = torch.stack((row.flatten(), col.flatten()), 1)[:, None] + offsets
    valid = ((ij >= 0) & (ij < n)).all(-1)
    index = (ij[..., 0] * n + ij[..., 1]).masked_fill(~valid, 0)
    length = torch.linalg.vector_norm(offsets.float() * torch.tensor([LENGTH, WIDTH]), dim=-1) / (n - 1)
    k = valid * torch.tensor([1.0] * 4 + [0.65] * 4 + [0.08] * 4)
    return index.to(device), length.to(device), k.to(device)


def _nonlocal_nodes(n, device):
    # Ignore immediate mesh neighbours when checking occluding layers above.
    nodes = torch.arange(n * n, device=device)[:, None]
    cols = torch.arange(0, n, n - 1, device=device)
    return (nodes >= 2 * n) | ((nodes % n - cols).abs() > 1)


def _close(p, jaw, n, nonlocal_node):
    corners = p[:, : n : n - 1]
    delta = p[:, :, None] - corners[:, None]
    near = delta[..., :2].square().sum(-1) < CAPTURE**2
    blocked = (nonlocal_node & near & (delta[..., 2] >= 0.001)).any(1)
    return ((jaw - corners).square().sum(-1) <= CAPTURE**2) & ~blocked


def _floor(q, n):
    """One-sided support from table-bound particles of the distal half.

    Discs covering half a grid diagonal approximate near-table bottom-layer
    patches. This deliberately handles only the intended two-layer fold.
    """
    m = n * (n // 2)
    top, bottom = q[:, :m], q[:, -m:]
    radius = math.hypot(WIDTH, LENGTH) / (2 * (n - 1))
    distance = torch.cdist(top[..., :2], bottom[..., :2], compute_mode="donot_use_mm_for_euclid_dist")
    overlap = (distance < radius) & (bottom[:, None, :, 2] <= THICKNESS)
    support = bottom[:, None, :, 2].clamp_min(0) + THICKNESS
    floor = torch.zeros_like(q[..., 2])
    floor[:, :m] = (support * overlap).amax(-1)
    return floor


@torch.no_grad()
def simulate(batch=8, *, seed=0, device="cpu", grasp=True, n=13, steps=80, replay=None):
    """Return [batch,time,row,column,xyz] and per-arm command/contact histories.

    Rows run along local y, columns along local x. center_xy is in metres
    and yaw is in radians. Frame 0 is the initial state. A command at t
    specifies the gripper pose at the end of the interval (t-1,t]. A rising
    edge of closed tests capture against the preceding corner position.
    Replay passes a dict of grippers [B,T,2,3] and boolean closed [B,T,2]
    with matching scene parameters. grasp=False forces both jaws open.
    """
    if batch < 1 or steps < 2 or n < 3:
        raise ValueError("need batch >= 1, steps >= 2, n >= 3")
    p, center, yaw, friction = _scene(batch, seed, device, n)
    if replay is None:
        jaw, closed = _trajectory(p, n, steps)
    else:
        jaw, closed = replay["grippers"], replay["closed"]
        if jaw.shape != (batch, steps, 2, 3) or not jaw.is_floating_point():
            raise ValueError("expected floating grippers [batch,steps,2,3]")
        if closed.shape != (batch, steps, 2) or closed.dtype != torch.bool:
            raise ValueError("expected boolean closed [batch,steps,2]")
        jaw = jaw.to(p)
        closed = closed.to(p.device)
        if not (torch.isfinite(jaw).all() & (jaw[..., 2] >= 0).all()):
            raise ValueError("grippers must be finite and at or above the table")
    if not grasp:
        closed = torch.zeros_like(closed)
    index, length, k = _links(n, device)
    # Long-range constraints. An unstretched path along the rest sheet
    # upper-bounds the straight distance to each attached corner.
    limit = torch.linalg.vector_norm(p[:, :, None] - p[:, None, : n : n - 1], dim=-1)
    history = p.new_empty(batch, steps, n * n, 3)
    attached = torch.empty_like(closed)
    history[:, 0] = p
    nonlocal_nodes = _nonlocal_nodes(n, device)
    held = closed[:, 0] & _close(p, jaw[:, 0], n, nonlocal_nodes)
    attached[:, 0] = held
    offset = p[:, : n : n - 1] - jaw[:, 0]
    velocity = torch.zeros_like(p)
    substeps = 8
    h = DT / substeps
    gravity = p.new_tensor([0.0, 0.0, -9.81 * h**2])
    for t in range(1, steps):
        start = p[:, : n : n - 1].clone()
        closing = closed[:, t] & ~closed[:, t - 1]
        held = (held & closed[:, t]) | (closing & _close(p, jaw[:, t], n, nonlocal_nodes))
        attached[:, t] = held
        offset = torch.where(closing[..., None], start - jaw[:, t], offset)
        end = jaw[:, t] + offset
        for j in range(1, substeps + 1):
            pin = torch.lerp(start, end, j / substeps)
            q = p + velocity * (0.99 * h) + gravity
            for _ in range(5):
                corners = q[:, : n : n - 1]
                corners.copy_(torch.where(held[..., None], pin, corners))
                d = q[:, index] - q[:, :, None]
                dist = torch.linalg.vector_norm(d, dim=-1).clamp_min_(1e-8)
                correction = (1 - length / dist) * k
                q = q + (correction[..., None] * d).sum(2) * 0.2
            d = q[:, :, None] - pin[:, None]
            dist = torch.linalg.vector_norm(d, dim=-1).clamp_min_(1e-8)
            excess = (1 - limit / dist).clamp_min_(0) * held[:, None]
            count = (excess > 0).sum(2, keepdim=True).clamp_min_(1)
            q -= (excess[..., None] * d).sum(2) / count
            floor = _floor(q, n)
            # Coulomb projection uses penetration depth as normal correction.
            tangential = q[..., :2] - p[..., :2]
            norm = torch.linalg.vector_norm(tangential, dim=-1).clamp_min_(1e-8)
            slip = ((floor - q[..., 2]) * friction[:, None] / norm).clamp_(0, 1)
            q[..., :2] -= slip[..., None] * tangential
            corners = q[:, : n : n - 1]
            corners.copy_(torch.where(held[..., None], pin, corners))
            q[..., 2] = torch.maximum(q[..., 2], floor)
            velocity = (q - p) / h
            p = q
        history[:, t] = p
    return dict(
        positions=history.view(batch, steps, n, n, 3),
        grippers=jaw,
        closed=closed,
        attached=attached,
        dt=DT,
        center_xy=center,
        yaw=yaw,
        friction=friction,
    )


def metrics(result):
    """One scalar per episode for each metric. No success threshold.

    Gaps compare corresponding points in the final two halves in XY. Contact
    fractions describe final sampled vertices, with layer contact relative
    to the moving half only. Speed is the maximum over vertices of the last
    frame difference per second. Stretch is the maximum fractional extension
    over structural links and saved frames. Penetration is measured after
    the table projection and does not certify collision-free motion.
    """
    p = result["positions"]
    n = p.shape[2]
    xy = p[:, -1, :, :, :2]
    gap = torch.linalg.vector_norm(xy[:, : n // 2] - xy.flip(1)[:, : n // 2], dim=-1)
    peak = []
    for dim, span in [(2, LENGTH), (3, WIDTH)]:
        lengths = torch.linalg.vector_norm(p.diff(dim=dim), dim=-1)
        peak.append(lengths.amax((1, 2, 3)) * ((n - 1) / span) - 1)
    z = p[..., 2]
    min_z = z.amin((1, 2, 3))
    speed = torch.linalg.vector_norm(p[:, -1] - p[:, -2], dim=-1) / result["dt"]
    upper = n * (n // 2)
    support = _floor(p[:, -1].flatten(1, 2), n)[:, :upper]
    z_top = z[:, -1].flatten(1)[:, :upper]
    contact = (support > 0) & (z_top <= support)
    return dict(
        layer_contact_fraction=contact.float().mean(1),
        table_contact_fraction=(z[:, -1] == 0).float().mean((1, 2)),
        pair_gap_m=gap.mean((1, 2)),
        corner_gap_m=gap[:, 0, [0, -1]].mean(1),
        max_stretch=torch.maximum(*peak).clamp_min(0),
        min_z_m=min_z,
        table_penetration_m=(-min_z).clamp_min(0),
        max_height_m=z.amax((1, 2, 3)),
        end_speed_m_s=speed.amax((1, 2)),
    )

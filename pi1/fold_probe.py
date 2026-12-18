"""Optional simulated grasp check using only two wrist images and FK.

The simulator independently suppresses selected first attempts. The controller
never receives those settings, the actual mesh, pin transitions or force data.
"""

import torch

from .cloth4090 import LiveCloth
from .fold_arm import FoldArm
from .fold_camera import wrist_pose
from .fold_reach import AdaptedReach, ShoulderArm


class FirstMiss(LiveCloth):
    """Lose just the first rising edge on selected hands, retaining the latch."""

    def __init__(self, *args, miss, **kwargs):
        if miss not in ("none", "left", "right", "both"):
            raise ValueError("unknown perturbation")
        super().__init__(*args, **kwargs)
        enabled = [miss in ("left", "both"), miss in ("right", "both")]
        self.intent = torch.tensor(enabled, device=self.p.device)[None, :].expand(len(self.p), 2)
        self.suppressed = torch.zeros_like(self.intent)

    @torch.no_grad()
    def step(self, jaw, closed):
        if self.held is None:
            raise ValueError("start the scene before stepping")
        self._check(jaw, closed)
        block = self.intent & ~self.suppressed & closed & ~self.closed
        super().step(jaw, closed & ~block)
        # Re-contact requires an actual opening first. A held jaw stays held.
        self.closed = closed.clone()
        self.suppressed = self.suppressed | block


def evidence(q, rgb, corners):
    # Compare each observed yellow silhouette with the null hypothesis "still on the table".
    # The central 96 px square subtends around 0.5 rad on either side of the tool.
    if rgb.ndim != 5 or rgb.shape[1:] != (2, 240, 320, 3) or rgb.dtype != torch.uint8:
        raise ValueError("calibrated 320x240 wrist cameras required")
    b, views, h, w, _ = rgb.shape
    if (
        q.shape != (b, 16)
        or corners.shape != (b, 2, 2, 2)
        or not (torch.isfinite(q).all() and torch.isfinite(corners).all())
    ):
        raise ValueError("bad posture or corner estimate")
    span = w * 3 // 20
    image = rgb[:, :, h // 2 - span : h // 2 + span, w // 2 - span : w // 2 + span].float()
    red, green, blue = image.unbind(-1)
    observed = (
        (red > 100) & (green > 110) & (green - blue > 74) & (red - blue > 60) & ((red - green).abs() < 82)
    )
    visible = red > 55
    axes = wrist_pose(*FoldArm().forward(q))
    eye, forward, right, up = axes.unbind(2)
    coord = 2 * (torch.arange(-span, span, device=q.device, dtype=q.dtype) + 0.5) / w
    v, u = torch.meshgrid(-coord, coord, indexing="ij")
    rho = torch.hypot(u, v)[..., None]
    ray = forward[:, :, None, None] * torch.cos(1.69 * rho) + (
        u[..., None] * right[:, :, None, None] + v[..., None] * up[:, :, None, None]
    ) * (torch.sin(1.69 * rho) / rho)
    ey = eye[:, :, None, None, :]
    xy = ey[..., :2] - ey[..., 2:] * ray[..., :2] / ray[..., 2:].clamp_max(-1e-5)
    near = corners[:, 0, 0]
    edge = torch.stack([corners[:, 0, 1] - near, corners[:, 1, 0] - near], 1)
    local = xy - near[:, None, None, None]
    frac = (
        torch.einsum("bijmn,bkn->bijmk", local, edge)
        / edge.square().sum(-1).clamp_min(0.0001)[:, None, None, None]
    )
    expected = (ray[..., 2] < 0) & (frac >= 0).all(-1) & (frac <= 1).all(-1)

    extra = (visible & observed & ~expected).sum((-1, -2))
    valid = (visible.sum((-1, -2)) >= 1200) & (edge.norm(dim=-1).amin(1) > 0.1)[:, None]
    return extra, valid


MODES = ("observe", "select", "always")
TEST_OFFSET = (0.0, -0.006, 0.013)
MIN_EXTRA = 95


def decisions(extra, valid, inspect, mode, minimum=MIN_EXTRA):
    if mode == "select":
        return (extra < minimum) & valid & inspect[:, None]
    if mode == "always":
        return inspect[:, None].expand_as(extra)
    if mode == "observe":
        return torch.zeros_like(valid)
    raise ValueError("unrecognized verification mode")


class Probe(AdaptedReach):
    """One fixed-budget active check. At most one corrective closure per hand.

    'observe' takes the same motion and never retries. 'always' reopens both
    jaws. 'select' uses evidence from each current wrist at the raised pose.
    The base model is still queried at every block. Both probe blocks replace
    the nominal carry, consuming two blocks from the original budget.
    """

    def __init__(self, mode, *, offset=TEST_OFFSET, minimum=MIN_EXTRA):
        if mode not in MODES:
            raise ValueError("unsupported recovery policy")
        super().__init__("servo", "branch")
        self.mode = mode
        self.offset = offset
        self.minimum = minimum
        self.phase = None
        self.probe_arm = ShoulderArm()

    def __call__(self, q, image, sample, stride):
        if stride != 25:
            raise ValueError("requires original control clock")
        c = self.control
        if self.phase is None:
            self.phase = torch.zeros(len(q), device=q.device, dtype=torch.long)
            self.origin = q.new_zeros(len(q), 2, 3)
        ready = c.grasp.all(-1) if c.seek is not None else torch.zeros_like(self.phase, dtype=torch.bool)
        lift = ready & (self.phase == 0)
        inspect = self.phase == 1
        active = lift | inspect
        command, aux = super().__call__(q, image, sample, stride)
        extra = torch.zeros_like(c.grasp, dtype=torch.long)
        valid = torch.zeros_like(c.grasp)
        retry = torch.zeros_like(c.grasp)
        if active.any():
            arm = self.probe_arm
            tip = arm.forward(q)[0]
            self.origin = torch.where(lift[:, None, None], tip, self.origin)
            if inspect.any():
                score, seen = evidence(q, image, c.corners)
                extra = score * inspect[:, None]
                valid = seen & inspect[:, None]
                retry = decisions(extra, valid, inspect, self.mode, self.minimum)
            # Keep the other hand closed. Return both to the prior attempted
            # contact poses while opening and re-closing just the requested jaws.
            goal = torch.where(lift[:, None, None], tip + q.new_tensor(self.offset), self.origin)
            goal = torch.where(active[:, None, None], goal, tip)
            u = torch.arange(1, stride + 1, device=q.device, dtype=q.dtype) / stride
            alpha = u.square() * (3.0 - 2.0 * u)
            target = torch.lerp(tip[:, None], goal[:, None], alpha[None, :, None, None])
            reference = q[:, None].expand(-1, stride, -1).clone()
            reference[:, :, [7, 15]] = (retry[:, None] & (u[None, :, None] < 0.88)) * 0.024
            arm.carrying = torch.zeros_like(active)
            arm.anchor = q
            fixed = arm.inverse(reference, target)
            command = torch.where(active[:, None, None], fixed, command)
            err = (arm.forward(fixed)[0] - target).norm(dim=-1).amax(1)
            for key in ("ik_error", "ik_original_error"):
                aux[key] = torch.where(active[:, None], err, aux[key])
            for key in ("height_adjustment", "reach_adjust", "anticipated_close"):
                aux[key] = aux[key].masked_fill(active[:, None], 0)
            # Both replacement blocks precede the start of the actual fold.
            c.angle = c.angle.masked_fill(active, 0.0)
            c.placed = c.placed & ~active
            aux.update(angle=c.angle, placed=c.placed)
        aux.update(
            probe_lift=lift, probe_inspect=inspect, extra_pixels=extra, probe_visible=valid, retry=retry
        )
        self.phase = self.phase + active.long()
        return command, aux

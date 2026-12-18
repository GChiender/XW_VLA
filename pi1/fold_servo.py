"""Optional, explicitly assisted simulation controller. No access to mesh or pins."""

import numpy as np
import torch

from .fold_arm import FoldArm


def locate(rgb):
    """Rectangular yellow silhouette in a fixed 1 m square telecentric view.

    Returns [B, near/far, left/right, xy] from pixels. This assumes the
    intended pickup edge is the one facing the robot and yaw is below 45°.
    """
    import cv2

    b, h, w, c = rgb.shape
    if h != w or c != 3 or rgb.dtype != torch.uint8 or h < 64:
        raise ValueError("need overhead RGB with square known field")
    result = np.zeros((b, 2, 2, 2), np.float32)
    usable = np.zeros(b, bool)
    for i, frame in enumerate(rgb.cpu().numpy()):
        r, g, blue = frame.astype(np.float32).transpose(2, 0, 1)
        mask = (r > 100) & (g > 110) & (g - blue > 74) & (r - blue > 60) & (np.abs(r - g) < 82)
        v, u = np.nonzero(mask)
        if len(u) < 0.015 * h * w:
            continue
        xy = np.stack([(u + 0.5) / w - 0.5, 0.55 - (v + 0.5) / h], axis=1).astype(np.float32)
        rect = cv2.minAreaRect(xy)
        a, d = sorted(rect[1])
        if not (0.12 < a <= d < 0.63 and len(u) / (h * w * a * d) > 0.83):
            continue
        pts = cv2.boxPoints(rect)
        order = np.argsort(pts[:, 1])
        edges = pts[order].reshape(2, 2, 2)
        edges = np.stack([pair[np.argsort(pair[:, 0])] for pair in edges])
        if np.min(edges[:, 1, 0] - edges[:, 0, 0]) < 0.12:
            continue
        result[i] = edges
        usable[i] = True
    return torch.from_numpy(result).to(rgb.device), torch.from_numpy(usable).to(rgb.device)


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


class Observations:
    def __init__(self, sensor="overhead", freeze=False, mount=None):
        if sensor not in ("wrist", "overhead"):
            raise ValueError("invalid camera")
        self.sensor, self.freeze, self.mount = sensor, freeze, mount
        self.previous = None

    def observe(self, q, rgb):
        if self.freeze and self.previous is not None:
            # Replay the first wrist image WITH its original camera pose.
            return self.previous
        self.previous = locate_wrist(q, rgb, self.mount) if self.sensor == "wrist" else locate(rgb)
        return self.previous


class Assist(Observations):
    """Constrain the frozen proposals in task space using overhead RGB.

    Seek and grasp are internal intent estimates, never measured contacts.
    A width/descent proposal starts a reach. The free hand stays parked.
    A projected dual-arm motion advances a half-ellipse; a new opening
    proposal near its endpoint releases. No fallback to recorded actions.
    """

    def __init__(self, **sensors):
        super().__init__(**sensors)
        self.arm = FoldArm()
        self.seek = None

    def __call__(self, q, body, sample, stride):
        import math

        if not torch.isfinite(sample).all():
            raise ValueError("invalid proposal")
        b = len(q)
        proposals = sample[:, :stride]
        raw = proposals.clamp(*self.arm.bounds(q))
        width = raw[:, :, [7, 15]]
        p, _ = self.arm.forward(q)
        path, _ = self.arm.forward(raw)
        end = path[:, -4:].mean(1)
        corners, ok = self.observe(q, body)
        if self.seek is None:
            self.seek = torch.zeros((b, 2), dtype=torch.bool, device=q.device)
            self.grasp = torch.zeros_like(self.seek)
            self.placed = torch.zeros_like(ok)
            self.angle = q.new_zeros(b)
            self.corners = q.new_zeros(b, 2, 2, 2)
        # Keep the last flat observation once a hand has tried to grasp.
        visible = ok & ~self.grasp.any(-1)
        self.corners = torch.where(visible[:, None, None, None], corners, self.corners)
        near, far = self.corners.unbind(1)
        aim = torch.nn.functional.pad(near, (0, 1), value=0.002)
        axis = aim - p
        distance = axis.norm(dim=-1)
        unit = torch.nn.functional.normalize(axis, dim=-1)
        toward = ((end - p) * unit).sum(-1)
        opening = width.amax(1)
        contact = self.grasp.clone()
        carry = contact.all(-1)
        permitted = ok | contact.any(-1)
        self.seek = self.seek | (
            ((opening > 0.012) | ((toward > 0.029) | (contact.any(-1, keepdim=True) & (toward > 0.011))))
            & permitted[:, None]
        )
        # Re-anchor the VLA descent toward the observed corner. Project the
        # advance along that direction, with a minimum step while seeking.
        advance = (toward + 0.044).clamp(0.065, 0.120)
        travel = torch.minimum(advance, distance)
        narrowing = (width[:, -6:].mean(1) < 0.009) | (width[:, :4].mean(1) - width[:, -4:].mean(1) > 0.004)
        commit = self.seek & ~contact & (distance <= 0.070) & narrowing & permitted[:, None]
        self.grasp = contact | commit
        reach = p + unit * travel[..., None]
        reach = torch.where(commit[..., None], aim, reach)
        u = (torch.arange(1, stride + 1, device=q.device, dtype=q.dtype) / stride)[None, :, None]
        smooth = u.square() * (3 - 2 * u)
        cart = torch.lerp(p[:, None], reach[:, None], smooth[..., None])
        # Keep a small amount of the model's lateral shape, fading at contact.
        shape = path - torch.lerp(p[:, None], end[:, None], u[..., None])
        cart = cart + 0.17 * shape.clamp(-0.04, 0.04) * (4 * u * (1 - u))[..., None]
        cart = torch.where(contact[:, None, :, None], p[:, None], cart)
        fingers = width.clamp(0.017, 0.040)
        fingers = torch.where(contact[:, None] | (commit[:, None] & (u >= 0.88)), 0.0, fingers)

        # Model displacements determine progress along the shared fold tangent.
        dr = far - near
        tangent = (
            torch.cat(
                [
                    dr * self.angle.sin()[:, None, None],
                    0.72 * dr.norm(dim=-1, keepdim=True) * self.angle.cos()[:, None, None],
                ],
                dim=-1,
            )
            * 0.5
        )
        delta = (((end - p) * tangent).sum(-1) / tangent.square().sum(-1).clamp_min(0.0001)).mean(-1)
        # Start only on a proposed lift. Once airborne follow the fold corridor
        # with a bounded path speed until placement, while proposals keep moving.
        drive = (end - p).norm(dim=-1).mean(-1) > 0.003
        engaged = (self.angle > 0.0) | (delta > 0.080)
        rate = (0.56 + 0.50 * delta).clamp(0.40, 0.86) * (stride / 25.0)
        turn = torch.where(carry & engaged & drive, rate, 0.0)
        next_angle = (self.angle + turn).clamp_max(math.pi)
        a = torch.lerp(self.angle[:, None, None], next_angle[:, None, None], smooth)
        w = 0.5 * (1.0 - a.cos())
        xy = near[:, None] + dr[:, None] * w[..., None]
        z = 0.002 + 0.003 * w + 0.36 * dr.norm(dim=-1)[:, None] * a.sin()
        arc = torch.cat([xy, z[..., None]], dim=-1)
        bounded = reachable(arc)
        cart = torch.where(carry[:, None, None, None], bounded, cart)
        done = self.placed
        let_go = (next_angle >= math.pi - 0.0001) & (opening.amax(-1) > 0.012)
        self.placed = self.placed | let_go
        fingers = torch.where(self.placed[:, None, None] & (u > 0.86), 0.030, fingers)
        self.angle = next_angle
        ref = torch.lerp(q[:, None], raw, 0.62 * smooth)
        ref[:, :, [7, 15]] = fingers
        ik = self.arm.inverse(ref, cart, iterations=10, damping=0.036)
        active = self.seek & permitted[:, None]
        move = active & (~contact | carry[:, None]) & ~done[:, None]
        residual = (self.arm.forward(ik)[0] - cart).norm(dim=-1).amax(1)
        output = torch.where(move[:, None, :, None], ik.view(b, stride, 2, 8), q.view(b, 1, 2, 8)).reshape(
            b, stride, 16
        )
        return output, dict(
            detected=ok,
            estimate=self.corners,
            seek=self.seek,
            grasp=self.grasp,
            angle=self.angle,
            placed=self.placed,
            toward=toward,
            advance=delta,
            ik_error=residual * move,
            reach_adjust=(arc - bounded).norm(dim=-1).amax(1) * move,
        )


class Clocked(Observations):
    """Geometry-only comparator. Both hands follow a known task on a timer.

    Read the same overhead frames until the attempt at grasp. Ignore every
    wrist, task and proposal. Deliberately stronger prior than Assist.
    """

    def __init__(self, **sensors):
        super().__init__(**sensors)
        self.arm = FoldArm()
        self.frame = 0
        self.corners = None

    def __call__(self, q, body, sample, stride):
        import math

        corners, ok = self.observe(q, body)
        if self.corners is None:
            self.corners = corners
            self.usable = ok
        if self.frame < 125:
            self.corners = torch.where(ok[:, None, None, None], corners, self.corners)
            self.usable = ok
        p, _ = self.arm.forward(q)
        near, far = self.corners.unbind(1)
        dr = far - near
        ticks = torch.arange(1, stride + 1, device=q.device, dtype=q.dtype) + self.frame
        until = max(1, 115 - self.frame)
        u = ((ticks - self.frame) / until).clamp_max(1.0)[None, :, None]
        approach = torch.lerp(
            p[:, None], torch.nn.functional.pad(near, (0, 1), value=0.002)[:, None], u[..., None]
        )
        alpha = ((ticks - 125) / 150).clamp(0.0, 1.0)[None, :, None] * math.pi
        w = (1.0 - alpha.cos()) * 0.5
        xy = near[:, None] + dr[:, None] * w[..., None]
        z = 0.002 + 0.003 * w + 0.36 * dr.norm(dim=-1)[:, None] * alpha.sin()
        arc = torch.cat([xy, z[..., None]], dim=-1)
        target = torch.where((ticks < 125)[None, :, None, None], approach, reachable(arc))
        ref = q[:, None].expand(-1, stride, -1).clone()
        width = torch.where((ticks < 122) | (ticks >= 277), 0.03, 0.0)
        ref[:, :, [7, 15]] = width[None, :, None]
        desired = self.arm.inverse(ref, target, iterations=10, damping=0.036)
        active = self.usable & (self.frame < 300)
        self.frame += stride
        command = torch.where(active[:, None, None], desired, q[:, None])
        return command, dict(
            detected=ok,
            estimate=self.corners,
            ik_error=(self.arm.forward(desired)[0] - target).norm(dim=-1).amax(1) * active[:, None],
        )


def locate_wrist(q, rgb, mount=None):
    """Intersect rays from observed yellow pixels with z=0, before grasp.

    The known intrinsics and rigid mounts come from the camera, not the cloth.
    The two masks are combined in the table frame. No cloth width/height is
    supplied. The controller must stop updating this planar fit after pickup.
    """
    import cv2
    from .fold_camera import wrist_pose

    b, cams, h, w, channels = rgb.shape
    if cams != 2 or channels != 3 or w * 3 != h * 4 or rgb.dtype != torch.uint8 or q.shape != (b, 16):
        raise ValueError("two calibrated RGB views required")
    pose = wrist_pose(*FoldArm().forward(q), mount).cpu().numpy()
    loc = np.zeros((b, 2, 2, 2), np.float32)
    valid = np.zeros(b, bool)
    r, g, blue = rgb.float().unbind(-1)
    mask = ((r > 100) & (g > 110) & (g - blue > 74) & (r - blue > 60) & ((r - g).abs() < 82)).cpu().numpy()
    for i, views in enumerate(mask):
        pts = []
        for hand, frame in enumerate(views):
            row, col = np.nonzero(frame)
            if len(row) < 50:
                continue
            eye, forward, right, up = pose[i, hand]
            u = 2.0 * (col + 0.5) / w - 1.0
            v = (h - 2.0 * (row + 0.5)) / w
            rho = np.hypot(u, v)[:, None]
            lateral = u[:, None] * right + v[:, None] * up
            ray = np.cos(1.69 * rho) * forward + np.sin(1.69 * rho) * lateral / rho
            ray = ray[ray[:, 2] < -0.045]
            xy = eye[:2] - eye[2] / ray[:, 2:] * ray[:, :2]
            pts.append(xy)
        if not pts:
            continue
        xy = np.concatenate(pts).astype(np.float32)
        if len(xy) < 120:
            continue
        rect = cv2.minAreaRect(xy)
        a, d = sorted(rect[1])
        if not (0.12 < a <= d < 0.63 and cv2.contourArea(cv2.convexHull(xy)) > 0.82 * a * d):
            continue
        corners = cv2.boxPoints(rect)
        edges = corners[np.argsort(corners[:, 1])].reshape(2, 2, 2)
        edges = np.stack([pair[np.argsort(pair[:, 0])] for pair in edges])
        if np.min(edges[:, 1, 0] - edges[:, 0, 0]) < 0.12:
            continue
        loc[i] = edges
        valid[i] = True
    return torch.from_numpy(loc).to(q.device), torch.from_numpy(valid).to(q.device)

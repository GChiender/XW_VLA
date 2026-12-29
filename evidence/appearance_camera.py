"""Static wrist-camera alternatives for the frozen controller's simulation checks.

All dynamic inputs come from the current simulated scene. Nothing indexes a
demonstration during control. Colours, contact shading, finger silhouettes
and the towel's stitched margin are approximate.
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
import warp as wp

from evidence.appearance_geo import rays
from pi1.fold_camera import wrist

MODES = ("base", "distance", "lens", "fingers", "cloth", "table", "full", "mean")


@wp.func
def texture_cell(face: int, u: float, v: float):
    if face % 2 != 0:
        return wp.vec2(1.0 - u, 1.0 - v)
    return wp.vec2(v, 1.0 - u - v)


@wp.kernel
def _cast(
    mesh: wp.uint64,
    pose: wp.array2d(dtype=wp.vec3),
    offsets: wp.array(dtype=wp.vec3),
    optical: wp.array(dtype=wp.vec3),
    gap: wp.array(dtype=float),
    tip: wp.array(dtype=wp.vec3),
    n: int,
    side: int,
    features: int,
    out: wp.array(dtype=wp.vec3),
):
    tid = wp.tid()
    width = side * 4 // 3
    count = width * side
    cam = tid // count
    hand = cam % 2
    batch = cam // 2
    off = tid % count
    lens = optical[hand * count + off]
    if lens[2] < -0.98:
        out[tid] = wp.vec3(0.035, 0.016, 0.037)
        return
    px = (float(off % width) + 0.5) * 240.0 / float(side)
    py = (float(off // width) + 0.5) * 240.0 / float(side)
    u = px / 160.0 - 1.0
    v = 0.75 - py / 160.0
    rho = wp.sqrt(u * u + v * v)
    eye = pose[cam, 0]
    ray = lens[0] * pose[cam, 1] + lens[1] * pose[cam, 2] + lens[2] * pose[cam, 3]
    t = float(1.55)
    color = wp.vec3(0.115, 0.124, 0.15)
    if ray[2] > -0.06:
        color = wp.vec3(0.83, 0.84, 0.89)
    table = (features & 4) != 0
    finger = (features & 1) != 0
    cloth = (features & 2) != 0
    if table:
        color = wp.vec3(0.086, 0.063, 0.082)
        if ray[2] > -0.06:
            color = wp.vec3(0.80, 0.81, 0.84)
    if ray[2] < -0.001:
        t0 = (-0.0015 - eye[2]) / ray[2]
        p = eye + t0 * ray
        if t0 > 0.0 and wp.abs(p[0]) <= 0.55 and wp.abs(p[1] - 0.05) <= 0.325:
            t = wp.min(t, t0)
            wave = wp.sin(413.0 * p[1] + 1.85 * wp.cos(53.0 * p[1] + 16.0 * p[0]))
            color = wp.vec3(0.744, 0.697, 0.596) * (0.985 + 0.022 * wave)
            if table:
                wood = (
                    0.988
                    + 0.021 * wave
                    + 0.018 * wp.sin(800.0 * p[1] + 16.0 * p[0])
                    + 0.034 * wp.sin(73.0 * p[1] + 7.0 * p[0])
                )
                color = wp.vec3(0.735, 0.698, 0.628) * wood
                if wp.abs(p[0]) > 0.51:
                    color *= 0.91
        elif table and p[1] > 0.375:
            color = wp.vec3(0.766, 0.779, 0.798)
    hit = wp.mesh_query_ray(mesh, eye + offsets[batch], ray, t)
    if hit.result:
        t = hit.t
        p = eye + t * ray
        normal = hit.normal
        if wp.dot(normal, ray) > 0.0:
            normal = -normal
        light = wp.normalize(wp.vec3(-0.26, 0.21, 1.0))
        exposure = 0.61 + 0.415 * wp.max(wp.dot(normal, light), 0.0)
        weave = 0.987 + 0.013 * wp.sin(p[0] * 1745.0) + 0.012 * wp.cos(p[1] * 1780.0)
        color = wp.vec3(0.915, 1.0, 0.075) * exposure * weave
        if cloth:
            # Interpolate material coordinates on the two triangles of each cell.
            cell = hit.face // 2
            uv = texture_cell(hit.face, hit.u, hit.v)
            tx = uv[0]
            ty = uv[1]
            xx = (float(cell % (n - 1)) + tx) / float(n - 1)
            yy = (float(cell // (n - 1)) + ty) / float(n - 1)
            band = wp.clamp((yy - 0.525) * 100.0, 0.0, 1.0)
            seam = wp.exp(-wp.abs(yy - 0.522) * 135.0)
            gain = 0.975 + 0.045 * band - 0.127 * seam
            color = wp.vec3(0.915, 0.982, 0.15 + 0.08 * band) * gain * exposure * weave
            if xx < 0.088 and yy > 0.17 and yy < 0.285:
                color = wp.vec3(0.91, 0.91, 0.88) * exposure
                if xx > 0.022 and xx < 0.073 and yy > 0.211 and yy < 0.243:
                    color = wp.vec3(0.83, 0.50, 0.40)
    if finger:
        # Smooth near-field shadow follows the tip, independent of a grasp flag.
        dist = wp.length(eye + t * ray - tip[cam])
        color *= 1.0 - 0.51 * wp.exp(-dist * dist / 0.00125)
    if not finger:
        frac = wp.clamp((0.042 - v) / 0.57, 0.0, 1.0)
        inside = gap[cam] * 2.55 * (1.0 + 0.54 * frac) + 0.007
        span = 0.039 + 0.211 * frac * frac
        d = wp.abs(u) - inside
        if v <= 0.042 and v > -0.548 and d >= 0.0 and d < span:
            color = wp.vec3(0.082, 0.078, 0.073) * (0.85 + wp.abs(d / span - 0.48))
        if v < -0.54 and wp.abs(u) < 0.71:
            color = wp.vec3(0.109, 0.102, 0.112) * (0.72 + 0.3 * wp.sin(23.0 * u))
    else:
        center = 156.0 + float(hand) * 5.0
        top = 108.5 + float(hand) * 6.0
        frac = wp.clamp((py - top) / 92.0, 0.0, 1.0)
        x = wp.abs(px - center - 1.0 * frac)
        w = wp.min(54.0, 1000.0 * gap[cam])
        inner = 0.6 + 0.65 * w + frac * (0.4 + 0.24 * w)
        span = 8.0 + 13.0 * frac + 24.0 * frac * frac
        d = x - inner
        edge = wp.min(wp.min(d, span - d), wp.min(py - top, top + 92.0 - py))
        alpha = wp.clamp((edge + 0.8) / 1.6, 0.0, 1.0)
        shade = wp.vec3(0.092, 0.086, 0.080) * (0.79 + 0.22 * wp.abs(d / span - 0.48) + 0.32 * (1.0 - frac))
        color = (1.0 - alpha) * color + alpha * shade
        if py > top + 91.0 and d > 7.0 and d < 34.0:
            color = wp.vec3(0.067, 0.053, 0.053)
        if py > 214.0 and x < 115.0:
            color = wp.vec3(0.059, 0.050, 0.065) * (0.84 + 0.22 * wp.cos(px * 0.07))
    color *= wp.clamp((1.012 - rho) * 16.0, 0.028, 1.0)
    out[tid] = color


class Camera:
    """The only camera calibration retained is two constant transforms and intrinsics."""

    def __init__(self, geometry, mode, device, side=240):
        if mode not in MODES or side not in (240, 480):
            raise ValueError("unsupported camera")
        self.mode, self.side = mode, side
        self.device = torch.device(device)
        c = json.loads(Path(geometry).read_text())["cameras"]
        pair = [c[s] for s in ("left", "right")]
        key = "mean_tool_from_cam" if mode == "mean" else "tool_from_cam"
        self.r = torch.tensor([s[key] for s in pair], device=self.device, dtype=torch.float32)
        self.xyz = torch.tensor([s["tcp_in_cam"] for s in pair], device=self.device, dtype=torch.float32)
        self.lengths = [[s["distance_mm"] / 1000, math.atan2(0.095, 0.145), 0.0] for s in pair]
        self.flags = {"lens": 0, "fingers": 1, "cloth": 2, "table": 4, "full": 7, "mean": 7}.get(mode, 0)
        self.rays = (
            torch.from_numpy(np.stack([rays(s["lens"], side) for s in pair])).to(self.device).view(-1, 3)
        )
        if not torch.isfinite(self.rays).all() or not torch.allclose(
            self.r.mT @ self.r, torch.eye(3, device=self.device).expand(2, -1, -1), atol=1e-6
        ):
            raise ValueError("corrupt mount")

    def pose(self, tip, rotation):
        basis = rotation @ self.r
        eye = tip - (basis @ self.xyz[..., None]).squeeze(-1)
        return torch.cat((eye.unsqueeze(-2), basis.mT), -2)

    @torch.no_grad()
    def __call__(self, mesh, tip, rotation, width, side=240):
        b, n = mesh.shape[:2]
        if (
            side != self.side
            or mesh.shape != (b, n, n, 3)
            or tip.shape != (b, 2, 3)
            or rotation.shape != (b, 2, 3, 3)
            or width.shape != (b, 2)
        ):
            raise ValueError("incompatible wrist state")
        if (
            any(
                x.dtype != torch.float32 or x.device != self.device or not torch.isfinite(x).all()
                for x in (mesh, tip, rotation, width)
            )
            or not ((width >= 0) & (width <= 0.088)).all()
        ):
            raise ValueError("invalid inputs")
        if self.mode in ("base", "distance"):
            return wrist(
                mesh, tip, rotation, width, side=side, mount=self.lengths if self.mode == "distance" else None
            )
        wp.init()
        idx = torch.arange(b, device=self.device)
        offsets = 4 * torch.stack([idx % 8, idx // 8, idx * 0], -1).to(mesh)
        ids = torch.arange(n * n, device=self.device).view(n, n)[:-1, :-1].reshape(-1)
        tris = ids[:, None] + ids.new_tensor([0, 1, n, n, 1, n + 1])
        vertices = (mesh.flatten(1, 2) + offsets[:, None]).reshape(-1, 3).contiguous()
        faces = (tris[None] + idx[:, None, None] * (n * n)).int().view(-1)
        pose = self.pose(tip, rotation).reshape(-1, 4, 3).contiguous()
        opening = width.flatten().contiguous()
        tips = tip.reshape(-1, 3).contiguous()
        out = mesh.new_empty((b * 2 * side * (side * 4 // 3), 3))
        if mesh.is_cuda:
            torch.cuda.synchronize(self.device)
        surface = wp.Mesh(
            points=wp.from_torch(vertices, dtype=wp.vec3), indices=wp.from_torch(faces, dtype=wp.int32)
        )
        wp.launch(
            _cast,
            dim=len(out),
            device=str(self.device),
            inputs=[
                surface.id,
                wp.from_torch(pose, dtype=wp.vec3),
                wp.from_torch(offsets, dtype=wp.vec3),
                wp.from_torch(self.rays, dtype=wp.vec3),
                wp.from_torch(opening),
                wp.from_torch(tips, dtype=wp.vec3),
                n,
                side,
                self.flags,
                wp.from_torch(out, dtype=wp.vec3),
            ],
        )
        wp.synchronize_device(str(self.device))
        return out.mul_(255).round_().clamp_(0, 255).byte().view(b, 2, side, side * 4 // 3, 3)

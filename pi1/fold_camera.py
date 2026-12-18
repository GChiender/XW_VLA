"""Synthetic wrist pair for HandUMI. The lens and mounts are estimates.

Input is a current scene only. Ray intersection uses the deformed triangles,
with a same-wrist silhouette for the two visible fingers. No other arm meshes.
A calibrated, fixed overhead RGB camera is available separately for controls.
"""

import torch
import warp as wp


@wp.kernel
def _camera(
    mesh: wp.uint64,
    pose: wp.array2d(dtype=wp.vec3),
    offsets: wp.array(dtype=wp.vec3),
    opening: wp.array(dtype=float),
    side: int,
    ncam: int,
    rgb: wp.array(dtype=wp.vec3),
):
    tid = wp.tid()
    width = side
    if ncam == 2:
        width = side * 4 // 3
    cam = tid // (width * side)
    frame = cam // ncam
    u = 2.0 * (float(tid % width) + 0.5) / float(width) - 1.0
    v = (float(side) - 2.0 * (float((tid // width) % side) + 0.5)) / float(width)
    rho = wp.sqrt(u * u + v * v)
    eye = pose[cam, 0]
    ray = pose[cam, 1]
    if ncam == 2:
        theta = rho * 1.69
        ray = wp.cos(theta) * ray + wp.sin(theta) * wp.normalize(u * pose[cam, 2] + v * pose[cam, 3])
    else:
        eye = eye + u * pose[cam, 2] + v * pose[cam, 3]
    ro = eye + offsets[frame]
    t = float(1.55)
    color = wp.vec3(0.115, 0.124, 0.15)
    if ray[2] > -0.06:
        color = wp.vec3(0.83, 0.84, 0.89)
    if ray[2] < -0.001:
        t0 = (-0.0015 - eye[2]) / ray[2]
        pt = eye + t0 * ray
        if t0 > 0.0 and wp.abs(pt[0]) <= 0.55 and wp.abs(pt[1] - 0.05) <= 0.325:
            t = wp.min(t, t0)
            wave = wp.sin(413.0 * pt[1] + 1.85 * wp.cos(53.0 * pt[1] + 16.0 * pt[0]))
            color = wp.vec3(0.744, 0.697, 0.596) * (0.985 + 0.022 * wave + 0.029 * wp.cos(151.0 * pt[1]))
    hit = wp.mesh_query_ray(mesh, ro, ray, t)
    if hit.result:
        p = eye + hit.t * ray
        normal = hit.normal
        if wp.dot(normal, ray) > 0.0:
            normal = -normal
        light = wp.normalize(wp.vec3(-0.26, 0.21, 1.0))
        exposure = 0.61 + 0.415 * wp.max(wp.dot(normal, light), 0.0)
        weave = 0.987 + 0.013 * wp.cos(p[0] * 1745.0) + 0.012 * wp.sin(p[1] * 1780.0)
        color = wp.vec3(0.915, 1.0, 0.075) * exposure * weave
    if ncam == 2:
        # Approximate visible finger taper in image space. Never used for contact.
        top = 0.042
        frac = wp.clamp((top - v) / 0.57, 0.0, 1.0)
        gap = opening[cam] * 2.55 * (1.0 + 0.54 * frac) + 0.007
        span = 0.039 + 0.211 * frac * frac
        d = wp.abs(u) - gap
        if v <= top and v > -0.548 and d >= 0.0 and d < span:
            color = wp.vec3(0.082, 0.078, 0.073) * (0.85 + wp.abs(d / span - 0.48))
        if v < -0.54 and wp.abs(u) < 0.71:
            color = wp.vec3(0.109, 0.102, 0.112) * (0.72 + 0.3 * wp.sin(23.0 * u))
        color = color * wp.clamp((1.0 - rho) * 12.0, 0.025, 1.0)
    rgb[tid] = color


def _render(p, pose, opening, side):
    b, n, m, d = p.shape
    cams = pose.shape[1]
    if (
        d != 3
        or n < 3
        or n != m
        or b < 1
        or not isinstance(side, int)
        or not 32 <= side <= 960
        or b * side**2 > 20_000_000
        or p.dtype != torch.float32
        or not torch.isfinite(p).all()
    ):
        raise ValueError("invalid render size or scene")
    wp.init()
    idx = torch.arange(b, device=p.device)
    offsets = 4 * torch.stack([idx % 8, idx // 8, idx * 0], -1).to(p)
    ids = torch.arange(n * n, device=p.device).view(n, n)[:-1, :-1].reshape(-1)
    tris = ids[:, None] + ids.new_tensor([0, 1, n, n, 1, n + 1])
    vertices = (p.flatten(1, 2) + offsets[:, None]).reshape(-1, 3).contiguous()
    faces = (tris[None] + idx[:, None, None] * (n * n)).int().view(-1)
    basis = pose.reshape(b * cams, 4, 3).contiguous()
    gaps = opening.flatten().contiguous()
    width = side * 4 // 3 if cams == 2 else side
    out = p.new_empty((b * cams * width * side, 3))
    if p.is_cuda:
        torch.cuda.synchronize(p.device)
    mesh = wp.Mesh(
        points=wp.from_torch(vertices, dtype=wp.vec3), indices=wp.from_torch(faces, dtype=wp.int32)
    )
    wp.launch(
        _camera,
        dim=len(out),
        device=str(p.device),
        inputs=[
            mesh.id,
            wp.from_torch(basis, dtype=wp.vec3),
            wp.from_torch(offsets, dtype=wp.vec3),
            wp.from_torch(gaps, dtype=wp.float32),
            side,
            cams,
            wp.from_torch(out, dtype=wp.vec3),
        ],
    )
    wp.synchronize_device(str(p.device))
    return out.mul_(255).round_().clamp_(0, 255).byte().view(b, cams, side, width, 3)


def wrist_pose(tip, rotation, mount=None):
    x, y, z = rotation.unbind(-1)
    eye = tip + 0.095 * x - 0.145 * z
    fwd = torch.nn.functional.normalize(0.145 * z - 0.095 * x, dim=-1)
    if mount is not None:
        # Per wrist (camera distance, elevation from tool axis, pitch adjustment).
        if len(mount) != 2:
            raise ValueError("need both mounts")
        dist, angle, cant = tip.new_tensor(mount).T[:, :, None]
        eye = tip + dist * (angle.sin() * x - angle.cos() * z)
        fwd = (angle + cant).cos() * z - (angle + cant).sin() * x
    up = torch.linalg.cross(y, fwd)
    return torch.stack([eye, fwd, y, up], -2)


@torch.no_grad()
def wrist(mesh, tip, rotation, width, side=240, *, mount=None):
    b = len(mesh)
    if (
        tip.shape != (b, 2, 3)
        or rotation.shape != (b, 2, 3, 3)
        or width.shape != (b, 2)
        or any(
            t.device != mesh.device or t.dtype != mesh.dtype or not torch.isfinite(t).all()
            for t in (tip, rotation, width)
        )
        or not ((width >= 0) & (width <= 0.088)).all()
        or side % 3
    ):
        raise ValueError("need calibrated poses, gripper widths and 4:3 frame")
    return _render(mesh, wrist_pose(tip, rotation, mount), width, side)


@torch.no_grad()
def overhead(mesh, side=384):
    # Telecentric table camera, one-metre field and optical axis at y=0.05 m.
    pose = mesh.new_tensor([[0.0, 0.05, 0.9], [0.0, 0.0, -1.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0]])
    return _render(mesh, pose.expand(len(mesh), 1, 4, 3), mesh.new_zeros(len(mesh)), side)[:, 0]

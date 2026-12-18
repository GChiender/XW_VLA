"""Batched ray rendering. The two gripper cameras translate with the jaws.
The fixed world camera is first. All dimensions are in metres. No display server.
"""

import torch
import warp as wp

VIEWS = ("body", "left_gripper", "right_gripper")


@wp.kernel
def _cast(
    mesh: wp.uint64,
    jaw: wp.array2d(dtype=wp.vec3),
    origins: wp.array(dtype=wp.vec3),
    palette: wp.array2d(dtype=wp.vec3),
    side: int,
    rgb: wp.array(dtype=wp.vec3),
):
    tid = wp.tid()
    frame = tid // (side * side * 3)
    cam = (tid // (side * side)) % 3
    x = 2.0 * (float(tid % side) + 0.5) / float(side) - 1.0
    y = 1.0 - 2.0 * (float((tid // side) % side) + 0.5) / float(side)
    eye = wp.vec3(0.34, -0.79, 0.81)
    target = wp.vec3(0.0, 0.0, 0.055)
    fov = float(0.388)
    if cam > 0:
        sign = float(2 * cam - 3)
        grip = jaw[frame, cam - 1]
        eye = grip + wp.vec3(sign * 0.135, -0.135, 0.238)
        target = grip + wp.vec3(-sign * 0.051, 0.043, -0.037)
        fov = 0.58
    direction = wp.normalize(target - eye)
    right = wp.normalize(wp.cross(direction, wp.vec3(0.0, 0.0, 1.0)))
    up = wp.cross(right, direction)
    ray = wp.normalize(direction + fov * (x * right + y * up))
    ro = eye + origins[frame]
    light = wp.normalize(palette[frame, 1])
    t = (-0.0015 - eye[2]) / ray[2]
    floor = eye + ray * t
    grain = wp.sin(485.0 * floor[1] + 2.3 * wp.sin(28.0 * floor[0] + 64.0 * floor[1]))
    color = wp.vec3(0.83, 0.78, 0.69) * (0.97 + 0.019 * grain + 0.025 * wp.cos(floor[1] * 150.0))
    if wp.abs(floor[0]) > 0.58 or wp.abs(floor[1]) > 0.44:
        color = wp.vec3(0.11, 0.155, 0.18)
    hit = wp.mesh_query_ray(mesh, ro, ray, wp.min(t, 2.8))
    if hit.result:
        t = hit.t
        # Vertex attributes are stored in the auxiliary 3-vector of the static mesh.
        uv = wp.mesh_eval_velocity(mesh, hit.face, hit.u, hit.v)
        n = hit.normal
        if wp.dot(ray, n) > 0.0:
            n = -n
        lambert = wp.max(wp.dot(light, n), 0.0)
        hue = palette[frame, 0]
        u = uv[0]
        v = uv[1]
        if uv[2] < 0.5:
            edge = wp.min(wp.min(u, 1.0 - u), wp.min(v, 1.0 - v))
            border = wp.abs(v - 0.5)
            if edge < 0.014 or wp.abs(border - 0.424) < 0.012 or wp.abs(border - 0.398) < 0.004:
                hue = wp.vec3(0.94, 0.96, 0.90)
            if edge < 0.005:
                hue = 0.66 * hue
            woven = 0.968 + 0.023 * wp.sin(u * 672.0) + 0.023 * wp.cos(v * 891.0)
            hue = hue * woven
        elif uv[2] < 1.5:
            hue = wp.vec3(0.12, 0.17, 0.21)
        elif uv[2] < 2.5:
            hue = wp.vec3(0.84, 0.87, 0.88)
        else:
            hue = wp.vec3(1.0, 0.47, 0.11)
        color = hue * (0.58 + 0.49 * lambert)
    p = ro + ray * t + light * 0.0005
    shadow = wp.mesh_query_ray(mesh, p, light, 1.1)
    if shadow.result:
        color = color * (0.65 + 0.2 * wp.min(shadow.t * 6.0, 1.0))
    rgb[tid] = color * palette[frame, 2][0]


def _geometry(p, g, closed):
    count, n = p.shape[:2]
    device = p.device
    ids = torch.arange(n * n, device=device).view(n, n)[:-1, :-1].flatten()
    faces = (ids[:, None] + ids.new_tensor([0, 1, n, n, 1, n + 1])).view(-1, 3)
    v, u = torch.meshgrid(
        torch.linspace(0, 1, n, device=device), torch.linspace(0, 1, n, device=device), indexing="ij"
    )
    attributes = torch.stack([u, v, torch.zeros_like(u)], -1).reshape(-1, 3)
    # Simple parallel jaws, housings and shafts. Visual geometry only.
    cube = p.new_tensor([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)])
    tris = ids.new_tensor(
        [
            [0, 1, 3],
            [0, 3, 2],
            [4, 6, 7],
            [4, 7, 5],
            [0, 2, 6],
            [0, 6, 4],
            [1, 5, 7],
            [1, 7, 3],
            [0, 4, 5],
            [0, 5, 1],
            [2, 3, 7],
            [2, 7, 6],
        ]
    )
    pieces = [p.flatten(1, 2)]
    all_faces = [faces]
    labels = [attributes]
    for i in range(2):
        width = torch.where(closed[:, i], 0.005, 0.022)
        for dx, z, half, material in [
            (-width, 0.021, (0.003, 0.009, 0.021), 1),
            (width, 0.021, (0.003, 0.009, 0.021), 1),
            (width * 0, 0.055, (0.033, 0.018, 0.015), 2),
            (width * 0, 0.073, (0.023, 0.016, 0.003), 3),
            (width * 0, 0.119, (0.015, 0.014, 0.043), 1),
        ]:
            origin = g[:, i].clone()
            origin[:, 0] += dx
            origin[:, 2] += z
            all_faces.append(tris + n * n + 8 * (len(pieces) - 1))
            pieces.append(origin[:, None] + cube * p.new_tensor(half))
            labels.append(p.new_tensor([0.0, 0.0, material]).expand(8, 3))
    verts = torch.cat(pieces, 1)
    idx = torch.arange(count, device=device)
    origins = 4 * torch.stack([idx % 16, idx // 16, torch.zeros_like(idx)], 1).to(p.dtype)
    vertices = (verts + origins[:, None]).reshape(-1, 3).contiguous()
    faces = (torch.cat(all_faces)[None] + idx[:, None, None] * verts.size(1)).to(torch.int32).flatten()
    return vertices, faces, torch.cat(labels).repeat(count, 1), origins


@torch.no_grad()
def render(scene, side=256, seed=409017, style_index=0):
    p = scene["positions"]
    b, t, n, cols, dim = p.shape
    if (
        n != cols
        or n < 3
        or dim != 3
        or not isinstance(side, int)
        or not 32 <= side <= 1024
        or not isinstance(style_index, int)
        or not 0 <= style_index < 10000
        or p.dtype != torch.float32
        or b * t == 0
        or b * t > 512
        or b * t * side * side > 20_000_000
    ):
        raise ValueError("invalid mesh, index or image batch; split into smaller groups")
    jaws, flags = scene["grippers"], scene["closed"]
    if (
        jaws.shape != (b, t, 2, 3)
        or flags.shape != (b, t, 2)
        or flags.dtype != torch.bool
        or jaws.dtype != p.dtype
        or not p.device == jaws.device == flags.device
        or not torch.isfinite(p).all()
        or not torch.isfinite(jaws).all()
    ):
        raise ValueError("mismatched gripper axes, device or values")
    g = scene["grippers"].reshape(b * t, 2, 3).contiguous()
    closed = scene["closed"].reshape(b * t, 2)
    verts, faces, attrs, origins = _geometry(p.flatten(0, 1), g, closed)
    colors = p.new_tensor([[0.06, 0.61, 0.63], [0.92, 0.34, 0.18], [0.25, 0.38, 0.78], [0.67, 0.25, 0.44]])
    generator = torch.Generator().manual_seed(seed)
    style = torch.rand(b + style_index, 3, 3, generator=generator)[style_index:].to(p.device)
    style[:, 0] = colors[(style[:, 0, 0] * 4).long()]
    style[:, 1, 0:2] = (style[:, 1, 0:2] - 0.5) * 1.5
    style[:, 1, 2] = 1
    style[:, 2, 0] = 0.91 + style[:, 2, 0] * 0.18
    palette = style.repeat_interleave(t, 0)
    dev = str(p.device)
    wp.init()
    if p.is_cuda:
        torch.cuda.synchronize(p.device)
    mesh = wp.Mesh(
        points=wp.from_torch(verts, dtype=wp.vec3),
        indices=wp.from_torch(faces, dtype=wp.int32),
        velocities=wp.from_torch(attrs, dtype=wp.vec3),
    )
    out = p.new_empty((b * t * 3 * side * side, 3))
    wp.launch(
        _cast,
        dim=out.size(0),
        device=dev,
        inputs=[
            mesh.id,
            wp.from_torch(g, dtype=wp.vec3),
            wp.from_torch(origins, dtype=wp.vec3),
            wp.from_torch(palette, dtype=wp.vec3),
            side,
            wp.from_torch(out, dtype=wp.vec3),
        ],
    )
    wp.synchronize_device(dev)
    return out.mul_(255).round_().clamp_(0, 255).byte().view(b, t, 3, side, side, 3)

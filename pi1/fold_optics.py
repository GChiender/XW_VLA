"""A separate camera hypothesis for the unassisted policy study.

Depth and width come from the current gripper kinematics only. The smooth
attenuation approximates near-field shading, not measured light transport.
"""

import torch

MODES = ("base", "fingers", "shade", "both")


@torch.no_grad()
def expose(rgb, tip, width, mode):
    n = len(rgb)
    if (
        mode not in MODES
        or n == 0
        or rgb.shape != (n, 2, 240, 320, 3)
        or rgb.dtype != torch.uint8
        or tip.shape != (n, 2, 3)
        or width.shape != (n, 2)
        or any(
            a.device != rgb.device or a.dtype != torch.float32 or not a.isfinite().all() for a in (tip, width)
        )
        or not ((width >= 0) & (width <= 0.088)).all()
    ):
        raise ValueError("invalid two-wrist image or pose")
    if mode == "base":
        return rgb
    y = torch.arange(240, device=rgb.device)[:, None] - 119.5
    x = (torch.arange(320, device=rgb.device) - 159.5).abs()
    pixels = rgb.float()
    if mode in ("shade", "both"):
        height = tip[:, :, 2, None, None].clamp_min(0.0)
        density = torch.exp(-0.5 * ((x / 38).square() + ((y - 25) / 27).square()))
        gain = 1.0 - 0.76 * density * torch.exp(-height / 0.040)
        pixels *= gain[..., None]
    if mode in ("fingers", "both"):
        # Broaden the silhouette around the old tip, preserving its proximal taper.
        u = ((y + 6.72) / 91.2).clamp(0.0, 1.0)
        inside = 160 * (width[:, :, None, None] * 2.55 * (1 + 0.54 * u) + 0.007)
        depth = x - inside
        span = 160 * (0.039 + 0.211 * u.square()) + 7.75 * (1.0 - u)
        top = tip.new_tensor([-10.0, -5.0])[:, None, None]
        dist = torch.minimum(depth, span - depth).minimum(y - top).minimum(87.7 - y)
        alpha = ((dist + 1.5) / 3.0).clamp(0.0, 1.0)
        finger = 24.0 + 5.0 * torch.cos(depth.clamp_min(0.0) / span * 3.14159265)
        pixels = torch.lerp(pixels, finger[..., None], alpha[..., None])
    return pixels.round().clamp(0.0, 255.0).to(torch.uint8)


def camera(mesh, tip, rotation, width, side=240, *, mode):
    from pi1.fold_camera import wrist

    return expose(wrist(mesh, tip, rotation, width, side=side), tip, width, mode)

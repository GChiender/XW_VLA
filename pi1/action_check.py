"""Analytic checks for the local 16x16 renderer, not a hardware safety module."""

import torch


def _spots(rgb):
    markers = rgb[:, [0, 2]]
    grid = torch.arange(16, dtype=rgb.dtype, device=rgb.device)
    xy = torch.stack([(markers.sum(2) * grid).sum(2), (markers.sum(3) * grid).sum(2)], dim=2)
    points = (xy / markers.sum((2, 3))[:, :, None].clamp_min(1e-8) - 7.5) / 6
    seen = torch.isfinite(rgb).all((1, 2, 3)) & (markers.amax((2, 3)) > 0.15).all(1)
    return points, seen


def peak_spots(rgb):
    """Fit the log of a separable positive Gaussian near each observed maximum.

    The simulated markers have no additive background. This estimator should
    not be applied to raw camera data without a new image formation model.
    """
    markers = rgb[:, [0, 2]]
    profiles = torch.stack([markers.amax(2), markers.amax(3)], dim=2)
    peak = profiles.argmax(-1)
    last = 15 - profiles.flip(-1).argmax(-1)
    # A half-pixel centre may tie at two neighbours. Wider or split maxima
    # cannot be a single separable Gaussian in the local rendering model.
    shape_ok = (last < 15) & ((last - peak) <= 1)
    maximum = markers.amax((2, 3), keepdim=True)
    rectangular = (markers == maximum).sum((2, 3)) == (last - peak + 1).prod(2)
    idx = peak[..., None] + torch.arange(-1, 2, device=rgb.device)
    samples = profiles.gather(-1, idx.clamp(0, 15))
    left, top, right = samples.clamp_min(1e-12).log().unbind(-1)
    curvature = 2 * top - left - right
    offset = (right - left) / (2 * curvature.clamp_min(1e-8))
    usable = shape_ok & (peak > 0) & (curvature > 1e-4) & (offset.abs() <= 0.5001)
    usable &= (samples > 0).all(-1) & (samples[..., 1] > 0.15)
    valid = torch.isfinite(rgb).all((1, 2, 3)) & usable.all((1, 2)) & rectangular.all(1)
    return (peak + offset - 7.5) / 6, valid


def quantized_spots(rgb):
    """Enclose possible centres for this renderer's exact sigma=0.9 and 8-bit rounding.

    On each axis the log ratio of Gaussian intensities at i and j fixes
    the centre. Intersect the allowed intervals from all pixel pairs.
    """
    markers = rgb[:, [0, 2]]
    profiles = torch.stack([markers.amax(2), markers.amax(3)], dim=2)
    low = (profiles - 0.5 / 255).clamp_min(0).log()
    high = (profiles + 0.5 / 255).clamp(0, 1).log()
    i, j = torch.triu_indices(16, 16, 1, device=rgb.device)
    middle = (i + j) * 0.5
    scale = 0.9**2 / (j - i)
    lower = (middle + scale * (low[..., j] - high[..., i])).amax(-1)
    upper = (middle + scale * (high[..., j] - low[..., i])).amin(-1)
    # Expand outwards to account for float32 arithmetic in the renderer and logs.
    lower, upper = lower - 6e-6, upper + 6e-6
    centre = ((lower + upper) * 0.5 - 7.5) / 6
    error = (upper - lower).norm(dim=-1) / 12 + 1e-6
    good = (profiles.amax(-1) > 0.15) & (lower <= upper) & (lower > 0) & (upper < 15)
    valid = torch.isfinite(rgb).all((1, 2, 3)) & good.all((1, 2))
    return centre, valid, error


def _clear(state, steps, obstacle, radius=0.18):
    # Work in the local simulator's normalized XY units. Check the entire segment.
    ratio = ((obstacle - state) * steps).sum(-1) / steps.square().sum(-1).clamp_min(1e-8)
    closest = state + ratio.clamp(0, 1).unsqueeze(-1) * steps
    return (obstacle - closest).norm(dim=-1) > radius


def _select(state, command, target, reroute, estimate, radius=0.18):
    points, valid = estimate
    valid &= torch.isfinite(command).all(1) & torch.isfinite(state).all(1) & ((target == 0) | (target == 1))
    other = torch.where(target[:, None] == 0, points[:, 1], points[:, 0])
    step = (state + command * 0.5).clamp(-1, 1) - state
    clear = _clear(state, step, other, radius)
    result = torch.where((valid & clear)[:, None], command, 0.0)
    blocked = valid & ~clear
    if reroute and blocked.any():
        # Test sixteen short translations around just the vetoed commands.
        # A clipped boundary must not turn a blocked command into a zero-step winner.
        start = state[blocked, None]
        goal = torch.where(target[blocked, None] == 0, points[blocked, 0], points[blocked, 1])
        theta = torch.arange(16, device=state.device) * torch.pi / 8
        options = 0.20 * torch.stack([theta.cos(), theta.sin()], dim=-1)
        ends = start + options
        required = radius[blocked, None] if torch.is_tensor(radius) else radius
        candidate = _clear(start, options, other[blocked, None], required) & (ends.abs() <= 1).all(-1)
        cost = (goal[:, None] - ends).norm(dim=-1).masked_fill(~candidate, float("inf"))
        best = options[cost.argmin(1)]
        result[blocked] = torch.where(candidate.any(1)[:, None], best * 2, 0.0)
    return result


def check_path(rgb, state, command, target):
    """Hold one tick on a predicted non-target crossing or missing evidence."""
    return _select(state, command, target, False, _spots(rgb))


def detour(rgb, state, command, target):
    """Keep valid actions; replace a rejected one only if a short alternative passes."""
    return _select(state, command, target, True, _spots(rgb))


def peak_detour(rgb, state, command, target):
    """Use the subpixel estimator with a small floating-point allowance."""
    return _select(state, command, target, True, peak_spots(rgb), 0.180001)


def quantized_detour(rgb, state, command, target):
    """Use a separate radius for each observed non-target marker."""
    xy, valid, error = quantized_spots(rgb)
    margin = torch.where(target == 0, error[:, 1], error[:, 0])
    return _select(state, command, target, True, (xy, valid), 0.18 + margin)


def verify_item(rgb, target):
    """Accept a single visible held colour matching the intended command."""
    visible = (rgb[:, [0, 2]] - rgb[:, 1:2]).amax((2, 3)) > 0.15
    return torch.isfinite(rgb).all((1, 2, 3)) & (visible.sum(1) == 1) & (visible.long().argmax(1) == target)

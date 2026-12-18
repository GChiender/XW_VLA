"""Offline towel commands. Ground truth is confined to demonstration generation and scoring."""

import torch

from pi1.cloth4090 import LENGTH, WIDTH, _trajectory


def commands(scene):
    """In each arm: world XYZ in metres, then closed=1. Valid targets look ahead one frame."""
    p, c = scene["grippers"], scene["closed"]
    if (
        p.ndim != 4
        or p.shape[2:] != (2, 3)
        or c.shape != p.shape[:-1]
        or c.dtype != torch.bool
        or not p.is_floating_point()
        or not torch.isfinite(p).all()
        or (p[..., 2] < 0).any()
        or p.size(1) < 2
    ):
        raise ValueError("invalid trajectory")
    state = torch.cat([p, c[..., None]], -1).flatten(-2)
    target = torch.zeros_like(state)
    target[:, :-1] = state[:, 1:]
    valid = torch.ones_like(state[..., 0], dtype=torch.bool)
    valid[:, -1] = False
    return state, target, valid


def miss(scene):
    closed = scene["closed"].clone()
    closed[..., 1] = False
    return dict(grippers=scene["grippers"], closed=closed)


def sightline(image, *, luminance=False, check_support=False):
    """Back-project saturated cloth in the fixed body RGB with jaws parked, assuming flat initial cloth."""
    import numpy as np
    import cv2

    h, w, _ = image.shape
    if h != w or image.dtype != np.uint8:
        raise ValueError("expected square uint8 RGB")
    rgb = image.astype(np.float32)
    if luminance:
        # Only for this calibrated setup: dark surround, mid-tone textile, pale desk.
        # Deterministic one-dimensional Lloyd iteration over a 256-bin histogram.
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        hist = np.bincount(gray.ravel(), minlength=256)
        bins = np.arange(256)
        present = bins[hist > 0]
        if len(present) < 3:
            return None
        centers = np.linspace(present[0], present[-1], 3)
        for _ in range(12):
            labels = np.abs(bins[:, None] - centers).argmin(1)
            sizes = np.bincount(labels, weights=hist, minlength=3)
            if (sizes == 0).any():
                return None
            nxt = np.bincount(labels, weights=hist * bins, minlength=3) / sizes
            if np.array_equal(centers, nxt):
                break
            centers = nxt
        foreground = labels[gray] == 1
    else:
        foreground = rgb.max(-1) - rgb.min(-1) > 55
    y, x = np.nonzero(foreground)
    if len(x) < 100:
        return None
    eye = np.array([0.34, -0.79, 0.81])
    forward = np.array([0.0, 0.0, 0.055]) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rays = forward + 0.388 * (
        (2 * (x[:, None] + 0.5) / w - 1) * right + (1 - 2 * (y[:, None] + 0.5) / h) * up
    )
    points = eye - rays * (eye[2] / rays[:, 2:])
    rect = cv2.minAreaRect(np.ascontiguousarray(points[:, :2], dtype=np.float32))
    sides = sorted(rect[1])
    if not (0.30 < sides[0] < 0.38 and 0.41 < sides[1] < 0.50):
        return None
    angle = np.deg2rad(rect[2] - (90 if rect[1][0] > rect[1][1] else 0))
    if check_support:
        # Conservative spatial support: reject any completely unseen sixth of the
        # rectangle along either axis, even if the bounding box still looks valid.
        co, si = np.cos(angle), np.sin(angle)
        uv = (points[:, :2] - rect[0]) @ np.array([[co, -si], [si, co]]) / np.array([WIDTH, LENGTH])
        cells = np.floor((uv + 0.5) * 6).astype(int)
        cells = cells[((cells >= 0) & (cells < 6)).all(1)]
        if len(np.unique(cells[:, 0] * 6 + cells[:, 1])) != 36:
            return None
    return [*rect[0], float(angle)]


def plan(poses, steps):
    """Known rectangle, unknown planar pose. Recover the two near corners and their opposite pair."""
    x, y, yaw = poses.unbind(1)
    vx = torch.stack([yaw.cos(), yaw.sin()], -1) * WIDTH / 2
    vy = torch.stack([-yaw.sin(), yaw.cos()], -1) * LENGTH / 2
    center = torch.stack([x, y], -1)
    points = torch.stack([center - vx - vy, center + vx - vy, center - vx + vy, center + vx + vy], 1)
    g, c = _trajectory(torch.nn.functional.pad(points, (0, 1)), 2, steps)
    return dict(grippers=g, closed=c)


def initial_camera(scene):
    # Do not reveal actual grasp locations through gripper placement.
    p = scene["positions"][:, :1]
    park = p.new_tensor([[-0.80, -0.5, 0.25], [0.80, -0.5, 0.25]]).expand(len(p), 1, 2, 3).clone()
    return dict(positions=p, grippers=park, closed=torch.zeros_like(park[..., 0], dtype=torch.bool))

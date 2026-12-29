"""Independent, post-hoc Numpy contact and end-shape witness. No controller imports."""

import numpy as np


def contact(state, tip, mesh):
    b, n = state.shape[:2]
    jaw = tip.astype(np.float64)
    jaw[..., 2] = np.maximum(jaw[..., 2], 0)
    before = mesh[:, np.r_[0, 0 : n - 1], 0][:, :, [0, -1]].astype(np.float64)
    distance = np.linalg.norm(jaw - before, axis=-1)
    width = state[..., [7, 15]]
    closed = np.zeros((b, n, 2), bool)
    held = np.zeros_like(closed)
    for frame in range(n):
        closed[:, frame] = (width[:, frame] <= 0.007) | ((width[:, frame] < 0.012) & closed[:, frame - 1])
    for i in range(b):
        for hand in range(2):
            c = closed[i, :, hand]
            start = np.flatnonzero(c & ~np.r_[False, c[:-1]])
            release = np.flatnonzero(~c & np.r_[False, c[:-1]])
            for t in start:
                if distance[i, t, hand] > 0.009:
                    continue
                delta = mesh[i, max(t - 1, 0)].astype(np.float64) - before[i, t, hand]
                blocks = (np.hypot(delta[..., 0], delta[..., 1]) < 0.009) & (delta[..., 2] >= 0.001)
                blocks[:2, slice(-2, None) if hand else slice(2)] = False
                if not blocks.any():
                    later = release[release > t]
                    held[i, t : later[0] if len(later) else n, hand] = True
    return held


def final_shape(mesh):
    half = mesh.shape[1] // 2
    xy = mesh[..., :2].astype(np.float64)
    delta = (xy[:, :half] - xy[:, ::-1][:, :half]) * 1000
    gap = np.hypot(delta[..., 0], delta[..., 1])
    return gap.mean((1, 2)), gap[:, 0, [0, -1]]


def verify_rows(t, rows):
    held = contact(t["state"], t["tip"], t["mesh"])
    if not np.array_equal(held, t["held"]):
        raise ValueError("independent contact does not match the recorded state")
    if not np.array_equal(held.all(-1).any(-1), [r["both"] for r in rows]):
        raise ValueError("unmatched overlapping attachments")
    mean, corners = final_shape(t["mesh"][:, -1])
    delta = np.abs(mean - [r["pair_mm"] for r in rows])
    ends = np.abs(corners - [r["corner_mm"] for r in rows])
    # The torch metrics were calculated in float32. Retain actual errors in mm.
    np.testing.assert_array_max_ulp(
        mean.astype(np.float32), np.array([r["pair_mm"] for r in rows], np.float32), maxulp=8
    )
    np.testing.assert_array_max_ulp(
        corners.astype(np.float32), np.array([r["corner_mm"] for r in rows], np.float32), maxulp=8
    )
    return dict(
        frames=int(held.shape[0] * held.shape[1]),
        max_gap_delta_mm=float(delta.max()),
        max_corner_delta_mm=float(ends.max()),
        attached_frames=int(held.sum()),
    )

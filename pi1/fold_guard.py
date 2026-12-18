"""Post-study, offline gate at the end of a deliberate 14 mm verification move.

A pause withholds the *pair* of corrective decisions. There is no device API,
timeout policy, or decision on what to do after this block in this diagnostic.
"""

import torch


def authorize(previous, current, proposed, visible):
    if (
        previous.shape != current.shape
        or current.ndim != 5
        or current.shape[1:] != (2, 240, 320, 3)
        or previous.dtype != torch.uint8
        or current.dtype != torch.uint8
        or current.size(0) == 0
        or proposed.shape != current.shape[:2]
        or proposed.shape != visible.shape
        or proposed.dtype != torch.bool
        or visible.dtype != torch.bool
        or any(x.device != current.device for x in (previous, proposed, visible))
    ):
        raise ValueError("expected paired wrist images and boolean per-hand choices")
    # Only at the known inspection instant. A still view while stationary
    # cannot be diagnosed this way.
    old = previous[:, :, 72:168, 112:208].to(torch.int16)
    now = current[:, :, 72:168, 112:208].to(torch.int16)
    red, green, blue = now.unbind(-1)
    yellow = (
        (red > 100) & (green > 110) & (green - blue > 74) & (red - blue > 60) & ((red - green).abs() < 82)
    )
    colour = yellow.sum((-1, -2))
    changed = ((now - old).abs().amax(-1) > 12).sum((-1, -2))
    good = visible & (colour >= 200) & (colour <= 96 * 96 - 200) & (changed >= 80)
    # A small probe should preserve which parent frame a wrist resembles.
    # Compare the two possible assignments jointly instead of using brightness.
    duplicate = ((now[:, 0] - now[:, 1]).abs().amax(-1) > 12).sum((-1, -2)) < 80
    swap_change = ((now - old.flip(1)).abs().amax(-1) > 12).sum((-1, -2))
    crossed = swap_change.sum(1) < changed.sum(1)
    pause = ~good.all(-1) | duplicate | crossed
    return dict(
        pause=pause,
        retry=proposed & ~pause[:, None],
        good=good,
        yellow=colour,
        changed=changed,
        duplicate=duplicate,
        crossed=crossed,
    )

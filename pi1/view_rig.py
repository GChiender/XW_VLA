"""Simulator-only second projection and camera faults. Physical outcomes stay unchanged."""

import torch

from .multiview import Window
from .recall_data import Scene


def side_scene(scene):
    # A second affine projection of the same latent path. This is not a calibrated 3D camera.
    centre = scene.centre.clone()
    centre[:, 0] = 15 - centre[:, 0]
    centre[:, 1] += 1.4
    x, y = scene.path.unbind(-1)
    path = torch.stack([-0.82 * x + 0.14 * y, 0.96 * y], dim=-1)
    return Scene(centre, path, 0.94 * scene.gain)


def render_exit(scene, colour, visible, active, step, *, condition):
    """Apply interventions to raw camera pixels before the controller can access either image."""
    cameras = scene, side_scene(scene)
    fall = torch.stack([s.clip(colour, reverse=True) for s in cameras], 2)
    blank = fall[:, :1].expand_as(fall)
    rgb = torch.where(visible[:, None, None, None, None, None], fall, blank)
    arrival = torch.arange(6)[None, :, None].expand(len(colour), -1, 2).clone()
    if condition in ("front_hidden", "side_hidden", "mixed", "hidden", "copy_hidden"):
        slot = int(condition == "side_hidden")
        if condition == "mixed":
            slot = torch.arange(len(colour)) % 2
        row = torch.arange(len(colour))
        rgb[row, :, slot] = blank[row, :, slot]
        if condition == "hidden":
            rgb[:, :, 1] = blank[:, :, 1]
        if condition == "copy_hidden":
            rgb[:, :, 1] = rgb[:, :, 0]
    elif condition == "skew":
        # Lagged payload with a falsely current timestamp. Keep the neutral window boundary.
        rgb[:, 1:5, 1] = rgb[:, :4, 1].clone()
    elif condition == "frozen":
        rgb[:, 1:5, 0] = blank[:, 1:5, 0]
        rgb[:, 1:5, 1] = rgb[:, :1, 1].clone()
    elif condition == "copy_clear":
        rgb[:, :, 1] = rgb[:, :, 0]
    elif condition == "split":
        rgb[:, 3:5, 0] = blank[:, 3:5, 0]
        rgb[:, 1:3, 1] = blank[:, 1:3, 1]
    elif condition in ("blackout", "front_black"):
        rgb[:, 1:5, : 2 if condition == "blackout" else 1] = 0
    elif condition == "front_offline":
        arrival[:, 1:5, 0] = -1
        rgb[:, 1:5, 0] = 0
    elif condition in ("delay1", "delay2", "delay3", "late_clear"):
        if condition != "late_clear":
            rgb[:, :, 0] = blank[:, :, 0]
        arrival[:, :, 1] += 1 if condition == "late_clear" else int(condition[-1])
    elif condition in ("front_turn", "side_turn", "false_front", "false_side"):
        # Matched counterfactuals. First window identical even when the true outcome differs.
        if step == 0:
            slot = int(condition in ("side_turn", "false_front"))
            rgb = fall.clone()
            rgb[:, :, slot] = fall[:, [0, 1, 2, 2, 1, 5], slot] if "turn" in condition else blank[:, :, slot]
    elif condition == "wrong_colour":
        rgb[:, :, 1] = rgb[:, :, 1].flip(2)
    elif condition in ("outside", "retreat"):
        if condition == "retreat":
            rgb = fall[:, [0, 1, 2, 2, 1, 5]]
        else:
            rgb = torch.stack([s.clip(colour, reverse=True, outside=1) for s in cameras], 2)
    elif condition != "clear":
        raise ValueError("unknown camera condition")
    return Window(torch.where(active[:, None, None, None, None, None], rgb, blank), arrival)

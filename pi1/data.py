"""Two-stage, visually grounded tabletop task. Coordinates are normalized XY."""

import torch
from torch import Tensor


def render(objects: Tensor, cursor: Tensor) -> Tensor:
    """[batch,2,xy], [batch,time,xy] -> RGB frames (red, cursor, blue)."""
    b, t, _ = cursor.shape
    markers = objects[:, None].expand(b, t, 2, 2)
    xy = torch.cat([markers[:, :, :1], cursor[:, :, None], markers[:, :, 1:]], 2)
    grid = torch.arange(16, device=cursor.device)
    delta = grid - (7.5 + 6 * xy[..., None])
    g = torch.exp(-0.5 * (delta / 0.9).square())
    return g[..., 1, :, None] * g[..., 0, None, :]


def goal_xy(objects, goal, phase):
    idx = goal ^ phase
    return objects[torch.arange(len(idx), device=idx.device), idx]


def observe(images, state, goal, phase):
    # images [batch,history,view,channel,height,width], from oldest to newest.
    return dict(images=images, state=state, goal=goal, memory=phase, metadata=state.new_ones(len(state), 2))


def scene(size, device):
    xy = torch.rand(size, 3, 2, device=device) * 1.9 - 0.95
    # Avoid ambiguous double hits when both objects overlap.
    close = (xy[:, 0] - xy[:, 1]).norm(dim=1) < 0.65
    alt = torch.where(xy[:, 0] > 0, -0.7, 0.7)
    xy[:, 1] = torch.where(close[:, None], alt, xy[:, 1])
    goal = torch.randint(2, (size,), device=device)
    return xy[:, :2], xy[:, 2], goal


def batch(size, device="cpu", clean=False):
    objects, state, goal = scene(size, device)
    phase = torch.randint(2, (size,), device=device)
    target = goal_xy(objects, goal, phase)
    # Vary the past independently of the next action. No targets in the inputs.
    past = torch.rand_like(state) * 2 - 1
    alpha = torch.linspace(0, 1, 6, device=device)[None, :, None]
    history = render(objects, torch.lerp(past[:, None], state[:, None], alpha))
    obs = observe(history[:, :, None], state, goal, phase)
    bad = torch.rand(size, 1, device=device) < (0.0 if clean else 0.25)
    destination = torch.where(bad, state, target)
    # Four bounded increments. One action unit moves the cursor by half a unit.
    actions = ((destination - state) / 2)[:, None].expand(-1, 4, -1)
    future = render(objects, torch.stack([(destination + state) / 2, destination], 1))
    hit = (destination - target).norm(dim=-1) <= 0.18
    done = hit & phase.bool()
    next_phase = (phase + hit.long()).clamp(max=1)
    next_images = torch.cat([history[:, 1:], future[:, -1:]], dim=1)
    next_obs = observe(next_images[:, :, None], destination, goal, next_phase)
    delta = target - state
    axis = delta.abs().argmax(1)
    motion = axis * 2 + (delta.gather(1, axis[:, None]).squeeze(1) > 0).long()
    points = torch.stack([objects[:, 0], state, objects[:, 1]], dim=1)
    return dict(
        obs=obs,
        next_obs=next_obs,
        task=goal ^ phase,
        motion=motion,
        actions=actions,
        future=future,
        points=points,
        reward=torch.where(hit, 0.5, -0.4),
        done=done,
    )

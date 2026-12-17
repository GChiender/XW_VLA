"""Render a short traverse across a box opening or past its outside edge.

Each trajectory has a blank frame at either end. Stored objects are occluded.
Red and blue are replenishable. No occupancy or event ID is drawn into the RGB.
"""

from dataclasses import dataclass

import torch


@dataclass
class Scene:
    centre: torch.Tensor
    path: torch.Tensor
    gain: torch.Tensor

    @classmethod
    def sample(cls, n, rng, *, shift=0.0, vertical_range=0.65):
        def jitter(*shape):
            return torch.rand(*shape, generator=rng) * 2 - 1

        centre = 7.5 + jitter(n, 2) * torch.tensor([0.65, vertical_range])
        centre[:, 1] += jitter(n).sign() * shift
        # XY offset at each visible timestep. The middle move crosses the rim.
        x = jitter(n, 1) * 1.4 + jitter(n, 4) * 0.35
        y = torch.tensor([-4.6, -1.6, 1.6, 4.6]) + jitter(n, 4) * 0.35
        return cls(centre, torch.stack((x, y), -1), 0.87 + 0.12 * jitter(n))

    def frames(self, colour, times, *, reverse=False, outside=0):
        """times is [B,T], 0..5. A reversed path uses exactly the same images."""
        reverse = torch.as_tensor(reverse).expand(len(colour))
        t = torch.where(reverse[:, None], 5 - times, times)
        moving = (t > 0) & (t < 5)
        offsets = self.path[torch.arange(len(colour))[:, None], (t - 1).clamp(0, 3)].clone()
        side = torch.as_tensor(outside).expand(len(colour))
        offsets[:, :, 0] = torch.where(
            side[:, None] != 0, 5.4 * side[:, None] + 0.25 * offsets[:, :, 0], offsets[:, :, 0]
        )
        grid = torch.arange(16)
        x = grid[None, None, :] - self.centre[:, None, 0, None]
        y = grid[None, None, :] - self.centre[:, None, 1, None]
        rim = (x.abs() <= 3.2)[:, :, None, :] & (y.abs() <= 0.7)[:, :, :, None]
        dx = x - offsets[:, :, 0:1]
        dy = y - offsets[:, :, 1:2]
        blob = torch.exp(-(dx[:, :, None, :].square() + dy[:, :, :, None].square()) / 1.6)
        channels = torch.eye(3)[2 * colour]
        signal = blob * moving[:, :, None, None] * self.gain[:, None, None, None]
        rgb = 0.035 + 0.34 * rim[:, :, None] + signal[:, :, None] * channels[:, None, :, None, None]
        return rgb.clamp_max(1.0), offsets

    def clip(self, colour, **kwargs):
        return self.frames(colour, torch.arange(6).expand(len(colour), -1), **kwargs)[0]


def train_batch(n, rng, vertical_range=0.65):
    scene = Scene.sample(n, rng, vertical_range=vertical_range)
    colour = torch.randint(2, (n,), generator=rng)
    reverse = torch.rand(n, generator=rng) < 0.5
    side = (torch.randint(2, (n,), generator=rng) * 2 - 1) * (torch.rand(n, generator=rng) < 0.25)
    # Oversample actual crossings, retaining blank, partial and stationary transitions.
    t = torch.tensor([0, 1, 2, 2, 2, 2, 3, 4, 5])[torch.randint(9, (n,), generator=rng)]
    times = (t[:, None] + torch.arange(2)).clamp_max(5)
    times[:, 1] = torch.where(torch.rand(n, generator=rng) < 0.1, t, times[:, 1])
    rgb, xy = scene.frames(colour, times, reverse=reverse, outside=side)
    # Supervise next occupancy for both possible prior values of each independent bit.
    # Neither the prior nor the event labels enter the visual encoder.
    targets = torch.tensor([0.0, 1.0]).expand(n, 2, 2).clone()
    crossed = (times[:, 0] == 2) & (times[:, 1] == 3) & (side == 0)
    targets[crossed, colour[crossed]] = (~reverse[crossed])[:, None].float()
    visible = (times > 0).all(1) & (times < 5).all(1)
    # Toy actuator command is the 2D offset of the moving object, scaled to 4 px.
    motion = (xy[:, 1] - xy[:, 0]) / 4
    return rgb, targets, motion, visible

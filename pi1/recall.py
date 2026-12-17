"""Small, causal two-colour visual memory. All data is synthetic."""

import torch


def advance(bits, gates):
    """0 keeps the previous bit, 1 writes presence, 2 writes absence."""
    return torch.where(gates == 0, bits, gates == 1)


class VisualMemory(torch.nn.Module):
    """Predict a per-colour keep/write/erase gate solely from two RGB images."""

    def __init__(self):
        super().__init__()
        nn = torch.nn
        self.encoder = nn.Sequential(
            nn.Conv2d(6, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(24 * 4 * 4, 64),
            nn.SiLU(),
        )
        self.gates = nn.Linear(64, 6)
        self.motion = nn.Linear(64, 2)

    def forward(self, pairs):
        features = self.encoder(pairs.flatten(1, 2))
        return self.gates(features).reshape(-1, 2, 3), self.motion(features)

    @torch.no_grad()
    def read(self, frames, bits=None):
        """Return the two bits after each frame. Supply the last frame again across calls."""
        if frames.ndim != 5 or frames.shape[1] < 1 or frames.shape[2:] != (3, 16, 16):
            raise ValueError("expected [batch, time >= 1, 3, 16, 16]")
        if bits is None:
            bits = frames.new_zeros(len(frames), 2, dtype=torch.bool)
        if bits.shape != (len(frames), 2) or bits.dtype != torch.bool:
            raise ValueError("expected two boolean memory bits per row")
        states = [bits]
        for t in range(1, frames.shape[1]):
            logits, _ = self(frames[:, t - 1 : t + 1])
            bits = advance(bits, logits.argmax(-1))
            states.append(bits)
        return torch.stack(states, dim=1)


def centre_on_rim(frames):
    """Toy camera calibration using only a neutral bright lip on a dark background.

    Estimate each frame's vertical offset independently. Pad with its background
    minimum, never roll opposite edges into view. No detected lip means no shift.
    """
    height = frames.size(-2)
    rows = torch.arange(height, device=frames.device)
    white = frames.amin(dim=2) > 0.2
    count = white.sum((-2, -1))
    y = (white.sum(-1) * rows).sum(-1) / count.clamp_min(1)
    offset = (y - (height - 1) / 2).round().long().masked_fill(count == 0, 0)
    index = (offset[..., None, None, None] + rows[:, None]).expand_as(frames)
    shifted = frames.gather(-2, index.clamp(0, height - 1))
    return torch.where((index >= 0) & (index < height), shifted, frames.amin((2, 3, 4), keepdim=True))

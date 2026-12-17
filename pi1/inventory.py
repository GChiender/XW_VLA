"""Streaming inventory driven by the frozen visual update gates."""

import torch


def visible_side(rgb):
    """Locate the coloured centroid above (-1) or below (+1) the visible grey lip.

    Zero marks missing, unlocalised or off-aperture items. The renderer uses
    a neutral rim and one moving spot. No track identity is inferred.
    """
    rows = torch.arange(rgb.size(-1), device=rgb.device)
    lip = rgb.amin(1) > 0.2
    middle = (lip.sum(2) * rows).sum(1) / lip.sum((1, 2)).clamp_min(1)
    columns = lip.any(1)
    left = torch.where(columns, rows, len(rows)).amin(1)
    right = torch.where(columns, rows, -1).amax(1)
    weight = (rgb[:, [0, 2]] - rgb[:, 1:2]).clamp_min(0)
    mass = weight.sum((2, 3)).clamp_min(1e-8)
    x = (weight.sum(2) * rows).sum(2) / mass
    y = (weight.sum(3) * rows).sum(2) / mass
    seen = (weight.amax((2, 3)) > 0.15) & (x >= left[:, None] - 0.5) & (x <= right[:, None] + 0.5)
    return torch.where(seen, (y - middle[:, None]).sign().long(), 0)


def crossing(model, previous, current, before, after):
    """One frozen gate per colour, optionally requiring a crossing visible in the same view."""
    logits, _ = model(torch.stack([previous, current], 1))
    gate = logits.argmax(-1)
    delta = (gate == 1).long() - (gate == 2).long()
    if before is None:
        return delta, torch.zeros_like(delta[:, 0])
    valid = (before == -delta) & (after == delta)
    return delta.masked_fill(~valid, 0), ((delta != 0) & ~valid).sum(1)


class Inventory:
    """Carry forward predicted counts and the last RGB image, never simulated contents."""

    def __init__(self, model, size, mode="confirmed"):
        if size <= 0 or mode not in {"binary", "raw", "confirmed"}:
            raise ValueError("expected a positive batch and binary, raw or confirmed updates")
        self.model = model
        self.mode = mode
        self.counts = torch.zeros(size, 2, dtype=torch.long)
        self.previous = None
        self.side = None
        self.conflict = torch.zeros(size, dtype=torch.bool)
        self.rejected = torch.zeros(size, dtype=torch.long)

    @property
    def blocked(self):
        return self.conflict

    @torch.no_grad()
    def read(self, frames):
        if (
            frames.ndim != 5
            or frames.shape[2:] != (3, 16, 16)
            or frames.size(1) < 1
            or len(frames) != len(self.counts)
        ):
            raise ValueError("expected matching [batch, time >= 1, 3, 16, 16] RGB")
        states = []
        for current in frames.unbind(1):
            side = visible_side(current) if self.mode == "confirmed" else None
            if self.previous is not None:
                delta, rejected = crossing(self.model, self.previous, current, self.side, side)
                self.rejected += rejected
                updated = self.counts + delta
                if self.mode == "binary":
                    updated = updated.clamp_max(1)
                else:
                    self.conflict |= (updated < 0).any(1)
                self.counts = updated.clamp_min(0)
            self.previous = current.clone()
            self.side = side
            states.append(self.counts)
        return torch.stack(states, 1)


def choose(counts, quota, priority, *, repair=True):
    """Choose an operation (+1 load, -1 return, 0 stop) and its colour."""
    if (
        counts.ndim != 2
        or counts.size(1) != 2
        or counts.shape != quota.shape
        or priority.shape != (len(counts),)
        or any(t.dtype != torch.long for t in (counts, quota, priority))
        or (counts < 0).any()
        or (quota < 0).any()
        or ((priority < 0) | (priority > 1)).any()
    ):
        raise ValueError("expected nonnegative long counts/quotas[B,2] and binary priority[B]")
    extra, missing = counts > quota, counts < quota
    remove = extra.any(1) & repair
    eligible = torch.where(remove[:, None], extra, missing)
    preferred = eligible.gather(1, priority[:, None]).squeeze(1)
    colour = torch.where(preferred, priority, 1 - priority)
    op = eligible.any(1).long() * (1 - 2 * remove.long())
    return op, colour.masked_fill(op == 0, -1)

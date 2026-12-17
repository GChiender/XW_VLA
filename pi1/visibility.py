"""Causal short-gap ablation for a single visible coloured spot per frame."""

import torch

from .inventory import Inventory


def obscure(clip, mode, mask):
    """Apply the same camera corruption to six-frame clips with or without an event.

    The shared blank at time 0 is available to a stale-frame camera. Index 5 is
    the original neutral boundary, so each tested outage ends before a decision.
    """
    if (
        clip.ndim != 5
        or clip.shape[1:] != (6, 3, 16, 16)
        or mode not in ("black", "hold", "object")
        or any(i not in range(1, 5) for i in mask)
    ):
        raise ValueError("expected a six-frame clip and indices from 1 to 4")
    out = clip.clone()
    for i in range(1, 5):
        if i in mask:
            if mode == "black":
                out[:, i] = 0
            elif mode == "hold":
                out[:, i] = out[:, i - 1]
            else:
                # Remove just the additive colour. Keep the actual neutral lip and background.
                out[:, i] = clip[:, i].amin(1, keepdim=True)
    return out


class GapInventory(Inventory):
    """Supplement the frozen adjacent-frame reader only when it could not see a crossing.

    'black' bridges at most two zero frames, assuming the spot keeps its identity.
    'carry' is a deliberately more permissive comparison, retaining the last side
    through ordinary empty images as well. Neither strategy has an object ID.
    """

    def __init__(self, model, size, mode="confirmed", *, strategy="black"):
        super().__init__(model, size, mode)
        if strategy not in ("black", "carry") or mode != "confirmed":
            raise ValueError("requires confirmed visual gates and a supported gap strategy")
        self.strategy = strategy
        self.anchor = torch.zeros_like(self.counts)
        self.age = torch.zeros(size, dtype=torch.long)
        self.bridges = torch.zeros_like(self.age)
        self.uncertain = torch.zeros_like(self.conflict)

    @property
    def blocked(self):
        return self.conflict | self.uncertain | ((self.age > 0) & (self.strategy == "black"))

    @torch.no_grad()
    def read(self, frames):
        if frames.ndim != 5 or frames.size(1) == 0:
            raise ValueError("expected nonempty RGB frames")
        states = []
        for current in frames.unbind(1):
            super().read(current[:, None])
            side = self.side
            missing = (current == 0).all((1, 2, 3)) if self.strategy == "black" else (side == 0).all(1)
            resumed = (self.age > 0) & ~missing
            single = (self.anchor != 0).sum(1) == 1
            matched = single & ((self.anchor != 0) == (side != 0)).all(1)
            connected = resumed & matched & (self.age <= 2)
            if self.strategy == "black":
                self.uncertain |= (resumed & ~connected) | (missing & (self.age >= 2))
            # No adjacent-frame update is possible here: the preceding side was unknown.
            crossing = connected & (self.anchor == -side).all(1)
            updated = self.counts + crossing[:, None] * side
            self.conflict |= (updated < 0).any(1)
            self.counts = updated.clamp_min(0)
            self.bridges += crossing.long()
            self.anchor = torch.where(missing[:, None], self.anchor, side)
            self.age = torch.where(missing, self.age + 1, 0)
            states.append(self.counts)
        return torch.stack(states, 1)

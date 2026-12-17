"""Two synchronized exit cameras. The scene may contain at most one crossing per tick."""

from dataclasses import dataclass

import torch

from .inventory import Inventory, crossing, visible_side
from .recall import centre_on_rim
from .packing import WAIT_TICKS


@dataclass(frozen=True)
class Window:
    # Axis 1 is the capture tick, NOT the receive tick. -1 denotes an absent packet.
    rgb: torch.Tensor
    arrival: torch.Tensor


class StereoInventory(Inventory):
    """Observe a bounded exit window between two static frames. Single-view loads are unchanged."""

    def __init__(self, model, size, mode="confirmed", *, fusion="fuse", grace=2, guard_missing=False):
        super().__init__(model, size, mode)
        if (
            mode != "confirmed"
            or fusion not in {"front", "side", "add", "fuse", "agree"}
            or grace not in (0, 1, 2, "decision")
            or (guard_missing and (fusion != "fuse" or grace != "decision"))
        ):
            raise ValueError("invalid stereo inventory settings")
        self.fusion = fusion
        self.grace = grace
        self.guard_missing = guard_missing
        self.uncertain = torch.zeros_like(self.conflict)

    @property
    def blocked(self):
        return self.conflict | self.uncertain

    @torch.no_grad()
    def read_views(self, window):
        """Close each exposure at a fixed deadline. No pooling across time or cameras before voting."""
        n = len(self.counts)
        rgb, arrival = window.rgb, window.arrival
        if rgb.shape != (n, 6, 2, 3, 16, 16) or arrival.shape != (n, 6, 2) or arrival.dtype != torch.long:
            raise ValueError("expected two six-tick RGB streams with integer arrival times")
        capture = torch.arange(6)[None, :, None]
        if ((arrival < capture) & (arrival != -1)).any():
            raise ValueError("a packet cannot arrive before exposure")
        # The last capture is tick 5. The simulator already waits WAIT_TICKS before choose().
        deadline = capture[:, -1:] + WAIT_TICKS if self.grace == "decision" else capture + self.grace
        on_time = (arrival != -1) & (arrival <= deadline)
        rgb = rgb.masked_fill(~on_time[..., None, None, None], 0)
        if not torch.isfinite(rgb).all():
            raise ValueError("non-finite pixels")
        # The learned adjacent-frame gate is stateless. Flattening below batches only independent pairs.
        rgb = centre_on_rim(rgb.flatten(1, 2)).view_as(rgb)
        side = visible_side(rgb.flatten(0, 2)).view(n, 6, 2, 2)
        prev, curr = side[:, :-1], side[:, 1:]
        votes, rejected = crossing(
            self.model,
            rgb[:, :-1].flatten(0, 2),
            rgb[:, 1:].flatten(0, 2),
            prev.flatten(0, 2),
            curr.flatten(0, 2),
        )
        votes = votes.view(n, 5, 2, 2)
        rejected = rejected.view(n, 5, 2)
        unresolved = torch.zeros(n, 5, dtype=torch.bool)
        if self.fusion in ("front", "side"):
            slot = int(self.fusion == "side")
            delta = votes[:, :, slot]
            self.rejected += rejected[:, :, slot].sum(1)
        else:
            delta = votes.sum(2)
            self.rejected += rejected.sum((1, 2))
            if self.fusion in ("fuse", "agree"):
                lip = (rgb.amin(3) > 0.2).any((-1, -2))
                # Two visible objects disagree on colour or direction. Neither source has priority.
                both = (side != 0).any(-1).all(-1)
                mismatch = both & (side[:, :, 0] != side[:, :, 1]).any(-1)
                no_view = ~lip.any(-1)
                # A before/after sign change assembled from different eyes is insufficient evidence.
                change = ((prev == 1).any(2) & (curr == -1).any(2)) | (
                    (prev == -1).any(2) & (curr == 1).any(2)
                )
                unconfirmed = (change & (delta == 0)).any(-1)
                unreliable = mismatch | no_view
                unresolved = unreliable[:, :-1] | unreliable[:, 1:] | unconfirmed
                if self.fusion == "agree":
                    unresolved |= (votes[:, :, 0] != votes[:, :, 1]).any(-1)
                delta = delta.clamp(-1, 1)
        if self.guard_missing:
            # No confirmed event and an incomplete observation: optional abstention at close.
            unresolved[:, -1] |= ~on_time.all((1, 2)) & ~(delta != 0).any((1, 2))
        applied, states = [], []
        for t in range(5):
            self.uncertain |= unresolved[:, t]
            update = delta[:, t].masked_fill(self.blocked[:, None], 0)
            updated = self.counts + update
            self.conflict |= (updated < 0).any(1)
            self.counts = updated.clamp_min(0)
            applied.append(update)
            states.append(self.counts)
        # The single-view stream is restarted after the static exit window, never joined across a gap.
        self.previous = self.side = None
        return dict(
            on_time=on_time,
            votes=votes,
            delta=torch.stack(applied, 1),
            unresolved=unresolved,
            counts=torch.stack(states, 1),
        )

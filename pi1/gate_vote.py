"""Optional hard voting across three frozen visual gates, before the usual geometry check."""

import torch
from torch.nn import functional as F


def vote_counts(logits):
    """Two votes are required for a write. A 1/1/1 split keeps the previous count."""
    if logits.ndim != 4 or logits.shape[0] != 3 or logits.shape[2:] != (2, 3):
        raise ValueError("expected three sets of per-colour gate scores [3, B, 2, 3]")
    if not torch.isfinite(logits).all():
        raise ValueError("non-finite gate scores")
    counts = F.one_hot(logits.argmax(-1), num_classes=3).sum(0)
    # Preserve a tie as all zeros for diagnostics. Inventory argmax then selects keep (index 0).
    return counts.masked_fill(counts.amax(-1, keepdim=True) < 2, 0)


class MajorityGate(torch.nn.Module):
    """Inventory interface only. No motion head, probabilities or training objective."""

    def __init__(self, models):
        super().__init__()
        if len(models) != 3:
            raise ValueError("exactly three visual classifiers are required")
        self.members = torch.nn.ModuleList(models)
        self.eval()

    @torch.no_grad()
    def forward(self, pairs):
        return vote_counts(torch.stack([m(pairs)[0] for m in self.members])), None

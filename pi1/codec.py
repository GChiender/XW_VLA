"""A small framewise VAE for the synthetic scenes, without temporal compression."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class FrameVAE(nn.Module):
    """Encode each RGB frame as four 8x8 patches in row-major order."""

    def __init__(self, latent_dim: int = 8):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 96, kernel_size=8, stride=8),
            nn.SiLU(),
            nn.Conv2d(96, 2 * latent_dim, kernel_size=1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_dim, 96, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(96, 3 * 8 * 8, kernel_size=1),
            nn.PixelShuffle(8),
        )
        # Start with low posterior variance and a dark background.
        with torch.no_grad():
            self.encoder[-1].bias[latent_dim:].fill_(-4)
            self.decoder[-2].bias.fill_(-3)

    def _posterior(self, images: Tensor) -> tuple[Tensor, Tensor]:
        if images.ndim != 5 or images.shape[2:] != (3, 16, 16):
            raise ValueError("expected images [batch, frames, 3, 16, 16]")
        mean, logvar = self.encoder(images.flatten(0, 1)).chunk(2, dim=1)
        return mean, logvar.clamp(-12, 4)

    def encode(self, images: Tensor) -> Tensor:
        """Return deterministic means [batch, frames * 4, latent_dim]."""
        mean, _ = self._posterior(images)
        return mean.movedim(1, -1).reshape(images.size(0), -1, self.latent_dim)

    def decode(self, latents: Tensor) -> Tensor:
        """Restore frame order and return pixel intensities in [0, 1]."""
        if latents.ndim != 3 or latents.size(1) % 4 or latents.size(2) != self.latent_dim:
            raise ValueError("expected latents [batch, frames * 4, latent_dim]")
        patches = latents.reshape(-1, 2, 2, self.latent_dim).movedim(-1, 1)
        return self.decoder(patches).sigmoid().reshape(latents.size(0), -1, 3, 16, 16)

    def loss(self, images: Tensor) -> Tensor:
        mean, logvar = self._posterior(images)
        sample = mean + (0.5 * logvar).exp() * torch.randn_like(mean)
        recon = F.binary_cross_entropy_with_logits(self.decoder(sample), images.flatten(0, 1))
        kl = 0.5 * (mean.square() + logvar.exp() - 1 - logvar).mean()
        return recon + 0.001 * kl

    def freeze(self) -> "FrameVAE":
        return self.requires_grad_(False).eval()

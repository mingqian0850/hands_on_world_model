from __future__ import annotations

import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    """Embeds diffusion timestep t into a vector.

    In DDPM, the denoising network must know the noise level. The usual approach
    is a sinusoidal embedding, then an MLP. The exact sinusoidal formula is left
    as a learning exercise.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        # TODO:
        #   Implement sinusoidal timestep embeddings.
        # HINT:
        #   A common formula uses frequencies exp(-log(10000) * i / half_dim),
        #   then concatenates sin(t * frequencies) and cos(t * frequencies).
        #   Output shape should be [B, dim].
        raise NotImplementedError("TODO: implement sinusoidal timestep embedding.")


class ResBlock(nn.Module):
    """A small residual block with timestep conditioning.

    For an action-conditioned world model, the spatial conditioning is already in
    the input channels: noisy obs_next, obs_t, and action maps. The timestep
    embedding is injected into each ResBlock so the network adapts to noise level.
    """

    def __init__(self, in_channels: int, out_channels: int, time_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(num_groups=8, num_channels=out_channels)
        self.act = nn.SiLU()
        self.time_proj = nn.Linear(time_dim, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(num_groups=8, num_channels=out_channels)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        # TODO:
        #   1. Apply conv1/norm1/activation.
        #   2. Project time_emb to channels and add it to the feature map.
        #   3. Apply conv2/norm2/activation.
        #   4. Add residual skip connection.
        # HINT:
        #   time_proj(time_emb) gives [B, C]. Reshape it to [B, C, 1, 1]
        #   before adding to [B, C, H, W].
        raise NotImplementedError("TODO: inject timestep embedding inside ResBlock.")


class DownBlock(nn.Module):
    """U-Net encoder block: ResBlock then spatial downsampling."""

    def __init__(self, in_channels: int, out_channels: int, time_dim: int) -> None:
        super().__init__()
        self.res = ResBlock(in_channels, out_channels, time_dim)
        self.down = nn.Conv2d(out_channels, out_channels, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # TODO:
        #   Return both:
        #   - skip: features before downsampling, used by the decoder.
        #   - x_down: downsampled features.
        raise NotImplementedError("TODO: implement DownBlock forward.")


class UpBlock(nn.Module):
    """U-Net decoder block: upsample, concatenate skip, then ResBlock."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, time_dim: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)
        self.res = ResBlock(out_channels + skip_channels, out_channels, time_dim)

    def forward(self, x: torch.Tensor, skip: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        # TODO:
        #   1. Upsample x.
        #   2. Concatenate with skip along channel dimension.
        #   3. Pass through ResBlock.
        raise NotImplementedError("TODO: implement UpBlock forward.")


class TinyUNet(nn.Module):
    """Small U-Net for 64x64 Grid World visual world modeling.

    Input channels:
      - noisy obs_next: 3
      - obs_t condition image: 3
      - action one-hot maps: 4
      Total: 10

    Output channels:
      - predicted noise for obs_next: 3
    """

    def __init__(
        self,
        in_channels: int = 10,
        out_channels: int = 3,
        base_channels: int = 64,
        time_dim: int = 128,
    ) -> None:
        super().__init__()
        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim),
        )

        self.input = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        self.down1 = DownBlock(base_channels, base_channels * 2, time_dim)
        self.down2 = DownBlock(base_channels * 2, base_channels * 4, time_dim)
        self.mid = ResBlock(base_channels * 4, base_channels * 4, time_dim)
        self.up2 = UpBlock(base_channels * 4, base_channels * 4, base_channels * 2, time_dim)
        self.up1 = UpBlock(base_channels * 2, base_channels * 2, base_channels, time_dim)
        self.output = nn.Sequential(
            nn.GroupNorm(num_groups=8, num_channels=base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1),
        )

    def forward(
        self,
        noisy_obs_next: torch.Tensor,
        obs_t: torch.Tensor,
        action_maps: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([noisy_obs_next, obs_t, action_maps], dim=1)
        time_emb = self.time_embedding(timesteps)

        x = self.input(x)
        skip1, x = self.down1(x, time_emb)
        skip2, x = self.down2(x, time_emb)
        x = self.mid(x, time_emb)
        x = self.up2(x, skip2, time_emb)
        x = self.up1(x, skip1, time_emb)
        return self.output(x)

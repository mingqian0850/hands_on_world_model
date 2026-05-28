from __future__ import annotations

import torch
import torch.nn.functional as F


def extract(values: torch.Tensor, timesteps: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
    """Gather 1D schedule values at batch timesteps and reshape for broadcasting."""

    batch_size = timesteps.shape[0]
    out = values.gather(0, timesteps)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))


class GaussianDiffusion:
    """Minimal DDPM/DDIM helper for action-conditioned visual world modeling.

    The model learns epsilon_theta(noisy_obs_next, obs_t, action, t). It does not
    receive state_t or state_next. Those are only for debugging and evaluation.
    """

    def __init__(
        self,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        device: str | torch.device = "cpu",
    ) -> None:
        self.timesteps = timesteps
        self.device = torch.device(device)
        self.betas = torch.linspace(beta_start, beta_end, timesteps, device=self.device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.alpha_bars_prev = torch.cat(
            [torch.ones(1, device=self.device), self.alpha_bars[:-1]], dim=0
        )

    def q_sample(
        self,
        x0: torch.Tensor,
        timesteps: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward diffusion: sample x_t from q(x_t | x_0)."""

        if noise is None:
            noise = torch.randn_like(x0)

        # TODO:
        #   Implement x_t = sqrt(alpha_bar_t) * x0
        #                  + sqrt(1 - alpha_bar_t) * noise.
        # HINT:
        #   Use extract(self.alpha_bars, timesteps, x0.shape) for broadcasting.
        raise NotImplementedError("TODO: implement DDPM forward noising q_sample.")

    def predict_x0_from_noise(
        self,
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        predicted_noise: torch.Tensor,
    ) -> torch.Tensor:
        """Estimate clean x0 from x_t and predicted epsilon."""

        # TODO:
        #   Rearrange the q_sample equation to solve for x0.
        # HINT:
        #   x0_hat = (x_t - sqrt(1 - alpha_bar_t) * eps_theta) / sqrt(alpha_bar_t)
        raise NotImplementedError("TODO: implement x0 prediction from noise.")

    def p_sample(
        self,
        model: torch.nn.Module,
        x_t: torch.Tensor,
        obs_t: torch.Tensor,
        action_maps: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """One DDPM reverse step p(x_{t-1} | x_t, condition)."""

        # TODO:
        #   1. Predict noise with model(x_t, obs_t, action_maps, timesteps).
        #   2. Compute posterior mean using DDPM reverse formula.
        #   3. Add variance noise unless t == 0.
        # HINT:
        #   This is the most important reverse diffusion equation to derive.
        raise NotImplementedError("TODO: implement one DDPM reverse sampling step.")

    @torch.no_grad()
    def ddpm_sample(
        self,
        model: torch.nn.Module,
        obs_t: torch.Tensor,
        action_maps: torch.Tensor,
        shape: tuple[int, int, int, int],
    ) -> torch.Tensor:
        """Generate obs_next by iterating DDPM reverse steps from pure noise."""

        x = torch.randn(shape, device=self.device)
        model.eval()

        for step in reversed(range(self.timesteps)):
            timesteps = torch.full((shape[0],), step, device=self.device, dtype=torch.long)
            x = self.p_sample(model, x, obs_t, action_maps, timesteps)

        return x.clamp(-1.0, 1.0)

    @torch.no_grad()
    def ddim_sample(
        self,
        model: torch.nn.Module,
        obs_t: torch.Tensor,
        action_maps: torch.Tensor,
        shape: tuple[int, int, int, int],
        sampling_steps: int = 50,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """Generate obs_next with deterministic or stochastic DDIM sampling."""

        # TODO:
        #   Implement DDIM timestep skipping and update rule.
        # HINT:
        #   Choose a decreasing list of timesteps, predict eps, estimate x0,
        #   then combine x0 and eps to move to the previous selected timestep.
        raise NotImplementedError("TODO: implement DDIM sampling.")

    def training_losses(
        self,
        model: torch.nn.Module,
        obs_t: torch.Tensor,
        action_maps: torch.Tensor,
        obs_next: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute DDPM epsilon prediction loss for one batch."""

        batch_size = obs_next.shape[0]
        timesteps = torch.randint(0, self.timesteps, (batch_size,), device=obs_next.device)
        true_noise = torch.randn_like(obs_next)

        # TODO:
        #   1. Use q_sample to create noisy_obs_next from obs_next and true_noise.
        #   2. Predict noise with the U-Net.
        #   3. Return MSE(predicted_noise, true_noise).
        # HINT:
        #   Training target is not obs_next directly; it is the injected Gaussian noise.
        raise NotImplementedError("TODO: implement DDPM training loss.")

        # Example return shape:
        # return {"loss": F.mse_loss(predicted_noise, true_noise)}

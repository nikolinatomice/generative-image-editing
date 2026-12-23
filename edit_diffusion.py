"""Adds image-conditioned DDIM sampling to the original Diffusion class."""
import torch

import original  # noqa: F401  (must come before the next import)
from diffusion import Diffusion


class EditDiffusion(Diffusion):
    @torch.no_grad()
    def sample(self, model, cond, steps=50, eta=0.0, generator=None):
        """DDIM sampling guided by `cond` [B, 4, H, W]. Returns [B, 3, H, W] in [-1, 1].

        eta=0 is deterministic for a given starting noise; eta=1 is DDPM-like.
        """
        was_training = model.training
        model.eval()

        B, _, H, W = cond.shape
        x = torch.randn((B, 3, H, W), device=self.device, generator=generator)
        times = torch.linspace(self.T - 1, 0, min(steps, self.T)).round().long().tolist()

        for i, step in enumerate(times):
            t = torch.full((B,), step, device=self.device, dtype=torch.long)
            ab = self.alpha_bars[step]
            ab_prev = self.alpha_bars[times[i + 1]] if i + 1 < len(times) else ab.new_tensor(1.0)

            eps = model(torch.cat([x, cond], dim=1), t)
            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
            eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()  # stay consistent after clamping

            sigma = eta * ((1 - ab_prev) / (1 - ab) * (1 - ab / ab_prev)).sqrt()
            x = ab_prev.sqrt() * x0 + (1 - ab_prev - sigma ** 2).clamp(min=0).sqrt() * eps
            if eta > 0 and i + 1 < len(times):
                x = x + sigma * torch.randn(x.shape, device=self.device, generator=generator)

        model.train(was_training)
        return x.clamp(-1, 1)

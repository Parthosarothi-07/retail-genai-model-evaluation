"""The two generative techniques compared in pair 2 (Week 10 lecture).

System A - DDPM (Ho et al., NeurIPS 2020)
    Fixed forward process adds Gaussian noise over T = 1000 steps; the network
    learns to predict that noise (epsilon). Generation reverses the chain:
      * "ddpm" sampler: ancestral sampling, all 1000 steps (stochastic)
      * "ddim" sampler (Song et al., ICLR 2021): same trained network, skips
        steps deterministically, so it can use 10-250 steps

System B - Flow Matching (Lipman et al., ICLR 2023), linear / rectified path
    x_t = (1 - t) * noise + t * data,  target velocity v = data - noise.
    The network regresses the velocity (no likelihood or Jacobian needed).
    Generation solves the ODE dx/dt = v(x, t) from t=0 (noise) to t=1 (data):
      * "euler" sampler: K steps, K network evaluations
      * "heun"  sampler: 2nd-order, about 2K evaluations

Both use the same U-Net, classifier-free guidance (Ho & Salimans, 2022) and
training budget. NFE = number of network evaluations per image (each CFG step
costs one batched pass over conditional + unconditional inputs).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _cfg(model, x, t, y, guidance: float):
    """Classifier-free guidance: out = uncond + w * (cond - uncond)."""
    if guidance == 1.0:
        return model(x, t, y)
    null = torch.full_like(y, model.num_classes)
    out = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, null]))
    cond, uncond = out.chunk(2)
    return uncond + guidance * (cond - uncond)


class DDPM:
    name = "DDPM"
    samplers = ("ddim", "ddpm")

    def __init__(self, T: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02, device="cpu"):
        self.T = T
        self.betas = torch.linspace(beta_start, beta_end, T, device=device)
        self.alphas = 1.0 - self.betas
        self.abar = torch.cumprod(self.alphas, 0)

    def to(self, device):
        for k in ["betas", "alphas", "abar"]:
            setattr(self, k, getattr(self, k).to(device))
        return self

    def loss(self, model, x0, y):
        b = x0.shape[0]
        t = torch.randint(0, self.T, (b,), device=x0.device)
        eps = torch.randn_like(x0)
        ab = self.abar[t].view(-1, 1, 1, 1)
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        return F.mse_loss(model(xt, t.float(), y), eps)

    @torch.no_grad()
    def sample(self, model, y, steps: int = 50, sampler: str = "ddim", guidance: float = 2.0,
               generator: torch.Generator | None = None):
        dev = y.device
        x = torch.randn(len(y), 1, 28, 28, device=dev, generator=generator)
        if sampler == "ddpm":  # full ancestral chain
            for i in reversed(range(self.T)):
                t = torch.full((len(y),), float(i), device=dev)
                eps = _cfg(model, x, t, y, guidance)
                a, ab, b = self.alphas[i], self.abar[i], self.betas[i]
                mean = (x - b / (1 - ab).sqrt() * eps) / a.sqrt()
                if i > 0:
                    var = b * (1 - self.abar[i - 1]) / (1 - ab)  # posterior variance
                    x = mean + var.sqrt() * torch.randn(x.shape, device=dev, generator=generator)
                else:
                    x = mean
            return x.clamp(-1, 1)
        # DDIM, eta = 0 (deterministic)
        ts = torch.linspace(self.T - 1, 0, steps, device=dev).round().long()
        for k, i in enumerate(ts):
            t = torch.full((len(y),), float(i), device=dev)
            eps = _cfg(model, x, t, y, guidance)
            ab = self.abar[i]
            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
            ab_prev = self.abar[ts[k + 1]] if k + 1 < len(ts) else torch.tensor(1.0, device=dev)
            eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()  # re-derive after clipping
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        return x.clamp(-1, 1)

    @staticmethod
    def nfe(steps: int, sampler: str) -> int:
        return 1000 if sampler == "ddpm" else steps


class FlowMatching:
    name = "FlowMatching"
    samplers = ("euler", "heun")

    def __init__(self, device="cpu"):
        pass

    def to(self, device):
        return self

    def loss(self, model, x1, y):
        b = x1.shape[0]
        x0 = torch.randn_like(x1)
        t = torch.rand(b, device=x1.device)
        tt = t.view(-1, 1, 1, 1)
        xt = (1 - tt) * x0 + tt * x1
        return F.mse_loss(model(xt, t * 1000, y), x1 - x0)

    @torch.no_grad()
    def sample(self, model, y, steps: int = 50, sampler: str = "euler", guidance: float = 2.0,
               generator: torch.Generator | None = None):
        dev = y.device
        x = torch.randn(len(y), 1, 28, 28, device=dev, generator=generator)
        ts = torch.linspace(0, 1, steps + 1, device=dev)
        for k in range(steps):
            t0, t1 = ts[k], ts[k + 1]
            dt = t1 - t0
            v0 = _cfg(model, x, torch.full((len(y),), float(t0) * 1000, device=dev), y, guidance)
            if sampler == "heun" and k < steps - 1:
                x_pred = x + dt * v0
                v1 = _cfg(model, x_pred, torch.full((len(y),), float(t1) * 1000, device=dev), y, guidance)
                x = x + dt * 0.5 * (v0 + v1)
            else:
                x = x + dt * v0
        return x.clamp(-1, 1)

    @staticmethod
    def nfe(steps: int, sampler: str) -> int:
        return 2 * steps - 1 if sampler == "heun" else steps


METHODS = {"DDPM": DDPM, "FlowMatching": FlowMatching}

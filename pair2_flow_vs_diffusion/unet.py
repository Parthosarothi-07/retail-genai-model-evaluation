"""Small class-conditional U-Net shared by BOTH models.

Using the exact same network for DDPM and Flow Matching means any difference
in results comes from the training objective and sampler (the techniques
being compared), not from the architecture.

28x28 -> 14x14 -> 7x7, residual blocks with time + class embeddings, self-
attention at 7x7. Class index NUM_CLASSES is the "null" label used for
classifier-free guidance.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding. t is a float tensor in [0, 1000]."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(emb_dim, cout)
        self.norm2 = nn.GroupNorm(8, cout)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(F.silu(emb))[:, :, None, None]
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return h + self.skip(x)


class Attention(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(8, c)
        self.attn = nn.MultiheadAttention(c, heads, batch_first=True)

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.norm(x).flatten(2).transpose(1, 2)
        y, _ = self.attn(y, y, y, need_weights=False)
        return x + y.transpose(1, 2).reshape(b, c, h, w)


class UNet(nn.Module):
    def __init__(self, ch=(64, 128, 128), emb_dim=256, num_classes=10, dropout=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.t_mlp = nn.Sequential(nn.Linear(ch[0], emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.c_emb = nn.Embedding(num_classes + 1, emb_dim)  # +1 = null label (CFG)
        self.inp = nn.Conv2d(1, ch[0], 3, padding=1)
        c0, c1, c2 = ch
        self.d1 = ResBlock(c0, c0, emb_dim, dropout)
        self.down1 = nn.Conv2d(c0, c1, 3, stride=2, padding=1)          # 28 -> 14
        self.d2 = ResBlock(c1, c1, emb_dim, dropout)
        self.down2 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)          # 14 -> 7
        self.mid1 = ResBlock(c2, c2, emb_dim, dropout)
        self.mid_attn = Attention(c2)
        self.mid2 = ResBlock(c2, c2, emb_dim, dropout)
        self.up2 = nn.ConvTranspose2d(c2, c1, 4, stride=2, padding=1)  # 7 -> 14
        self.u2 = ResBlock(c1 * 2, c1, emb_dim, dropout)
        self.up1 = nn.ConvTranspose2d(c1, c0, 4, stride=2, padding=1)  # 14 -> 28
        self.u1 = ResBlock(c0 * 2, c0, emb_dim, dropout)
        self.out = nn.Sequential(nn.GroupNorm(8, c0), nn.SiLU(), nn.Conv2d(c0, 1, 3, padding=1))
        self.t_dim = ch[0]

    def forward(self, x, t, y):
        """x: [B,1,28,28]; t: [B] float in [0,1000]; y: [B] long (num_classes = null)."""
        emb = self.t_mlp(timestep_embedding(t, self.t_dim)) + self.c_emb(y)
        h0 = self.d1(self.inp(x), emb)
        h1 = self.d2(self.down1(h0), emb)
        h = self.down2(h1)
        h = self.mid2(self.mid_attn(self.mid1(h, emb)), emb)
        h = self.u2(torch.cat([self.up2(h), h1], 1), emb)
        h = self.u1(torch.cat([self.up1(h), h0], 1), emb)
        return self.out(h)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())

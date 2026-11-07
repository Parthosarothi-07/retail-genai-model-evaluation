"""Metrics from the DreamBooth paper (Ruiz et al., CVPR 2023), plus diversity.

  dino      subject fidelity: mean cosine similarity between DINO ViT-S/16
            embeddings of the generated image and the real product photos.
            DINO is trained without labels, so it is sensitive to the
            product's own appearance rather than just its category.
  clip_i    subject fidelity with CLIP ViT-B/32 image embeddings (coarser).
  clip_t    prompt fidelity: cosine similarity between the image and the
            prompt text (without the "sks" token).
  diversity mean pairwise DINO distance (1 - cosine) between images of the
            same product and prompt generated with different seeds.
  max_dino  highest DINO similarity to any single real photo; very high
            values suggest the method copies a training photo.
"""
from __future__ import annotations

import numpy as np
import torch

DINO_ID = "facebook/dino-vits16"
CLIP_ID = "openai/clip-vit-base-patch32"


def _emb(h, kind: str) -> torch.Tensor:
    """get_*_features returns a tensor in most transformers versions, but an
    output object in some newer ones; handle both."""
    if torch.is_tensor(h):
        return h
    for name in (f"{kind}_embeds", "pooler_output"):
        v = getattr(h, name, None)
        if v is not None:
            return v
    return h[0]


class Scorer:
    def __init__(self, device):
        from transformers import AutoImageProcessor, CLIPModel, CLIPProcessor, ViTModel

        self.device = device
        self.dino_proc = AutoImageProcessor.from_pretrained(DINO_ID)
        self.dino = ViTModel.from_pretrained(DINO_ID, add_pooling_layer=False).to(device).eval()
        self.clip_proc = CLIPProcessor.from_pretrained(CLIP_ID)
        self.clip = CLIPModel.from_pretrained(CLIP_ID).to(device).eval()

    @torch.no_grad()
    def dino_embed(self, images) -> np.ndarray:
        out = []
        for i in range(0, len(images), 32):
            x = self.dino_proc(images=images[i:i + 32], return_tensors="pt").to(self.device)
            h = self.dino(**x).last_hidden_state[:, 0]  # CLS token
            out.append(torch.nn.functional.normalize(h, dim=-1).cpu())
        return torch.cat(out).numpy()

    @torch.no_grad()
    def clip_image_embed(self, images) -> np.ndarray:
        out = []
        for i in range(0, len(images), 32):
            x = self.clip_proc(images=images[i:i + 32], return_tensors="pt").to(self.device)
            h = _emb(self.clip.get_image_features(**x), "image")
            out.append(torch.nn.functional.normalize(h, dim=-1).cpu())
        return torch.cat(out).numpy()

    @torch.no_grad()
    def clip_text_embed(self, texts) -> np.ndarray:
        x = self.clip_proc(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        h = _emb(self.clip.get_text_features(**x), "text")
        return torch.nn.functional.normalize(h, dim=-1).cpu().numpy()


def mean_pairwise_distance(emb: np.ndarray) -> float:
    if len(emb) < 2:
        return float("nan")
    sim = emb @ emb.T
    n = len(emb)
    return float(1 - (sim.sum() - n) / (n * (n - 1)))

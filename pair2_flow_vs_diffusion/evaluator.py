"""Evaluation of generated images.

Standard Inception-based FID is designed for 299x299 colour photos and is
unreliable on 28x28 greyscale images, so (as is common for MNIST-style data)
we train a small Fashion-MNIST classifier once and use its 128-d penultimate
features as the embedding for every feature-based metric.

Metrics
  fid            Frechet distance between generated and real test features (lower = better)
  precision      share of generated samples inside the real-data manifold (fidelity)
  recall         share of real samples inside the generated manifold (coverage / diversity)
                 (Kynkaanniemi et al., NeurIPS 2019, k = 5)
  class_acc      classifier agrees with the requested product category (controllability)
  usable_rate    class correct AND classifier confidence >= 0.9 (catalogue-ready share)
  diversity      mean pairwise feature distance within a class, relative to real images (1.0 = as diverse as real)
  memorisation   nearest-neighbour pixel distance from generated images to the TRAINING set,
                 compared with the same distance for unseen real test images
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg

from common.utils import DATA_DIR, set_seed
from .data import load

EVAL_CKPT = DATA_DIR / "cache" / "fmnist_evaluator.pt"


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
        )
        self.head = nn.Linear(128, 10)

    def forward(self, x, return_features=False):
        h = self.f(x)
        return (self.head(h), h) if return_features else self.head(h)


def get_evaluator(device, epochs: int = 8, log=print) -> tuple[Classifier, float]:
    """Load the cached evaluator, or train it once (fixed seed)."""
    xte, yte = load("test")
    model = Classifier().to(device)
    if EVAL_CKPT.exists():
        model.load_state_dict(torch.load(EVAL_CKPT, map_location=device, weights_only=True))
    else:
        set_seed(1234)
        xtr, ytr = load("train")
        opt = torch.optim.Adam(model.parameters(), 1e-3)
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(xtr))
            for i in range(0, len(xtr), 256):
                idx = perm[i:i + 256]
                xb = xtr[idx].to(device)
                # light augmentation: random shift by up to 2 px
                xb = torch.roll(xb, shifts=(np.random.randint(-2, 3), np.random.randint(-2, 3)), dims=(2, 3))
                loss = F.cross_entropy(model(xb), ytr[idx].to(device))
                opt.zero_grad(); loss.backward(); opt.step()
            log(f"  evaluator epoch {ep + 1}/{epochs}")
        EVAL_CKPT.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), EVAL_CKPT)
    model.eval()
    acc = (predict(model, xte, device)[0] == yte.numpy()).mean()
    return model, float(acc)


@torch.no_grad()
def predict(model, x, device, bs: int = 1000):
    preds, confs, feats = [], [], []
    for i in range(0, len(x), bs):
        logits, h = model(x[i:i + bs].to(device), return_features=True)
        p = logits.softmax(1)
        c, k = p.max(1)
        preds.append(k.cpu()); confs.append(c.cpu()); feats.append(h.cpu())
    return torch.cat(preds).numpy(), torch.cat(confs).numpy(), torch.cat(feats).numpy()


def fid(f1: np.ndarray, f2: np.ndarray, eps: float = 1e-6) -> float:
    """Frechet distance. A small constant is added to both covariance
    diagonals (as in the reference pytorch-fid code) because some ReLU
    features are always zero, which makes the covariances singular."""
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    offset = np.eye(s1.shape[0]) * eps
    s1, s2 = s1 + offset, s2 + offset
    covmean = linalg.sqrtm(s1 @ s2)
    if isinstance(covmean, tuple):  # older SciPy versions return (sqrtm, error)
        covmean = covmean[0]
    covmean = np.real(covmean)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def _knn_radii(f: torch.Tensor, k: int) -> torch.Tensor:
    d = torch.cdist(f, f)
    return d.kthvalue(k + 1, dim=1).values  # +1 skips self-distance


def precision_recall(real: np.ndarray, fake: np.ndarray, k: int = 5) -> tuple[float, float]:
    r, g = torch.from_numpy(real).float(), torch.from_numpy(fake).float()
    rr, rg = _knn_radii(r, k), _knn_radii(g, k)
    d = torch.cdist(g, r)  # [n_fake, n_real]
    precision = (d <= rr[None, :]).any(1).float().mean().item()
    recall = (d.T <= rg[None, :]).any(1).float().mean().item()
    return precision, recall


def class_diversity(feats: np.ndarray, labels: np.ndarray, max_per_class: int = 300) -> float:
    vals = []
    for c in np.unique(labels):
        f = torch.from_numpy(feats[labels == c][:max_per_class]).float()
        if len(f) > 1:
            d = torch.cdist(f, f)
            vals.append(d.sum().item() / (len(f) * (len(f) - 1)))
    return float(np.mean(vals))


@torch.no_grad()
def nn_distance_to_train(x: torch.Tensor, xtrain: torch.Tensor, device, bs: int = 500) -> np.ndarray:
    """Pixel-space L2 distance from each image to its nearest training image."""
    tr = xtrain.flatten(1).to(device)
    out = []
    for i in range(0, len(x), bs):
        q = x[i:i + bs].flatten(1).to(device)
        out.append(torch.cdist(q, tr).min(1).values.cpu())
    return torch.cat(out).numpy()


class Reference:
    """Real-data statistics computed once and reused for every evaluation."""

    def __init__(self, evaluator, device, n_real: int = 5000, n_mem: int = 1000, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.device = device
        self.evaluator = evaluator
        xte, yte = load("test")
        self.xtrain, _ = load("train")
        _, _, self.test_feats = predict(evaluator, xte, device)
        idx = torch.randperm(len(xte), generator=g)[:n_real]
        self.real_pr_feats = self.test_feats[idx.numpy()]
        self.real_div = class_diversity(self.test_feats, yte.numpy())
        mem_idx = torch.randperm(len(xte), generator=g)[:n_mem]
        self.test_nn = nn_distance_to_train(xte[mem_idx], self.xtrain, device)
        self.n_mem = n_mem
        # Real-vs-real reference: training subset vs test set (best achievable FID)
        tr_idx = torch.randperm(len(self.xtrain), generator=g)[:10000]
        _, _, tr_feats = predict(evaluator, self.xtrain[tr_idx], device)
        self.fid_real_vs_real = fid(tr_feats, self.test_feats)

    def evaluate(self, x: torch.Tensor, y: torch.Tensor) -> dict:
        pred, conf, feats = predict(self.evaluator, x, self.device)
        yn = y.cpu().numpy()
        prec, rec = precision_recall(self.real_pr_feats, feats[: len(self.real_pr_feats)])
        gen_nn = nn_distance_to_train(x[: self.n_mem], self.xtrain, self.device)
        near_copy_thr = np.quantile(self.test_nn, 0.01)  # closer than 99% of unseen real images
        per_class = {f"class_acc_{c}": float((pred[yn == c] == c).mean()) for c in np.unique(yn)}
        return {
            "fid": fid(feats, self.test_feats),
            "precision": prec,
            "recall": rec,
            "class_acc": float((pred == yn).mean()),
            "usable_rate": float(((pred == yn) & (conf >= 0.9)).mean()),
            "diversity_ratio": class_diversity(feats, yn) / self.real_div,
            "mem_nn_median": float(np.median(gen_nn)),
            "mem_nn_median_test_ref": float(np.median(self.test_nn)),
            "mem_near_copy_share": float((gen_nn < near_copy_thr).mean()),
            **per_class,
        }

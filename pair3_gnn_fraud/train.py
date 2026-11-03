"""Train and evaluate one model on one graph with one seed.

Returns a flat dict of results (one row in runs.csv) plus optional extras
(test scores for ROC/PR curves, attention-weight analysis).

Evaluation aspects collected per run
  * technical  : AUC-ROC, AUC-PR, macro-F1, fraud recall/precision, G-mean
  * business   : precision/recall at review budgets, expected cost
  * efficiency : params, train time, epochs, inference latency, peak GPU memory
  * fairness   : AUC and recall for low / mid / high-degree users
  * robustness : camouflage attack - fraudsters add edges to genuine users
                 (the behaviour CARE-GNN describes); measured at test time
  * interpretability : for GAT/FAGCN, mean edge weight and share of
                 negative (subtracting) weights by edge type F-F, F-B, B-B
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from common.utils import set_seed
from .data import UNLABELLED_PREFIX, FraudGraph
from .metrics import all_metrics, best_threshold
from .models import build_model, count_params

DEFAULT_CFG = {
    "hidden": 32,
    "dropout": 0.5,
    "att_dropout": 0.2,
    "heads": 4,      # GAT only
    "eps": 0.3,      # FAGCN only
    "layers": 2,     # FAGCN only
    "lr": 0.01,
    "weight_decay": 5e-4,
    "epochs": 1000,  # upper limit; early stopping (patience 50) ends most runs sooner
    "patience": 50,
}
CAMOUFLAGE_RATIOS = [0.1, 0.5, 1.0]  # extra edges added = ratio x node degree


def _scores(model, x, edge_index):
    model.eval()
    with torch.no_grad():
        logits = model(x, edge_index)
        return torch.softmax(logits, dim=1)[:, 1]


def _camouflage_edges(g: FraudGraph, ratio: float, seed: int) -> torch.Tensor:
    """Each *test* fraud node links to `ratio x degree` random genuine
    labelled users (both directions). Simulates fraudsters camouflaging."""
    rng = np.random.default_rng(seed)
    y = g.y.cpu().numpy()
    test = g.test_idx.cpu().numpy()
    deg = g.degree.cpu().numpy()
    benign = np.arange(UNLABELLED_PREFIX, len(y))
    benign = benign[y[benign] == 0]
    src, dst = [], []
    for v in test[y[test] == 1]:
        k = max(1, int(round(ratio * deg[v])))
        nbrs = rng.choice(benign, size=k, replace=True)
        src.append(np.full(k, v))
        dst.append(nbrs)
    src, dst = np.concatenate(src), np.concatenate(dst)
    extra = torch.from_numpy(np.vstack([np.r_[src, dst], np.r_[dst, src]])).long()
    return torch.cat([g.edge_index, extra.to(g.edge_index.device)], dim=1)


def _attention_analysis(model, g: FraudGraph) -> dict:
    model.eval()
    with torch.no_grad():
        _, (ei, w) = model(g.x, g.edge_index, return_attention=True)
    src, dst = ei[0], ei[1]
    keep = (src != dst) & (src >= UNLABELLED_PREFIX) & (dst >= UNLABELLED_PREFIX)
    src, dst, w = src[keep], dst[keep], w[keep].float()
    ys, yd = g.y[src], g.y[dst]
    groups = {
        "fraud_fraud": (ys == 1) & (yd == 1),
        "fraud_benign": ys != yd,
        "benign_benign": (ys == 0) & (yd == 0),
    }
    out = {}
    for name, m in groups.items():
        if m.sum() == 0:
            continue
        ww = w[m]
        out[f"att_mean_{name}"] = float(ww.mean())
        out[f"att_neg_share_{name}"] = float((ww < 0).float().mean())
    # sample of raw weights for histograms (kept small)
    idx = torch.randperm(len(w), device=w.device)[:20000]
    hist = {
        "weights": w[idx].cpu().numpy().round(4).tolist(),
        "edge_type": np.where(
            (ys[idx] == yd[idx]).cpu().numpy(),
            np.where(ys[idx].cpu().numpy() == 1, "fraud_fraud", "benign_benign"),
            "fraud_benign",
        ).tolist(),
    }
    return out, hist


def train_one(model_name: str, g: FraudGraph, seed: int, device, cfg: dict | None = None,
              extras: bool = False) -> tuple[dict, dict]:
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    set_seed(seed)
    g = g.to(device)
    model = build_model(model_name, g.x.shape[1], cfg).to(device)

    y_tr = g.y[g.train_idx]
    n_pos = int(y_tr.sum())
    class_w = torch.tensor([1.0, (len(y_tr) - n_pos) / max(n_pos, 1)], device=device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    y_val = g.y[g.val_idx].cpu().numpy()
    best_auc, best_state, best_epoch, bad = -1.0, None, 0, 0
    from sklearn.metrics import roc_auc_score

    t0 = time.perf_counter()
    epoch = 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        opt.zero_grad()
        logits = model(g.x, g.edge_index)
        loss = F.cross_entropy(logits[g.train_idx], y_tr, weight=class_w)
        loss.backward()
        opt.step()

        s = _scores(model, g.x, g.edge_index)[g.val_idx].cpu().numpy()
        auc = roc_auc_score(y_val, s)
        if auc > best_auc:
            best_auc, best_epoch, bad = auc, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)

    # Inference latency: full-graph forward pass, averaged over 5 runs
    lat = []
    for _ in range(5):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t = time.perf_counter()
        scores = _scores(model, g.x, g.edge_index)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        lat.append(time.perf_counter() - t)

    s_val = scores[g.val_idx].cpu().numpy()
    thr = best_threshold(y_val, s_val)
    y_test = g.y[g.test_idx].cpu().numpy()
    s_test = scores[g.test_idx].cpu().numpy()

    row = {
        "model": model_name,
        "relation": g.relation,
        "seed": seed,
        "params": count_params(model),
        "epochs_run": epoch,
        "best_epoch": best_epoch,
        "train_time_s": train_time,
        "time_per_epoch_ms": train_time / epoch * 1000,
        "inference_ms": float(np.median(lat) * 1000),
        "peak_gpu_mb": (torch.cuda.max_memory_allocated(device) / 1e6) if device.type == "cuda" else 0.0,
        "device": device.type,
        "val_auc_roc": best_auc,
    }
    row.update({f"test_{k}": v for k, v in all_metrics(y_test, s_test, thr).items()})

    # Fairness across user activity levels (degree terciles of test users)
    deg_test = g.degree[g.test_idx].cpu().numpy()
    q1, q2 = np.quantile(deg_test, [1 / 3, 2 / 3])
    for name, m in {"low": deg_test <= q1,
                    "mid": (deg_test > q1) & (deg_test <= q2),
                    "high": deg_test > q2}.items():
        if y_test[m].sum() > 0 and (1 - y_test[m]).sum() > 0:
            gm = all_metrics(y_test[m], s_test[m], thr)
            row[f"deg_{name}_auc_roc"] = gm["auc_roc"]
            row[f"deg_{name}_fraud_recall"] = gm["fraud_recall"]
            row[f"deg_{name}_fraud_rate"] = float(y_test[m].mean())

    # Robustness to camouflage edges (test-time)
    for r in CAMOUFLAGE_RATIOS:
        ei_cam = _camouflage_edges(g, r, seed)
        if model_name == "GCN":  # GCN caches normalisation; rebuild for new graph
            for c in [model.conv1, model.conv2]:
                c._cached_edge_index = None
        s_cam = _scores(model, g.x, ei_cam)[g.test_idx].cpu().numpy()
        cm = all_metrics(y_test, s_cam, thr)
        row[f"cam_{r}_auc_roc"] = cm["auc_roc"]
        row[f"cam_{r}_fraud_recall"] = cm["fraud_recall"]
        del ei_cam
    if model_name == "GCN":
        for c in [model.conv1, model.conv2]:
            c._cached_edge_index = None

    extra = {}
    if model_name in ("GAT", "FAGCN"):
        att_summary, att_hist = _attention_analysis(model, g)
        row.update(att_summary)
        if extras:
            extra["attention_hist"] = att_hist
    if extras:
        extra["test_scores"] = s_test.tolist()
        extra["test_labels"] = y_test.tolist()
    return row, extra

"""Technical and business metrics for fraud detection.

Technical  : AUC-ROC, AUC-PR (average precision), macro-F1, fraud recall,
             fraud precision, G-mean.
Business   : precision/recall when the trust-and-safety team can only review
             the top-k% riskiest users, and an expected cost per 1,000 users
             under stated cost assumptions (see COSTS - change them to match
             your scenario and say so in the report).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Assumed costs (AUD) for the fashion-marketplace scenario. These are
# illustrative assumptions, not measured values - state them in the report.
COSTS = {
    "missed_fraud": 120.0,  # harm from one undetected fake reviewer (lost sales, refunds, trust)
    "false_alarm": 8.0,     # analyst time to review one wrongly flagged genuine user
}
REVIEW_BUDGETS = [0.01, 0.05, 0.10]  # share of users the team can manually review


def best_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Pick the threshold that maximises macro-F1 (used on validation only)."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.01, 0.99, 99):
        f1 = f1_score(y_true, scores >= t, average="macro", zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = t, f1
    return float(best_t)


def classification_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = (scores >= threshold).astype(int)
    rec_fraud = recall_score(y_true, pred, pos_label=1, zero_division=0)
    rec_benign = recall_score(y_true, pred, pos_label=0, zero_division=0)
    out = {
        "auc_roc": roc_auc_score(y_true, scores),
        "auc_pr": average_precision_score(y_true, scores),
        "macro_f1": f1_score(y_true, pred, average="macro", zero_division=0),
        "fraud_recall": rec_fraud,
        "fraud_precision": precision_score(y_true, pred, pos_label=1, zero_division=0),
        "g_mean": float(np.sqrt(rec_fraud * rec_benign)),
        "threshold": threshold,
    }
    return out


def business_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    out = {}
    order = np.argsort(-scores)
    n, n_fraud = len(y_true), y_true.sum()
    for b in REVIEW_BUDGETS:
        k = max(1, int(round(b * n)))
        hits = y_true[order[:k]].sum()
        out[f"precision_at_{int(b*100)}pct"] = hits / k
        out[f"recall_at_{int(b*100)}pct"] = hits / n_fraud
    pred = scores >= threshold
    fn = int(((~pred) & (y_true == 1)).sum())
    fp = int((pred & (y_true == 0)).sum())
    cost = fn * COSTS["missed_fraud"] + fp * COSTS["false_alarm"]
    out["cost_per_1000_users"] = cost / n * 1000
    # Reference: cost of doing nothing (every fraudster missed)
    out["cost_per_1000_users_no_model"] = n_fraud * COSTS["missed_fraud"] / n * 1000
    out["false_negatives"] = fn
    out["false_positives"] = fp
    return out


def all_metrics(y_true, scores, threshold) -> dict:
    m = classification_metrics(y_true, scores, threshold)
    m.update(business_metrics(y_true, scores, threshold))
    return {k: float(v) for k, v in m.items()}

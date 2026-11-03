"""Amazon fraud graph (Dou et al., CARE-GNN, CIKM 2020) - the dataset cited
in the Week 11 lecture.

Nodes are Amazon users (reviewers) in the Musical Instruments category with
25 hand-crafted behaviour features. Label 1 = fraudulent reviewer.
Three relations connect users:
  * net_upu  - U-P-U: reviewed at least one same product
  * net_usu  - U-S-U: gave at least one same star rating within one week
  * net_uvu  - U-V-U: top-5% mutual review-text similarity (TF-IDF)
  * homo     - union of the three (single homogeneous graph)

Following CARE-GNN / PC-GNN / BWGNN, the first 3,305 nodes are unlabelled
and are kept in the graph but excluded from training and evaluation.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from dataclasses import dataclass

import numpy as np
import scipy.io
import scipy.sparse as sp
import torch
from sklearn.model_selection import train_test_split

from common.utils import DATA_DIR

AMAZON_URL = "https://raw.githubusercontent.com/YingtongDou/CARE-GNN/master/data/Amazon.zip"
RAW_DIR = DATA_DIR / "raw" / "amazon_fraud"
MAT_PATH = RAW_DIR / "Amazon.mat"
UNLABELLED_PREFIX = 3305
RELATIONS = ["homo", "net_upu", "net_usu", "net_uvu"]
RELATION_NAMES = {
    "homo": "All relations (homo)",
    "net_upu": "U-P-U (same product)",
    "net_usu": "U-S-U (same star rating, same week)",
    "net_uvu": "U-V-U (similar review text)",
}


def download_amazon(force: bool = False) -> None:
    if MAT_PATH.exists() and not force:
        return
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Amazon fraud dataset from {AMAZON_URL} ...")
    with urllib.request.urlopen(AMAZON_URL) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        zf.extractall(RAW_DIR)
    print(f"Saved to {MAT_PATH}")


@dataclass
class FraudGraph:
    x: torch.Tensor  # [N, F] standardised features
    y: torch.Tensor  # [N] labels (0 benign, 1 fraud; unlabelled prefix = 0 but unused)
    edge_index: torch.Tensor  # [2, E] undirected, no self loops
    relation: str
    train_idx: torch.Tensor
    val_idx: torch.Tensor
    test_idx: torch.Tensor
    degree: torch.Tensor  # [N] node degree in this relation

    @property
    def num_nodes(self) -> int:
        return self.x.shape[0]

    def to(self, device):
        for name in ["x", "y", "edge_index", "train_idx", "val_idx", "test_idx", "degree"]:
            setattr(self, name, getattr(self, name).to(device))
        return self


_MAT_CACHE: dict = {}


def _load_mat() -> dict:
    if "mat" not in _MAT_CACHE:
        download_amazon()
        _MAT_CACHE["mat"] = scipy.io.loadmat(MAT_PATH)
    return _MAT_CACHE["mat"]


def adjacency_to_edge_index(adj) -> torch.Tensor:
    adj = sp.coo_matrix(adj)
    adj = adj + adj.T  # make symmetric
    adj = sp.coo_matrix(adj)
    mask = adj.row != adj.col  # drop self loops
    rows, cols = adj.row[mask], adj.col[mask]
    # deduplicate
    keys = np.unique(rows.astype(np.int64) * adj.shape[0] + cols)
    rows, cols = keys // adj.shape[0], keys % adj.shape[0]
    return torch.from_numpy(np.vstack([rows, cols])).long()


# Dense relations are too large for full-batch attention on a 6 GB laptop GPU
# (GAT on the full 8.8M-edge homo graph needs roughly 7 GB). For these we keep
# at most MAX_DEGREE randomly sampled neighbours per user (fixed seed), then
# re-symmetrise. Sparse relations are used in full. Report this as a
# scalability constraint.
MAX_DEGREE = {"homo": 100, "net_usu": 100, "net_upu": None, "net_uvu": None}


def cap_degree(edge_index: torch.Tensor, num_nodes: int, max_degree: int,
               seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    src, dst = edge_index.numpy()
    order = np.argsort(src, kind="stable")
    src, dst = src[order], dst[order]
    starts = np.searchsorted(src, np.arange(num_nodes))
    ends = np.searchsorted(src, np.arange(num_nodes), side="right")
    keep_src, keep_dst = [], []
    for v in range(num_nodes):
        nb = dst[starts[v]:ends[v]]
        if len(nb) > max_degree:
            nb = rng.choice(nb, size=max_degree, replace=False)
        keep_src.append(np.full(len(nb), v))
        keep_dst.append(nb)
    s, d = np.concatenate(keep_src), np.concatenate(keep_dst)
    s, d = np.r_[s, d], np.r_[d, s]
    keys = np.unique(s.astype(np.int64) * num_nodes + d)
    return torch.from_numpy(np.vstack([keys // num_nodes, keys % num_nodes])).long()


def make_splits(labels: np.ndarray, train_ratio: float, val_ratio: float, seed: int):
    """Stratified split of labelled nodes. Test set is always 40% of labelled
    nodes; train/val are drawn from the remaining 60% so that the test set is
    the same size regardless of the label rate."""
    idx = np.arange(UNLABELLED_PREFIX, len(labels))
    y = labels[idx]
    rest_idx, test_idx = train_test_split(
        idx, test_size=0.4, stratify=y, random_state=seed
    )
    y_rest = labels[rest_idx]
    n_train = int(round(train_ratio * len(idx)))
    n_val = int(round(val_ratio * len(idx)))
    train_idx, rem = train_test_split(
        rest_idx, train_size=n_train, stratify=y_rest, random_state=seed
    )
    if n_val >= len(rem):
        val_idx = rem
    else:
        val_idx, _ = train_test_split(
            rem, train_size=n_val, stratify=labels[rem], random_state=seed
        )
    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


_EI_CACHE: dict = {}


def _edge_index(relation: str) -> torch.Tensor:
    """Edges used for training; degree-capped for dense relations. The graph
    is fixed (seed 0) across all runs so seeds only change splits/init."""
    if relation not in _EI_CACHE:
        mat = _load_mat()
        ei = adjacency_to_edge_index(mat[relation])
        cap = MAX_DEGREE.get(relation)
        if cap:
            ei = cap_degree(ei, mat["label"].shape[1], cap, seed=0)
        _EI_CACHE[relation] = ei
    return _EI_CACHE[relation]


def load_amazon(relation: str = "homo", train_ratio: float = 0.4,
                val_ratio: float = 0.2, seed: int = 0) -> FraudGraph:
    assert relation in RELATIONS, f"relation must be one of {RELATIONS}"
    mat = _load_mat()
    labels = mat["label"].ravel().astype(np.int64)
    feats = mat["features"].toarray().astype(np.float32)
    train_idx, val_idx, test_idx = make_splits(labels, train_ratio, val_ratio, seed)

    # Standardise with training-set statistics only (no test leakage)
    mu = feats[train_idx].mean(0, keepdims=True)
    sd = feats[train_idx].std(0, keepdims=True) + 1e-6
    feats = (feats - mu) / sd

    edge_index = _edge_index(relation)
    deg = torch.bincount(edge_index[0], minlength=len(labels))
    return FraudGraph(
        x=torch.from_numpy(feats),
        y=torch.from_numpy(labels),
        edge_index=edge_index,
        relation=relation,
        train_idx=torch.from_numpy(train_idx),
        val_idx=torch.from_numpy(val_idx),
        test_idx=torch.from_numpy(test_idx),
        degree=deg,
    )


def homophily_stats(relation: str) -> dict:
    """Edge homophily computed on edges whose two endpoints are labelled.

    * edge_homophily  - fraction of edges joining same-class nodes (lecture's h)
    * fraud_neighbour_fraud_ratio - for fraud nodes, the share of their
      labelled neighbours that are also fraud (lecture quotes ~7% for Amazon)
    * benign_neighbour_benign_ratio - same for benign nodes
    """
    mat = _load_mat()
    labels = mat["label"].ravel().astype(np.int64)

    def stats(ei):
        src, dst = ei
        keep = (src >= UNLABELLED_PREFIX) & (dst >= UNLABELLED_PREFIX)
        src, dst = src[keep], dst[keep]
        same = labels[src] == labels[dst]
        return {
            "num_edges_undirected": int(ei.shape[1] // 2),
            "avg_degree": float(ei.shape[1] / len(labels)),
            "edge_homophily": float(same.mean()),
            "fraud_neighbour_fraud_ratio": float(same[labels[src] == 1].mean()),
            "benign_neighbour_benign_ratio": float(same[labels[src] == 0].mean()),
        }

    out = {"relation": relation, "max_degree_cap": MAX_DEGREE.get(relation)}
    out.update({f"full_{k}": v for k, v in stats(adjacency_to_edge_index(mat[relation]).numpy()).items()})
    out.update({f"used_{k}": v for k, v in stats(_edge_index(relation).numpy()).items()})
    return out


def dataset_summary() -> dict:
    mat = _load_mat()
    labels = mat["label"].ravel().astype(np.int64)
    lab = labels[UNLABELLED_PREFIX:]
    return {
        "num_nodes": int(len(labels)),
        "num_labelled": int(len(lab)),
        "num_fraud": int(lab.sum()),
        "fraud_rate": float(lab.mean()),
        "num_features": int(mat["features"].shape[1]),
    }

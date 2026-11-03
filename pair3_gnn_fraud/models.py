"""Models compared in pair 3.

System A  - GAT   (Velickovic et al., ICLR 2018): attention-weighted
            neighbour averaging. Softmax weights are always positive, so
            every neighbour is *added* -> a low-pass filter (Week 11).
System B  - FAGCN (Bo et al., AAAI 2021): one signed weight per edge,
            alpha_ij = tanh(g^T [h_i || h_j]) in [-1, 1], so a neighbour can
            be added (low frequency) or subtracted (high frequency).

Baselines - MLP (ignores the graph; the lecture notes it can beat standard
            GNNs under heterophily) and GCN (classic low-pass GNN).

All models use the same hidden size and depth so the comparison is fair.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import FAConv, GATConv, GCNConv


class MLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim=2, dropout=0.5, **_):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, out_dim)
        self.dropout = dropout

    def forward(self, x, edge_index=None, **_):
        x = F.dropout(F.relu(self.lin1(x)), self.dropout, self.training)
        x = F.dropout(F.relu(self.lin2(x)), self.dropout, self.training)
        return self.out(x)


class GCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim=2, dropout=0.5, **_):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden, cached=True)
        self.conv2 = GCNConv(hidden, hidden, cached=True)
        self.out = nn.Linear(hidden, out_dim)
        self.dropout = dropout

    def forward(self, x, edge_index, **_):
        x = F.dropout(x, self.dropout, self.training)
        x = F.dropout(F.relu(self.conv1(x, edge_index)), self.dropout, self.training)
        x = F.relu(self.conv2(x, edge_index))
        return self.out(F.dropout(x, self.dropout, self.training))


class GAT(nn.Module):
    def __init__(self, in_dim, hidden, out_dim=2, dropout=0.5, heads=4, att_dropout=0.2, **_):
        super().__init__()
        assert hidden % heads == 0
        self.conv1 = GATConv(in_dim, hidden // heads, heads=heads, dropout=att_dropout)
        self.conv2 = GATConv(hidden, hidden // heads, heads=heads, dropout=att_dropout)
        self.out = nn.Linear(hidden, out_dim)
        self.dropout = dropout

    def forward(self, x, edge_index, return_attention=False, **_):
        x = F.dropout(x, self.dropout, self.training)
        x = F.dropout(F.elu(self.conv1(x, edge_index)), self.dropout, self.training)
        if return_attention:
            x, (att_ei, att) = self.conv2(x, edge_index, return_attention_weights=True)
            x = F.elu(x)
            return self.out(x), (att_ei, att.mean(dim=1))  # average over heads
        x = F.elu(self.conv2(x, edge_index))
        return self.out(F.dropout(x, self.dropout, self.training))


class FAGCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim=2, dropout=0.5, eps=0.3, layers=2,
                 att_dropout=0.2, **_):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList(
            [FAConv(hidden, eps=eps, dropout=att_dropout) for _ in range(layers)]
        )
        self.out = nn.Linear(hidden, out_dim)
        self.dropout = dropout

    def forward(self, x, edge_index, return_attention=False, **_):
        x = F.dropout(x, self.dropout, self.training)
        h0 = F.dropout(F.relu(self.inp(x)), self.dropout, self.training)
        h = h0
        att = None
        for i, conv in enumerate(self.convs):
            last = i == len(self.convs) - 1
            if return_attention and last:
                h, (att_ei, alpha) = conv(h, h0, edge_index, return_attention_weights=True)
                att = (att_ei, alpha.view(-1))
            else:
                h = conv(h, h0, edge_index)
        h = F.dropout(h, self.dropout, self.training)
        logits = self.out(h)
        return (logits, att) if return_attention else logits


MODELS = {"MLP": MLP, "GCN": GCN, "GAT": GAT, "FAGCN": FAGCN}
PAIR = ("GAT", "FAGCN")  # System A vs System B


def build_model(name: str, in_dim: int, cfg: dict) -> nn.Module:
    return MODELS[name](in_dim=in_dim, **cfg)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Pair 3: GAT vs FAGCN for fraudulent-reviewer detection

**Lecture:** Week 11, Graph Neural Networks under Heterophily
**Task:** rank marketplace users by fraud risk so a trust-and-safety team can review the riskiest first.

| | System A | System B |
|---|---|---|
| Model | GAT (Veličković et al., ICLR 2018) | FAGCN (Bo et al., AAAI 2021) |
| Core technique | softmax attention over neighbours (weights ≥ 0, low-pass) | signed per-edge weights via tanh (low + high frequency) |
| Baselines | MLP (no graph), GCN (Kipf & Welling, ICLR 2017) | |

## Files

| File | Purpose |
|---|---|
| `03_gnn_fraud_evaluation.ipynb` | Main notebook: runs everything, shows all tables and figures, with spaces for observations |
| `data.py` | Downloads and loads the Amazon fraud graph, splits, homophily statistics |
| `models.py` | MLP, GCN, GAT, FAGCN (same hidden size and depth for fairness) |
| `metrics.py` | Technical and business metrics; cost assumptions live in `COSTS` |
| `train.py` | One training run plus fairness, robustness and interpretability checks |
| `run_experiments.py` | All experiments, resumable, saves after every run |
| `analyze.py` | Builds report tables (`tables/`) and figures (`figures/`) |
| `build_notebook.py` | Regenerates the notebook from code |

## How to run

From the repo root:

```bash
python -m pair3_gnn_fraud.run_experiments --quick   # about 2 min sanity check
python -m pair3_gnn_fraud.run_experiments           # full evaluation, about 1-1.5 h on an RTX 3060 laptop GPU
python -m pair3_gnn_fraud.analyze                   # tables + figures for the latest run
```

Or open the notebook and run all cells. If a run stops, add `--resume` and it continues where it stopped.

Results are written to `results/pair3_gnn_fraud/<timestamp>/`:
`runs.csv` (one row per run), `tables/`, `figures/`, `extras/` (scores and edge weights, seed 0),
`homophily.json`, `config.json`, `env.json` (hardware and software), `log.txt`.

## Experimental setup

- **Data:** Amazon fraud graph (Dou et al., CARE-GNN, CIKM 2020): 11,944 users, 25 features, 9.5% fraud among the 8,639 labelled users. The first 3,305 users are unlabelled and kept only as graph context, as in CARE-GNN, PC-GNN and BWGNN.
- **Relations:** U-P-U (same product), U-S-U (same star rating within a week), U-V-U (similar review text), and Homo (union of all three).
- **Splits:** stratified. The test set is a fixed 40% of labelled users. Training uses 40% (main) or 1%, 5% and 10% (label efficiency). Validation is 20%.
- **Training:** Adam (lr 0.01, weight decay 5e-4), class-weighted cross-entropy, up to 1,000 epochs, early stopping on validation AUC-ROC (patience 50). A first run with a 300-epoch limit showed GAT had not converged (best epoch 292-300), so the limit was raised. Decision threshold chosen on validation macro-F1.
- **Seeds:** 5 per configuration. The paired t-test is the main significance test (Wilcoxon cannot go below p = 0.0625 with 5 pairs).
- **Dense relations:** Homo and U-S-U are capped at 100 sampled neighbours per user, because full-batch attention on 7–9M edges exceeds 6 GB of GPU memory. This is reported as a scalability limitation.

## Implementation statement

- **What was implemented:** MLP, GCN, GAT and FAGCN with the same depth and hidden size; training with early stopping; technical and business metrics (AUC-PR, AUC-ROC, Precision@5%, expected cost); label-efficiency, camouflage-robustness, degree-fairness and edge-weight analyses; paired tests over 5 seeds.
- **Where it ran:** Windows laptop, RTX 3060 6 GB; about 1–1.5 hours for the full run.
- **Data:** the Amazon fraud graph from the CARE-GNN repository, downloaded automatically by `data.py`.
- **Results:** `results/pair3_gnn_fraud/20261103_212145_full/` (tables `t0`–`t7`, figures `f1`–`f7`, per-run `runs.csv`, `homophily.json`).
- **Checks and fixes made while running:** full-batch attention on the dense relations ran out of GPU memory, so they were capped at 100 neighbours (reported as a limitation); a first run with a 300-epoch limit showed GAT had not converged (best epochs 292–300), so all models were rerun with a 1,000-epoch limit; results were kept in a JSON-lines log because runs with different columns broke the CSV.
- **User test:** reviewer questionnaire, see `user_test/`.
- Code was written with AI assistance (allowed for code by the unit announcement); I ran every experiment, checked the outputs against the results files, and found and fixed the problems listed below.

## Model card notes (governance)

- **Intended use:** prioritising human review of suspicious accounts. Not for automatic bans: a person decides.
- **Data:** public research dataset with anonymised, aggregated features. No personal information.
- **Risks:** false positives can wrongly penalise genuine sellers or reviewers. The fairness check covers low-activity (new) users, who are most exposed. Fraudsters adapt, as the camouflage test shows, so models need monitoring and retraining.
- **Licences:** dataset from the CARE-GNN repository (research use). Code uses PyTorch Geometric (MIT).

## References

- Veličković et al. *Graph Attention Networks.* ICLR 2018.
- Bo et al. *Beyond Low-frequency Information in Graph Convolutional Networks.* AAAI 2021.
- Kipf & Welling. *Semi-Supervised Classification with Graph Convolutional Networks.* ICLR 2017.
- Dou et al. *Enhancing Graph Neural Network-based Fraud Detectors against Camouflaged Fraudsters.* CIKM 2020.
- Zhu et al. *Beyond Homophily in Graph Neural Networks (H2GCN).* NeurIPS 2020.

"""Turn a run folder into report-ready tables and figures.

Usage (from the repo root):
    python -m pair3_gnn_fraud.analyze                 # latest run
    python -m pair3_gnn_fraud.analyze --run <folder>

Writes <run>/tables/*.csv + *.md and <run>/figures/*.png.
Statistical test: paired t-test and Wilcoxon signed-rank test across seeds
(same split and seed for GAT and FAGCN, so the pairing is valid).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import precision_recall_curve, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.plotting import TEXT_2, apply_style, colour_map, save  # noqa: E402
from common.utils import latest_run_dir, load_json  # noqa: E402
from pair3_gnn_fraud.data import RELATION_NAMES  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

PAIR_NAME = "pair3_gnn_fraud"
MODEL_ORDER = ["GAT", "FAGCN", "MLP", "GCN"]  # pair first, baselines after
COLOURS = colour_map(MODEL_ORDER)
KEY_METRICS = {
    "test_auc_roc": "AUC-ROC",
    "test_auc_pr": "AUC-PR",
    "test_macro_f1": "Macro-F1",
    "test_fraud_recall": "Fraud recall",
    "test_g_mean": "G-mean",
    "test_precision_at_5pct": "Precision@5%",
    "test_recall_at_5pct": "Recall@5%",
    "test_cost_per_1000_users": "Cost / 1k users (AUD)",
}
SHORT_REL = {"homo": "Homo (capped)", "net_upu": "U-P-U", "net_usu": "U-S-U (capped)", "net_uvu": "U-V-U"}


def mean_std(df, group, cols, fmt="{:.4f}"):
    g = df.groupby(group)[cols]
    m, s = g.mean(), g.std().fillna(0)
    out = m.copy().astype(object)
    for c in cols:
        out[c] = [f"{fmt.format(a)} ± {fmt.format(b)}" for a, b in zip(m[c], s[c])]
    return out, m, s


def order_models(df):
    present = [m for m in MODEL_ORDER if m in df["model"].unique()]
    return df.assign(model=pd.Categorical(df["model"], present, ordered=True))


def write_table(df, name, out_dir, index=True):
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=index)
    with open(out_dir / f"{name}.md", "w", encoding="utf-8") as f:
        f.write(df.to_markdown(index=index))


def paired_tests(main, metrics):
    rows = []
    for rel, d in main.groupby("relation"):
        a = d[d.model == "GAT"].sort_values("seed")
        b = d[d.model == "FAGCN"].sort_values("seed")
        common = sorted(set(a.seed) & set(b.seed))
        if len(common) < 2:
            continue
        a, b = a.set_index("seed").loc[common], b.set_index("seed").loc[common]
        for col, label in metrics.items():
            x, y = a[col].values, b[col].values
            diff = y - x
            t_p = stats.ttest_rel(y, x).pvalue if np.std(diff) > 0 else np.nan
            try:
                w_p = stats.wilcoxon(y, x).pvalue
            except ValueError:
                w_p = np.nan
            rows.append({
                "relation": SHORT_REL.get(rel, rel), "metric": label,
                "GAT_mean": x.mean(), "FAGCN_mean": y.mean(),
                "diff_FAGCN_minus_GAT": diff.mean(),
                "seeds": len(common), "paired_t_p": t_p, "wilcoxon_p": w_p,
                "FAGCN_wins": int((diff > 0).sum()) if "Cost" not in label else int((diff < 0).sum()),
            })
    return pd.DataFrame(rows)


def analyze(run_dir: Path) -> dict:
    apply_style()
    runs = pd.read_csv(run_dir / "runs.csv")
    homo = load_json(run_dir / "homophily.json")
    cfg = load_json(run_dir / "config.json")
    main_rel = cfg["args"]["main_relation"]
    tdir, fdir = run_dir / "tables", run_dir / "figures"
    out = {}

    # ---------- graph statistics ----------
    hs = pd.DataFrame(homo["relations"]).set_index("relation")
    hs.index = [SHORT_REL.get(r, r) for r in hs.index]
    write_table(hs.round(4), "t0_graph_statistics", tdir)
    out["graph_stats"] = hs

    main = order_models(runs[runs.exp == "main"])
    cols = [c for c in KEY_METRICS if c in main.columns]

    # ---------- T1 main results ----------
    t1, m1, _ = mean_std(main, ["relation", "model"], cols)
    t1 = t1.rename(columns=KEY_METRICS)
    t1.index = t1.index.set_levels([SHORT_REL.get(r, r) for r in t1.index.levels[0]], level=0)
    write_table(t1, "t1_main_results", tdir)
    out["main"] = t1

    # ---------- T2 GAT vs FAGCN significance ----------
    t2 = paired_tests(main, {k: v for k, v in KEY_METRICS.items() if k in cols})
    if len(t2):
        write_table(t2.round(4), "t2_gat_vs_fagcn_tests", tdir, index=False)
    out["tests"] = t2

    # ---------- T3 efficiency ----------
    eff_cols = ["params", "train_time_s", "time_per_epoch_ms", "best_epoch", "inference_ms", "peak_gpu_mb"]
    t3 = main.groupby(["relation", "model"], observed=True)[eff_cols].mean().round(2)
    write_table(t3, "t3_efficiency", tdir)
    out["efficiency"] = t3

    # ---------- T4 fairness across user activity ----------
    fair_cols = [c for c in main.columns if c.startswith("deg_")]
    if fair_cols:
        t4 = main[main.relation == main_rel].groupby("model", observed=True)[fair_cols].mean().round(4)
        write_table(t4, "t4_degree_fairness", tdir)
        out["fairness"] = t4

    # ---------- T5 camouflage robustness ----------
    cam_cols = ["test_auc_roc"] + [c for c in main.columns if c.startswith("cam_") and c.endswith("auc_roc")]
    t5 = main.groupby(["relation", "model"], observed=True)[cam_cols].mean()
    for c in cam_cols[1:]:
        t5[c.replace("auc_roc", "drop")] = t5["test_auc_roc"] - t5[c]
    write_table(t5.round(4), "t5_camouflage_robustness", tdir)
    out["robustness"] = t5

    # ---------- T6 interpretability: edge weights ----------
    att_cols = [c for c in main.columns if c.startswith("att_")]
    if att_cols:
        t6 = main[main.model.isin(["GAT", "FAGCN"])].groupby(["relation", "model"], observed=True)[att_cols].mean().round(4)
        write_table(t6, "t6_edge_weight_analysis", tdir)
        out["attention"] = t6

    # ---------- T7 label efficiency ----------
    lab = runs[(runs.relation == main_rel) & runs.model.isin(["MLP", "GAT", "FAGCN"])]
    lab = order_models(lab)
    t7, m7, s7 = mean_std(lab, ["train_ratio", "model"], ["test_auc_roc", "test_auc_pr", "test_macro_f1"])
    write_table(t7, "t7_label_efficiency", tdir)
    out["labels"] = t7

    # ================= FIGURES =================
    rels = [r for r in ["net_upu", "net_uvu", "net_usu", "homo"] if r in main.relation.unique()]
    models = [m for m in MODEL_ORDER if m in main.model.unique()]

    # F1: AUC-PR by relation (grouped bars), relations ordered by fraud-neighbour ratio
    for metric, label in [("test_auc_pr", "AUC-PR"), ("test_auc_roc", "AUC-ROC")]:
        fig, ax = plt.subplots(figsize=(8, 4))
        w = 0.8 / len(models)
        for i, mname in enumerate(models):
            vals = [m1.loc[(r, mname), metric] if (r, mname) in m1.index else np.nan for r in rels]
            errs = [main[(main.relation == r) & (main.model == mname)][metric].std() for r in rels]
            xs = np.arange(len(rels)) + (i - (len(models) - 1) / 2) * w
            ax.bar(xs, vals, w * 0.92, yerr=errs, color=COLOURS[mname], label=mname,
                   error_kw=dict(ecolor=TEXT_2, lw=1, capsize=2))
        ratio = {SHORT_REL.get(r, r): hs.loc[SHORT_REL.get(r, r), "used_fraud_neighbour_fraud_ratio"] for r in rels}
        ax.set_xticks(range(len(rels)))
        ax.set_xticklabels([f"{SHORT_REL[r]}\nfraud→fraud {ratio[SHORT_REL[r]]:.0%}" for r in rels])
        ax.set_ylabel(f"Test {label} (mean ± sd, {main.seed.nunique()} seeds)")
        ax.set_title(f"{label} by relation: GAT vs FAGCN with MLP / GCN baselines")
        ax.set_ylim(0, 1.05)
        ax.legend(ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, -0.2))
        save(fig, fdir / f"f1_{metric}_by_relation.png")

    # F2: label efficiency
    fig, ax = plt.subplots(figsize=(6, 4))
    for mname in [m for m in MODEL_ORDER if m in lab.model.unique()]:
        d = m7.xs(mname, level="model")["test_auc_pr"]
        e = s7.xs(mname, level="model")["test_auc_pr"]
        ax.errorbar(d.index * 100, d.values, yerr=e.values, marker="o", color=COLOURS[mname], label=mname, capsize=3)
        ax.annotate(mname, (d.index[-1] * 100, d.values[-1]), xytext=(6, 0), textcoords="offset points",
                    color=TEXT_2, va="center", fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 10, 40]); ax.set_xticklabels(["1%", "5%", "10%", "40%"])
    ax.set_xlabel("Share of users with known labels (training)")
    ax.set_ylabel("Test AUC-PR")
    ax.set_title(f"Label efficiency on {SHORT_REL.get(main_rel, main_rel)}")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save(fig, fdir / "f2_label_efficiency.png")

    # F3: camouflage robustness (main relation)
    d = t5.xs(main_rel, level="relation")
    ratios = [0.0] + [float(c.split("_")[1]) for c in cam_cols[1:]]
    fig, ax = plt.subplots(figsize=(6, 4))
    for mname in [m for m in MODEL_ORDER if m in d.index]:
        ax.plot(ratios, d.loc[mname, cam_cols].values, marker="o", color=COLOURS[mname], label=mname)
    ax.set_xlabel("Camouflage edges added per fraudster (× its degree)")
    ax.set_ylabel("Test AUC-ROC")
    ax.set_title(f"Robustness to camouflage on {SHORT_REL.get(main_rel, main_rel)}")
    ax.legend()
    save(fig, fdir / "f3_camouflage_robustness.png")

    # F4: fairness by degree group
    if fair_cols:
        fig, ax = plt.subplots(figsize=(6, 4))
        groups = ["low", "mid", "high"]
        w = 0.8 / len(models)
        for i, mname in enumerate([m for m in MODEL_ORDER if m in t4.index]):
            vals = [t4.loc[mname, f"deg_{g}_auc_roc"] for g in groups]
            ax.bar(np.arange(3) + (i - (len(models) - 1) / 2) * w, vals, w * 0.92, color=COLOURS[mname], label=mname)
        ax.set_xticks(range(3)); ax.set_xticklabels(["Low-activity users", "Mid", "High-activity users"])
        ax.set_ylabel("Test AUC-ROC"); ax.set_ylim(0, 1.05)
        ax.set_title(f"Performance by user activity (degree) on {SHORT_REL.get(main_rel, main_rel)}")
        ax.legend(ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, -0.12))
        save(fig, fdir / "f4_degree_fairness.png")

    # F5: ROC + PR curves (seed 0, main relation)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    found = False
    for mname in MODEL_ORDER:
        p = run_dir / "extras" / f"{mname}_{main_rel}_seed0.json"
        if not p.exists():
            continue
        found = True
        ex = load_json(p)
        y, s = np.array(ex["test_labels"]), np.array(ex["test_scores"])
        fpr, tpr, _ = roc_curve(y, s)
        prec, rec, _ = precision_recall_curve(y, s)
        axes[0].plot(fpr, tpr, color=COLOURS[mname], label=mname)
        axes[1].plot(rec, prec, color=COLOURS[mname], label=mname)
    if found:
        axes[0].plot([0, 1], [0, 1], ls="--", color=TEXT_2, lw=1)
        axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate"); axes[0].set_title("ROC curve")
        axes[1].set_xlabel("Recall (fraud)"); axes[1].set_ylabel("Precision (fraud)"); axes[1].set_title("Precision-recall curve")
        for a in axes:
            a.grid(True, axis="both"); a.legend()
        fig.suptitle(f"{SHORT_REL.get(main_rel, main_rel)}, seed 0", color=TEXT_2, fontsize=10)
        save(fig, fdir / "f5_roc_pr_curves.png")
    else:
        plt.close(fig)

    # F6: edge-weight distributions by edge type
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    etypes = ["benign_benign", "fraud_benign", "fraud_fraud"]
    ecol = colour_map(["benign_benign", "fraud_benign", "fraud_fraud", "x"])
    any_att = False
    for ax, mname in zip(axes, ["GAT", "FAGCN"]):
        p = run_dir / "extras" / f"{mname}_{main_rel}_seed0.json"
        if not p.exists():
            continue
        h = load_json(p).get("attention_hist")
        if not h:
            continue
        any_att = True
        w = np.array(h["weights"]); et = np.array(h["edge_type"])
        bins = np.linspace(w.min(), w.max(), 50)
        for e in etypes:
            if (et == e).sum():
                ax.hist(w[et == e], bins=bins, density=True, histtype="step", lw=2,
                        color=ecol[e], label=e.replace("_", "–"))
        ax.set_title(f"{mname}: {'softmax attention (≥0)' if mname == 'GAT' else 'signed weight tanh (−1..1)'}")
        ax.set_xlabel("Edge weight (last layer)"); ax.set_ylabel("Density"); ax.legend()
    if any_att:
        save(fig, fdir / "f6_edge_weight_distributions.png")
    else:
        plt.close(fig)

    # F7: accuracy vs training cost
    fig, ax = plt.subplots(figsize=(6, 4))
    eff = main.groupby(["relation", "model"], observed=True)[["train_time_s", "test_auc_pr"]].mean().reset_index()
    markers = dict(zip(["net_upu", "net_uvu", "net_usu", "homo"], ["o", "s", "^", "D"]))
    for _, r in eff.iterrows():
        ax.scatter(r.train_time_s, r.test_auc_pr, color=COLOURS[r.model], marker=markers.get(r.relation, "o"),
                   s=60, edgecolor="white", linewidth=1.5)
    for mname in models:
        ax.scatter([], [], color=COLOURS[mname], label=mname)
    for rel in rels:
        ax.scatter([], [], color=TEXT_2, marker=markers[rel], label=SHORT_REL[rel])
    ax.set_xscale("log"); ax.set_xlabel("Training time per run (s, log scale)"); ax.set_ylabel("Test AUC-PR")
    ax.set_title("Accuracy vs training cost"); ax.grid(True, axis="both")
    ax.legend(ncol=2, fontsize=8)
    save(fig, fdir / "f7_accuracy_vs_cost.png")

    print(f"Tables -> {tdir}\nFigures -> {fdir}")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=None)
    a = p.parse_args()
    run = a.run or latest_run_dir(PAIR_NAME)
    analyze(run)

"""Turn a pair-2 run folder into report-ready tables and figures.

Usage (from the repo root):
    python -m pair2_flow_vs_diffusion.analyze              # latest run
    python -m pair2_flow_vs_diffusion.analyze --run <folder>

Writes <run>/tables/*.csv + *.md and <run>/figures/*.png.
Statistical test: paired t-test across training seeds at matched NFE
(DDIM vs Euler with the same number of network evaluations).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402

from common.plotting import SERIES, TEXT_2, apply_style, save  # noqa: E402
from common.utils import latest_run_dir, load_json  # noqa: E402
from pair2_flow_vs_diffusion.data import CLASSES  # noqa: E402

PAIR_NAME = "pair2_flow_vs_diffusion"
COL = {"DDPM": SERIES[0], "FlowMatching": SERIES[1]}
LABEL = {"ddim": "DDPM + DDIM sampler", "ddpm": "DDPM ancestral (1000 steps)",
         "euler": "Flow Matching + Euler", "heun": "Flow Matching + Heun"}
STYLE = {"ddim": "-", "ddpm": "", "euler": "-", "heun": "--"}
QUALITY = ["fid", "precision", "recall", "class_acc", "usable_rate", "diversity_ratio"]
# Assumption for the business view: cloud GPU of similar class, AUD per hour.
GPU_COST_PER_HOUR_AUD = 0.80


def write_table(df, name, out_dir, index=True):
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=index)
    with open(out_dir / f"{name}.md", "w", encoding="utf-8") as f:
        f.write(df.to_markdown(index=index))


def mean_sd(df, keys, cols, fmt="{:.3f}"):
    g = df.groupby(keys)[cols]
    m, s = g.mean(), g.std().fillna(0)
    out = m.copy().astype(object)
    for c in cols:
        out[c] = [f"{fmt.format(a)} ± {fmt.format(b)}" for a, b in zip(m[c], s[c])]
    return out, m, s


def analyze(run_dir: Path) -> dict:
    apply_style()
    runs = pd.read_csv(run_dir / "runs.csv")
    ref = load_json(run_dir / "reference.json")
    tdir, fdir = run_dir / "tables", run_dir / "figures"
    runs["ms_per_image"] = runs["sec_per_image"] * 1000
    main = runs[runs.guidance == 2.0]
    out = {"reference": ref}

    # ---------- T1 quality vs sampling steps ----------
    cols = QUALITY + ["ms_per_image"]
    t1, m1, s1 = mean_sd(main, ["method", "sampler", "steps", "nfe"], cols)
    write_table(t1, "t1_quality_vs_steps", tdir)
    out["quality_vs_steps"] = t1

    # ---------- T2 matched-budget comparison (DDIM vs Euler at same NFE) ----------
    rows = []
    a = main[main.sampler == "ddim"]
    b = main[main.sampler == "euler"]
    for nfe in sorted(set(a.nfe) & set(b.nfe)):
        xa = a[a.nfe == nfe].set_index("seed")
        xb = b[b.nfe == nfe].set_index("seed")
        seeds = sorted(set(xa.index) & set(xb.index))
        for metric in ["fid", "precision", "recall", "class_acc", "usable_rate"]:
            va, vb = xa.loc[seeds, metric].values, xb.loc[seeds, metric].values
            p = stats.ttest_rel(vb, va).pvalue if len(seeds) > 1 and np.std(vb - va) > 0 else np.nan
            better = (vb < va) if metric == "fid" else (vb > va)
            rows.append({"nfe": nfe, "metric": metric, "DDPM_DDIM": va.mean(), "FlowMatching_Euler": vb.mean(),
                         "diff_FM_minus_DDPM": (vb - va).mean(), "seeds": len(seeds),
                         "paired_t_p": p, "FM_better_seeds": int(better.sum())})
    t2 = pd.DataFrame(rows)
    if len(t2):
        write_table(t2.round(4), "t2_matched_nfe_tests", tdir, index=False)
    out["matched_tests"] = t2

    # ---------- T3 best configuration and steps needed to reach a quality target ----------
    best = m1.reset_index().sort_values("fid").groupby("method").head(1).set_index("method")
    target = 1.2 * best["fid"].min()
    reach = []
    for (meth, smp), d in m1.reset_index().groupby(["method", "sampler"]):
        ok = d[d.fid <= target].sort_values("nfe")
        reach.append({"method": meth, "sampler": smp, "fid_target": target,
                      "min_nfe_to_reach_target": int(ok.nfe.iloc[0]) if len(ok) else np.nan,
                      "ms_per_image_at_that_nfe": float(ok.ms_per_image.iloc[0]) if len(ok) else np.nan})
    t3 = pd.DataFrame(reach)
    write_table(best[["sampler", "steps", "nfe"] + cols].round(4), "t3a_best_config", tdir)
    write_table(t3.round(3), "t3b_steps_to_target_quality", tdir, index=False)
    out["best"], out["reach"] = best, t3

    # ---------- T4 guidance trade-off ----------
    gs = runs[runs.sampler.isin(["ddim", "euler"]) & (runs.steps == 50)]
    t4, m4, s4 = mean_sd(gs, ["method", "guidance"], ["fid", "precision", "recall", "class_acc", "diversity_ratio"])
    write_table(t4, "t4_guidance_tradeoff", tdir)
    out["guidance"] = t4

    # ---------- T5 training efficiency ----------
    if (run_dir / "train_summary.csv").exists():
        ts = pd.read_csv(run_dir / "train_summary.csv")
        t5 = ts.groupby("method")[["params", "train_time_s", "train_peak_gpu_mb", "epochs"]].agg(["mean", "std"]).round(1)
        write_table(t5, "t5_training_cost", tdir)
        out["training"] = t5

    # ---------- T6 memorisation / privacy ----------
    t6 = main.groupby(["method", "sampler", "steps"])[["mem_nn_median", "mem_nn_median_test_ref", "mem_near_copy_share"]].mean()
    write_table(t6.round(4), "t6_memorisation", tdir)
    out["memorisation"] = t6

    # ---------- T7 business view at each model's best configuration ----------
    biz = []
    for meth, r in best.iterrows():
        sec = r.ms_per_image / 1000
        biz.append({
            "method": meth, "config": f"{r.sampler}-{int(r.steps)}",
            "images_per_minute": 60 / sec,
            "usable_images_per_minute": 60 / sec * r.usable_rate,
            "minutes_for_10k_catalogue_images": 10000 * sec / 60,
            "gpu_cost_aud_per_10k_usable": 10000 / max(r.usable_rate, 1e-9) * sec / 3600 * GPU_COST_PER_HOUR_AUD,
        })
    # and at a fast setting (10 NFE)
    for meth, smp in [("DDPM", "ddim"), ("FlowMatching", "euler")]:
        key = (meth, smp)
        d = m1.reset_index()
        d = d[(d.method == meth) & (d.sampler == smp) & (d.nfe == 10)]
        if len(d):
            r = d.iloc[0]
            sec = r.ms_per_image / 1000
            biz.append({"method": meth, "config": f"{smp}-10 (fast)", "images_per_minute": 60 / sec,
                        "usable_images_per_minute": 60 / sec * r.usable_rate,
                        "minutes_for_10k_catalogue_images": 10000 * sec / 60,
                        "gpu_cost_aud_per_10k_usable": 10000 / max(r.usable_rate, 1e-9) * sec / 3600 * GPU_COST_PER_HOUR_AUD})
    t7 = pd.DataFrame(biz).set_index(["method", "config"]).round(3)
    write_table(t7, "t7_business_throughput", tdir)
    out["business"] = t7

    # ---------- T8 per-class accuracy at best config ----------
    cls_cols = [c for c in runs.columns if c.startswith("class_acc_")]
    rows = {}
    for meth, r in best.iterrows():
        d = main[(main.method == meth) & (main.sampler == r.sampler) & (main.steps == r.steps)]
        rows[meth] = d[cls_cols].mean().values
    t8 = pd.DataFrame(rows, index=[CLASSES[int(c.split("_")[-1])] for c in cls_cols]).round(4)
    write_table(t8, "t8_per_class_accuracy", tdir)
    out["per_class"] = t8

    # ================= FIGURES =================
    # F1: FID vs NFE (main result)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for (meth, smp), d in m1.reset_index().groupby(["method", "sampler"]):
        sd = s1.reset_index()
        e = sd[(sd.method == meth) & (sd.sampler == smp)].sort_values("nfe")["fid"].values
        d = d.sort_values("nfe")
        if smp == "ddpm":
            ax.errorbar(d.nfe, d.fid, yerr=e, fmt="D", color=COL[meth], label=LABEL[smp], capsize=3, ms=8)
        else:
            ax.errorbar(d.nfe, d.fid, yerr=e, ls=STYLE[smp], marker="o", color=COL[meth], label=LABEL[smp], capsize=3)
    ax.axhline(ref["fid_real_vs_real"], color=TEXT_2, lw=1, ls=":")
    ax.annotate("real vs real (floor)", (ax.get_xlim()[0], ref["fid_real_vs_real"]), xytext=(4, 4),
                textcoords="offset points", color=TEXT_2, fontsize=8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Network evaluations per image (NFE, log scale)")
    ax.set_ylabel("FID (log scale, lower is better)")
    ax.set_title("Image quality vs sampling cost")
    ax.grid(True, axis="both")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    save(fig, fdir / "f1_fid_vs_nfe.png")

    # F2: FID vs wall-clock time per image
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for (meth, smp), d in m1.reset_index().groupby(["method", "sampler"]):
        d = d.sort_values("ms_per_image")
        ax.plot(d.ms_per_image, d.fid, ls=STYLE[smp] or "none", marker="D" if smp == "ddpm" else "o",
                color=COL[meth], label=LABEL[smp])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Milliseconds per image on this GPU (log scale)"); ax.set_ylabel("FID (log scale)")
    ax.set_title("Image quality vs generation time")
    ax.grid(True, axis="both")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    save(fig, fdir / "f2_fid_vs_time.png")

    # F3: precision and recall vs NFE
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, metric, title in zip(axes, ["precision", "recall"], ["Precision (fidelity)", "Recall (coverage)"]):
        for (meth, smp), d in m1.reset_index().groupby(["method", "sampler"]):
            d = d.sort_values("nfe")
            ax.plot(d.nfe, d[metric], ls=STYLE[smp] or "none", marker="D" if smp == "ddpm" else "o",
                    color=COL[meth], label=LABEL[smp])
        ax.set_xscale("log"); ax.set_xlabel("NFE (log scale)"); ax.set_title(title); ax.set_ylim(0, 1.02)
        ax.grid(True, axis="both")
    axes[0].legend(fontsize=8)
    save(fig, fdir / "f3_precision_recall_vs_nfe.png")

    # F4: training curves (separate panels: the two losses are on different scales)
    if (run_dir / "train_history.csv").exists():
        th = pd.read_csv(run_dir / "train_history.csv")
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
        for ax, meth in zip(axes[:2], ["DDPM", "FlowMatching"]):
            d = th[th.method == meth].groupby("epoch")["train_loss"].agg(["mean", "std"]).reset_index()
            ax.plot(d.epoch, d["mean"], color=COL[meth])
            ax.fill_between(d.epoch, d["mean"] - d["std"], d["mean"] + d["std"], color=COL[meth], alpha=0.2, lw=0)
            ax.set_title(f"{meth} training loss"); ax.set_xlabel("Epoch")
            ax.set_ylabel("noise MSE" if meth == "DDPM" else "velocity MSE")
        if "quick_fid" in th.columns:
            for meth in ["DDPM", "FlowMatching"]:
                d = th[(th.method == meth) & th.quick_fid.notna()].groupby("epoch")["quick_fid"].mean()
                axes[2].plot(d.index, d.values, marker="o", color=COL[meth], label=meth)
            axes[2].set_title("Quality during training (50 steps)"); axes[2].set_xlabel("Epoch")
            axes[2].set_ylabel("FID (1,000 samples)"); axes[2].legend()
        save(fig, fdir / "f4_training_curves.png")

    # F5: guidance trade-off
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for meth in ["DDPM", "FlowMatching"]:
        if meth not in m4.index.get_level_values(0):
            continue
        d = m4.xs(meth, level="method")
        axes[0].plot(d.index, d["fid"], marker="o", color=COL[meth], label=meth)
        axes[1].plot(d.index, d["recall"], marker="o", color=COL[meth], label=meth)
    axes[0].set_title("FID vs guidance scale"); axes[0].set_ylabel("FID")
    axes[1].set_title("Recall (diversity) vs guidance scale"); axes[1].set_ylabel("Recall")
    for ax in axes:
        ax.set_xlabel("Classifier-free guidance w (50 steps)"); ax.legend()
    save(fig, fdir / "f5_guidance_tradeoff.png")

    # F6: per-class accuracy
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.4
    for i, meth in enumerate([m for m in ["DDPM", "FlowMatching"] if m in t8.columns]):
        ax.bar(np.arange(len(t8)) + (i - 0.5) * w, t8[meth], w * 0.92, color=COL[meth], label=meth)
    ax.set_xticks(range(len(t8))); ax.set_xticklabels(t8.index, rotation=30, ha="right")
    ax.set_ylabel("Generated images classified as requested"); ax.set_ylim(0, 1.05)
    ax.set_title("Controllability by product category (best configuration)")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    save(fig, fdir / "f6_per_class_accuracy.png")

    print(f"Tables -> {tdir}\nFigures -> {fdir}")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=None)
    a = p.parse_args()
    analyze(a.run or latest_run_dir(PAIR_NAME))

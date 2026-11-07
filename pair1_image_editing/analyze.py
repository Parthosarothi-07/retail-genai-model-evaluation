"""Report tables and figures for pair 1.

Usage:
    python -m pair1_image_editing.analyze --run <results folder>

Statistical test: for each (product, scene) pair, scores are averaged over
seeds, then DreamBooth and IP-Adapter (scale 0.6) are compared with a
Wilcoxon signed-rank test and a paired t-test (5 products x 10 scenes = 50 pairs).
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
from common.utils import load_json  # noqa: E402

ORDER = ["base", "dreambooth", "ip_0.6", "ip_0.4", "ip_0.8"]
NAMES = {"base": "Plain SD 1.5 (no product)", "dreambooth": "DreamBooth-LoRA (A)",
         "ip_0.6": "IP-Adapter 0.6 (B)", "ip_0.4": "IP-Adapter 0.4", "ip_0.8": "IP-Adapter 0.8"}
COL = {"dreambooth": SERIES[0], "ip_0.6": SERIES[1], "base": SERIES[2], "ip_0.4": SERIES[1], "ip_0.8": SERIES[1]}
# Business assumptions (state them in the report)
GPU_COST_PER_HOUR_AUD = 0.80
ONBOARD_PRODUCTS, IMAGES_PER_PRODUCT = 100, 20


def write_table(df, name, out_dir, index=True):
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=index)
    with open(out_dir / f"{name}.md", "w", encoding="utf-8") as f:
        f.write(df.to_markdown(index=index))


def fmt(m, s):
    return f"{m:.3f} ± {s:.3f}"


def analyze(run: Path) -> dict:
    apply_style()
    runs = pd.read_csv(run / "runs.csv")
    groups = pd.read_csv(run / "groups.csv")
    train = pd.read_csv(run / "train_summary.csv") if (run / "train_summary.csv").exists() else pd.DataFrame()
    ref = load_json(run / "reference.json")
    tdir, fdir = run / "tables", run / "figures"
    methods = [m for m in ORDER if m in runs.method.unique()]
    out = {"reference": ref}

    # ---------- T1 main results ----------
    rows = []
    for m in methods:
        r, g = runs[runs.method == m], groups[groups.method == m]
        rows.append({"method": NAMES[m], "images": len(r),
                     "DINO (fidelity)": fmt(r.dino.mean(), r.dino.std()),
                     "CLIP-I (fidelity)": fmt(r.clip_i.mean(), r.clip_i.std()),
                     "CLIP-T (prompt)": fmt(r.clip_t.mean(), r.clip_t.std()),
                     "Diversity": fmt(g.diversity.mean(), g.diversity.std()),
                     "Max DINO to a real photo": fmt(r.max_dino.mean(), r.max_dino.std()),
                     "s / image": f"{g.sec_per_image.mean():.2f}",
                     "NSFW-flagged": int(g.n_nsfw_flagged.sum())})
    real = pd.DataFrame(ref).T
    rows.append({"method": "Real photos vs each other (ceiling)", "images": int(real.n_photos.sum()),
                 "DINO (fidelity)": f"{real.dino_real_vs_real.mean():.3f}",
                 "CLIP-I (fidelity)": f"{real.clip_i_real_vs_real.mean():.3f}"})
    t1 = pd.DataFrame(rows).set_index("method")
    write_table(t1, "t1_main_results", tdir)
    out["main"] = t1

    # ---------- T2 per product ----------
    t2 = runs[runs.method.isin(["base", "dreambooth", "ip_0.6"])].pivot_table(
        index="subject", columns="method", values=["dino", "clip_t"], aggfunc="mean").round(3)
    t2[("dino", "real_vs_real")] = real.dino_real_vs_real.round(3)
    write_table(t2, "t2_per_product", tdir)
    out["per_product"] = t2

    # ---------- T3 paired tests DreamBooth vs IP-Adapter ----------
    a = runs[runs.method == "dreambooth"].groupby(["subject", "prompt_idx"])[["dino", "clip_i", "clip_t"]].mean()
    b = runs[runs.method == "ip_0.6"].groupby(["subject", "prompt_idx"])[["dino", "clip_i", "clip_t"]].mean()
    ga = groups[groups.method == "dreambooth"].set_index(["subject", "prompt_idx"])["diversity"]
    gb = groups[groups.method == "ip_0.6"].set_index(["subject", "prompt_idx"])["diversity"]
    a = a.join(ga); b = b.join(gb)
    idx = a.index.intersection(b.index)
    trows = []
    for col in ["dino", "clip_i", "clip_t", "diversity"]:
        x, y = a.loc[idx, col].values, b.loc[idx, col].values
        ok = ~(np.isnan(x) | np.isnan(y))
        x, y = x[ok], y[ok]
        if len(x) < 2:
            continue
        trows.append({"metric": col, "pairs": len(x), "DreamBooth": x.mean(), "IP-Adapter": y.mean(),
                      "diff_DB_minus_IP": (x - y).mean(), "DB_wins": int((x > y).sum()),
                      "wilcoxon_p": stats.wilcoxon(x, y).pvalue if np.any(x != y) else np.nan,
                      "paired_t_p": stats.ttest_rel(x, y).pvalue})
    t3 = pd.DataFrame(trows)
    write_table(t3.round(4), "t3_dreambooth_vs_ipadapter_tests", tdir, index=False)
    out["tests"] = t3

    # ---------- T4 IP-Adapter scale trade-off (seeds 0-1 only, so every scale has the same seeds) ----------
    ip = runs[runs.method.str.startswith("ip_") & runs.seed.isin([0, 1])].copy()
    ip["scale"] = ip.method.str.split("_").str[1].astype(float)
    t4 = ip.groupby("scale")[["dino", "clip_i", "clip_t"]].agg(["mean", "std"]).round(3)
    db01 = runs[(runs.method == "dreambooth") & runs.seed.isin([0, 1])][["dino", "clip_i", "clip_t"]].mean().round(3)
    write_table(t4, "t4_ipadapter_scale", tdir)
    out["scale"], out["db_seed01"] = t4, db01

    # ---------- T5 cost and business view ----------
    gen = groups.groupby("method").sec_per_image.mean()
    setup_db = train.train_time_s.mean() if len(train) else np.nan
    crow = []
    for m, setup, storage in [("dreambooth", setup_db, train.lora_size_mb.mean() if len(train) else np.nan),
                              ("ip_0.6", 0.0, 0.0)]:
        if m not in gen:
            continue
        total_s = ONBOARD_PRODUCTS * (setup + IMAGES_PER_PRODUCT * gen[m])
        crow.append({"method": NAMES[m], "setup_per_new_product_s": setup,
                     "extra_storage_per_product_mb": storage, "generation_s_per_image": gen[m],
                     f"gpu_hours_{ONBOARD_PRODUCTS}_products_x_{IMAGES_PER_PRODUCT}_images": total_s / 3600,
                     "gpu_cost_aud": total_s / 3600 * GPU_COST_PER_HOUR_AUD})
    t5 = pd.DataFrame(crow).set_index("method").round(3)
    if len(train):
        t5.loc[NAMES["dreambooth"], "train_peak_gpu_mb"] = round(train.train_peak_gpu_mb.mean(), 1)
        t5.loc[NAMES["dreambooth"], "trainable_params"] = int(train.lora_params.mean())
    write_table(t5, "t5_cost_business", tdir)
    out["cost"] = t5

    # ---------- T6 prompt-following by scene ----------
    t6 = runs[runs.method.isin(["dreambooth", "ip_0.6"])].pivot_table(
        index="prompt_idx", columns="method", values="clip_t", aggfunc="mean").round(3)
    from pair1_image_editing.data import PROMPTS
    t6.index = [PROMPTS[i].format("[product]") if i < len(PROMPTS) else i for i in t6.index]
    write_table(t6, "t6_prompt_following_by_scene", tdir)
    out["by_scene"] = t6

    # ================= FIGURES =================
    # F1: fidelity vs prompt-following
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for m in [x for x in ["base", "dreambooth", "ip_0.6"] if x in methods]:
        d = runs[runs.method == m].groupby("subject")[["dino", "clip_t"]].mean()
        ax.scatter(d.clip_t, d.dino, color=COL[m], s=40, alpha=0.5, edgecolor="white")
        mm = runs[runs.method == m][["dino", "clip_t"]].mean()
        ax.scatter(mm.clip_t, mm.dino, color=COL[m], s=160, marker="D", edgecolor="white", linewidth=1.5,
                   label=NAMES[m])
    ax.axhline(real.dino_real_vs_real.mean(), color=TEXT_2, ls=":", lw=1)
    ax.annotate("real photos vs each other", (ax.get_xlim()[0], real.dino_real_vs_real.mean()),
                xytext=(4, 4), textcoords="offset points", color=TEXT_2, fontsize=8)
    ax.set_xlabel("CLIP-T: follows the scene prompt →"); ax.set_ylabel("DINO: looks like the real product →")
    ax.set_title("Product fidelity vs prompt-following\n(diamonds = overall mean, dots = each product)")
    ax.grid(True, axis="both"); ax.legend(fontsize=8, loc="best")
    save(fig, fdir / "f1_fidelity_vs_prompt.png")

    # F2: per-product fidelity
    fig, ax = plt.subplots(figsize=(8, 4))
    show = [m for m in ["base", "dreambooth", "ip_0.6"] if m in methods]
    subj = sorted(runs.subject.unique())
    w = 0.8 / (len(show) + 1)
    for i, m in enumerate(show):
        vals = [runs[(runs.method == m) & (runs.subject == s)].dino.mean() for s in subj]
        ax.bar(np.arange(len(subj)) + (i - len(show) / 2) * w, vals, w * 0.92, color=COL[m], label=NAMES[m])
    ax.bar(np.arange(len(subj)) + (len(show) / 2) * w, [ref[s]["dino_real_vs_real"] for s in subj], w * 0.92,
           color="#c9c8c2", label="Real vs real (ceiling)")
    ax.set_xticks(range(len(subj))); ax.set_xticklabels([s.replace("_", "\n") for s in subj])
    ax.set_ylabel("DINO similarity to the real product"); ax.set_ylim(0, 1)
    ax.set_title("Product fidelity by product")
    ax.legend(ncol=2, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    save(fig, fdir / "f2_fidelity_by_product.png")

    # F3: IP-Adapter scale trade-off
    if len(t4) > 1:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        for ax, col, title in [(axes[0], "dino", "DINO (product fidelity)"), (axes[1], "clip_t", "CLIP-T (prompt-following)")]:
            ax.errorbar(t4.index, t4[(col, "mean")], yerr=t4[(col, "std")], marker="o", color=COL["ip_0.6"],
                        capsize=3, label="IP-Adapter")
            ax.axhline(db01[col], color=COL["dreambooth"], ls="--", lw=2, label="DreamBooth-LoRA")
            ax.set_xlabel("IP-Adapter scale"); ax.set_title(title); ax.legend(fontsize=8)
        save(fig, fdir / "f3_ipadapter_scale_tradeoff.png")

    # F4: cost
    if len(t5):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        labels = list(t5.index)
        cols = [COL["dreambooth"] if "Dream" in l else COL["ip_0.6"] for l in labels]
        axes[0].barh(labels, t5["setup_per_new_product_s"] / 60, color=cols)
        axes[0].set_xlabel("Minutes of GPU time before a new product can be used")
        axes[0].set_title("Setup per new product")
        axes[1].barh(labels, t5["generation_s_per_image"], color=cols)
        axes[1].set_xlabel("Seconds per generated image (T4 GPU)")
        axes[1].set_title("Generation speed")
        for ax in axes:
            ax.grid(True, axis="x"); ax.grid(False, axis="y")
        save(fig, fdir / "f4_cost.png")

    print(f"Tables -> {tdir}\nFigures -> {fdir}")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    analyze(p.parse_args().run)

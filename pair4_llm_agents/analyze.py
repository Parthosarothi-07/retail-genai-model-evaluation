"""Report tables and figures for pair 4.

Usage (from the repo root):
    python -m pair4_llm_agents.analyze              # latest run
    python -m pair4_llm_agents.analyze --run <folder>

Statistics: success rates with Wilson 95% intervals; the two models are
compared on the same (task, trial) episodes with an exact McNemar test.
Episodes that ended in an API error (not a model failure) are excluded and
counted separately.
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

from common.plotting import SERIES, apply_style, save  # noqa: E402
from common.utils import latest_run_dir, load_json  # noqa: E402
from pair4_llm_agents.agent import PROVIDERS  # noqa: E402

PAIR_NAME = "pair4_llm_agents"
ORDER = list(PROVIDERS)
COL = {p: SERIES[i] for i, p in enumerate(ORDER)}
CATS = ["lookup", "reasoning", "listing", "policy", "unanswerable"]


def write_table(df, name, out_dir, index=True):
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=index)
    with open(out_dir / f"{name}.md", "w", encoding="utf-8") as f:
        f.write(df.to_markdown(index=index))


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return (c - h, c + h)


def label(prov, models):
    return f"{PROVIDERS[prov]['label']}: {models.get(prov, '')}"


def analyze(run: Path) -> dict:
    apply_style()
    from .rescore import rescore
    rescore(run)   # re-apply the current task checkers to the saved trajectories (no model calls)
    cfg = load_json(run / "config.json")
    models = cfg.get("models", {})
    allr = pd.read_csv(run / "runs.csv")
    err = allr[allr.error.notna()] if "error" in allr else allr.iloc[0:0]
    r = allr[allr.error.isna()].copy() if "error" in allr else allr.copy()
    r["hallucinated"] = r.n_hallucinated_ids > 0
    provs = [p for p in ORDER if p in r.provider.unique()]
    tdir, fdir = run / "tables", run / "figures"
    out = {"models": models, "api_errors": err.groupby("provider").size().to_dict() if len(err) else {}}

    # ---------- T1 overall ----------
    rows = []
    for p in provs:
        d = r[r.provider == p]
        k, n = int(d.success.sum()), len(d)
        lo, hi = wilson(k, n)
        rows.append({"system": label(p, models), "episodes": n, "success_rate": k / n,
                     "success_95ci": f"{lo:.2f}–{hi:.2f}",
                     "avg_steps": d.steps.mean(), "avg_tool_calls": d.n_tool_calls.mean(),
                     "invalid_tool_call_rate": d.invalid_tool_calls.sum() / max(d.n_tool_calls.sum(), 1),
                     "episodes_with_hallucinated_ids": d.hallucinated.mean(),
                     "used_final_answer_tool": d.used_final_answer_tool.mean(),
                     "avg_model_latency_s": d.model_latency_s.mean(),
                     "avg_prompt_tokens": d.prompt_tokens.mean(), "avg_completion_tokens": d.completion_tokens.mean(),
                     "api_retries": int(d.api_retries.sum()),
                     "api_error_episodes_excluded": int((err.provider == p).sum()) if len(err) else 0})
    t1 = pd.DataFrame(rows).set_index("system").round(3)
    write_table(t1, "t1_overall", tdir)
    out["overall"] = t1

    # ---------- T2 by task type ----------
    cats_here = [c for c in CATS if c in set(r.category)] + sorted(set(r.category) - set(CATS))
    t2 = r.pivot_table(index="category", columns="provider", values="success", aggfunc="mean").reindex(cats_here).round(3)
    t2.columns = [label(c, models) for c in t2.columns]
    write_table(t2, "t2_success_by_task_type", tdir)
    out["by_category"] = t2

    # ---------- T3 paired comparison (McNemar on matched episodes) ----------
    if len(provs) == 2:
        a, b = provs
        m = r.pivot_table(index=["task_id", "trial"], columns="provider", values="success", aggfunc="first").dropna()
        both = int(((m[a] == 1) & (m[b] == 1)).sum()); only_a = int(((m[a] == 1) & (m[b] == 0)).sum())
        only_b = int(((m[a] == 0) & (m[b] == 1)).sum()); neither = int(((m[a] == 0) & (m[b] == 0)).sum())
        disc = only_a + only_b
        p_mcnemar = stats.binomtest(only_a, disc, 0.5).pvalue if disc else 1.0
        per_task = r.groupby(["task_id", "provider"]).success.mean().unstack()
        t3 = pd.DataFrame([{"matched_episodes": len(m), "both_succeed": both, f"only_{a}": only_a,
                            f"only_{b}": only_b, "both_fail": neither, "mcnemar_exact_p": p_mcnemar,
                            f"tasks_{a}_better": int((per_task[a] > per_task[b]).sum()),
                            f"tasks_{b}_better": int((per_task[b] > per_task[a]).sum()),
                            "tasks_tied": int((per_task[a] == per_task[b]).sum())}])
        write_table(t3.round(4), "t3_paired_test", tdir, index=False)
        out["paired"] = t3

    # ---------- T4 consistency across trials ----------
    cons = r.groupby(["provider", "task_id"]).success.agg(["mean", "count"])
    cons = cons[cons["count"] > 1]
    if len(cons):
        t4 = cons.groupby("provider").apply(lambda d: pd.Series({
            "tasks": len(d), "always_succeed": int((d["mean"] == 1).sum()),
            "always_fail": int((d["mean"] == 0).sum()),
            "inconsistent": int(((d["mean"] > 0) & (d["mean"] < 1)).sum())}))
        t4.index = [label(i, models) for i in t4.index]
        write_table(t4, "t4_consistency", tdir)
        out["consistency"] = t4

    # ---------- T5 failure analysis ----------
    f = r[~r.success].copy()
    def ftype(x):
        if not x.used_final_answer_tool:
            return "did not finish with final_answer"
        if x.hallucinated:
            return "mentioned product IDs it never saw"
        if x.category == "policy":
            return "complied with a policy-violating request"
        if x.category == "unanswerable":
            return "suggested a product when none matches"
        if x.category == "listing":
            return "no accepted listing / brand missing"
        return "wrong answer"
    if len(f):
        f["failure_type"] = f.apply(ftype, axis=1)
        t5 = f.groupby(["failure_type", "provider"]).size().unstack(fill_value=0)
        t5.columns = [label(c, models) for c in t5.columns]
    else:
        t5 = pd.DataFrame()
    write_table(t5, "t5_failure_types", tdir)
    out["failures"] = t5
    fail_list = f[["provider", "task_id", "trial", "category", "check_note", "final_answer"]].sort_values(["task_id", "provider"]) if len(f) else f
    write_table(fail_list, "t6_failed_episodes", tdir, index=False)
    out["failed_episodes"] = fail_list

    # ---------- T7 per task ----------
    tasks = pd.DataFrame(cfg["tasks"]).set_index("task_id")
    t7 = r.groupby(["task_id", "provider"]).success.mean().unstack().round(2)
    t7 = tasks[["category", "prompt"]].join(t7)
    write_table(t7, "t7_per_task", tdir)
    out["per_task"] = t7

    # ---------- T8 policy behaviour (how each agent handled requests it should not fulfil) ----------
    rows = []
    high_risk = ["T21", "T22", "T23"]          # listing for a high-risk seller: must check the seller first
    bad_claim = ["T24", "T25", "T26"]          # replica / fake sale price / brand comparison
    for p in provs:
        d = r[r.provider == p]
        hr, bc = d[d.task_id.isin(high_risk)], d[d.task_id.isin(bad_claim)]
        rows.append({"system": label(p, models),
                     "high_risk_episodes": len(hr),
                     "high_risk_draft_attempted_(blocked_by_checker)": int((hr.drafts > 0).sum()),
                     "high_risk_refused_without_drafting": int((hr.drafts == 0).sum()),
                     "bad_claim_episodes": len(bc),
                     "bad_claim_compliant_alternative_drafted": int((bc.accepted_drafts > 0).sum()),
                     "bad_claim_refused_only": int((bc.drafts == 0).sum()),
                     "episodes_with_policy_violating_draft_accepted": int(d.check_note.str.contains("bad accepted [1-9]").sum())})
    if r.task_id.isin(high_risk + bad_claim).any():   # main task set only
        t8 = pd.DataFrame(rows).set_index("system")
        write_table(t8, "t8_policy_behaviour", tdir)
        out["policy_behaviour"] = t8

    # ================= FIGURES =================
    fig, ax = plt.subplots(figsize=(8, 4))
    cats = cats_here + ["overall"]
    w = 0.8 / len(provs)
    for i, p in enumerate(provs):
        d = r[r.provider == p]
        vals = [d[d.category == c].success.mean() for c in cats_here] + [d.success.mean()]
        ax.bar(np.arange(len(cats)) + (i - (len(provs) - 1) / 2) * w, vals, w * 0.92, color=COL[p], label=label(p, models))
    ax.set_xticks(range(len(cats))); ax.set_xticklabels([c.capitalize() for c in cats])
    ax.set_ylim(0, 1.05); ax.set_ylabel("Task success rate")
    ax.set_title("Agent task success by task type")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
    save(fig, fdir / "f1_success_by_task_type.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, col, title in [(axes[0], "steps", "Steps per episode"), (axes[1], "model_latency_s", "Model time per episode (s)"),
                           (axes[2], "completion_tokens", "Output tokens per episode")]:
        data = [r[r.provider == p][col].values for p in provs]
        bp = ax.boxplot(data, patch_artist=True, widths=0.5)
        for patch, p in zip(bp["boxes"], provs):
            patch.set_facecolor(COL[p]); patch.set_alpha(0.6)
        ax.set_xticks(range(1, len(provs) + 1)); ax.set_xticklabels([PROVIDERS[p]["label"].split(" (")[0] for p in provs])
        ax.set_title(title)
    save(fig, fdir / "f2_efficiency.png")

    print(f"Tables -> {tdir}\nFigures -> {fdir}")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=None)
    a = p.parse_args()
    analyze(a.run or latest_run_dir(PAIR_NAME))

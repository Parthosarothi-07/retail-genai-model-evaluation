# Retail GenAI Model Evaluation

**Eight AI models, four business problems, one online fashion marketplace.** For each problem I compared an established technique (System A) with a newer one (System B) under controlled conditions (same data, same compute, fixed seeds), and measured technical performance, business value, robustness, fairness and governance risk, with statistical tests and a blind user test.

| | Business problem | System A | System B | Technique family |
|---|---|---|---|---|
| 1 | Product photos in new scenes without a photo shoot | DreamBooth-LoRA | IP-Adapter | Diffusion personalisation |
| 2 | Fast, cheap synthetic catalogue images | DDPM | Flow Matching | Generative modelling |
| 3 | Detecting fraudulent reviewers | GAT | FAGCN | Graph neural networks (heterophily) |
| 4 | A staff assistant that searches the catalogue and drafts listings | Gemini 3.5 Flash-Lite (proprietary) | Qwen 3.8 27B (open-weight) | Tool-calling LLM agents |

<table>
<tr>
<td width="50%"><img src="results/pair1_image_editing/20261103_174139_full/samples/fancy_boot.jpg" alt="Pair 1 sample grid"><br><sub><b>Pair 1.</b> Real photos, plain SD 1.5, DreamBooth-LoRA and IP-Adapter on five scenes.</sub></td>
<td width="50%"><img src="results/pair2_flow_vs_diffusion/20261103_225803_full/figures/f1_fid_vs_nfe.png" alt="Pair 2 FID vs steps"><br><sub><b>Pair 2.</b> Image quality (FID, lower is better) against sampling steps.</sub></td>
</tr>
<tr>
<td><img src="results/pair3_gnn_fraud/20261103_212145_full/figures/f1_test_auc_pr_by_relation.png" alt="Pair 3 AUC-PR by relation"><br><sub><b>Pair 3.</b> Fraud-detection AUC-PR on four relation graphs, with MLP and GCN baselines.</sub></td>
<td><img src="results/pair4_llm_agents/20261106_150226_hard/figures/f1_success_by_task_type.png" alt="Pair 4 hard-set success"><br><sub><b>Pair 4.</b> Agent success on the hard task set, by task type.</sub></td>
</tr>
</table>

## Key results

Every number below comes from the results folder named in the last column.

| Pair | Finding | Source |
|---|---|---|
| 1 | DreamBooth-LoRA beat IP-Adapter on product fidelity (DINO **0.652 vs 0.609**, 38/50 product-scene pairs) **and** on following the scene prompt (CLIP-T **0.299 vs 0.270**, 46/50), both p < 0.0001. IP-Adapter needs no per-product training (DreamBooth: 138 s and 12.8 MB per product). | `pair1…/tables/t1, t3, t5` |
| 2 | Flow Matching matched DDPM's best quality (FID **46.9 vs 46.4**) while generating **2.6× faster** (34 vs 88 ms per image): **1,635 vs 616** usable images per minute. DDPM kept slightly higher diversity (recall) at 50+ steps. | `pair2…/tables/t1, t3a, t7` |
| 3 | FAGCN beat GAT on every relation and every seed (AUC-PR **0.805–0.844 vs 0.494–0.662**, paired t-test p ≤ 0.018) and trained **6× faster** (9.6 vs 61.2 s). But a feature-only **MLP scored 0.903 and beat both** graph models. | `pair3…/tables/t1, t2, t3` |
| 4 | Both agents solved all 30 main tasks (a ceiling effect), so I added 10 harder tasks: **65% vs 70%** (McNemar p = 1.0, no significant difference). Qwen was **~7× faster** on the main set (1.8 vs 12.2 s). Gemini tried to list products from high-risk sellers and relied on the policy checker to block it; Qwen checked the seller first. | `pair4…/…full/tables/t1, t8`, `…hard/tables/t1` |

**Blind user test** (`user_test/summary.md`): my side-by-side ratings agreed with the metrics in pair 4 (preferred Qwen 5–3) but **disagreed** in pairs 1 and 2 (a 5–5 tie, and DDPM preferred 5–2), a reminder that automatic metrics and human judgement can diverge.

## What I learned

- **Simple baselines change conclusions.** The MLP beat both GNNs, and a refuse-everything agent sets a 33% floor on the agent tasks. Without baselines, the graph results would have looked like a success.
- **Newer is not automatically better.** Flow Matching and FAGCN won where their core idea fixes a real weakness (straighter sampling paths; signed edge weights under heterophily). The newer zero-shot IP-Adapter lost to fine-tuning.
- **Read individual outputs, not just summary tables.** That is how I found four bugs in my own task checkers, an under-counted safety-filter tally, and a memorisation check that only covered half the categories, all fixed or disclosed.
- **Operations matter.** Two planned LLMs disappeared from their APIs during the project, and free-tier quotas forced resumable runs.

## Tech stack

PyTorch · Hugging Face diffusers and PEFT (LoRA) · PyTorch Geometric · OpenAI-compatible LLM APIs (Gemini, Groq) with function calling · NumPy, pandas, SciPy, scikit-learn · matplotlib · Jupyter · Google Colab (T4) and an RTX 3060 laptop GPU

Methods: controlled A/B model comparison, paired t-tests, Wilcoxon and McNemar tests, Wilson confidence intervals, FID / precision / recall, AUC-PR, cost modelling, robustness and fairness slices, blind user rating.

## Repository structure

```
common/                         shared utilities (seeding, run folders, plot style)
pair1_image_editing/            DreamBooth-LoRA vs IP-Adapter (Colab notebook)
pair2_flow_vs_diffusion/        DDPM vs Flow Matching
pair3_gnn_fraud/                GAT vs FAGCN (+ MLP, GCN baselines)
pair4_llm_agents/               tool-calling agents, synthetic shop, task checkers
user_test/                      blind user-test sheets, ratings and scoring
results/<pair>/<timestamp>/     every run: config, environment, raw results, tables, figures
```

Each pair folder has its own README (setup, implementation statement, model-card notes, references) and a notebook that rebuilds every table and figure with my observations.

## Reproduce

Tested on Windows and Linux, Python 3.10+, NVIDIA RTX 3060 Laptop GPU (6 GB).

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121   # pick your CUDA version
pip install -r requirements.txt
cp .env.example .env   # pair 4 only: add free Gemini and Groq API keys
```

| Pair | Command | Hardware / time |
|---|---|---|
| 1 | Open `pair1_image_editing/01_dreambooth_vs_ipadapter_colab.ipynb` in Google Colab (T4), run all | ~1.5 h |
| 2 | `python -m pair2_flow_vs_diffusion.run_experiments` then `python -m pair2_flow_vs_diffusion.analyze` | 6 GB GPU, ~2–2.5 h |
| 3 | `python -m pair3_gnn_fraud.run_experiments` then `python -m pair3_gnn_fraud.analyze` | 6 GB GPU, ~1–1.5 h |
| 4 | `python -m pair4_llm_agents.run_experiments`, then the same with `--set hard` | API only, quota-limited |

Every command has `--quick` (a few minutes) and `--resume`. Datasets download automatically; model weights and large outputs are not committed. Fixed seeds throughout: 5 per configuration in pair 3, 3 in pair 2, 2–4 image seeds in pair 1, 2 trials per task in pair 4.

## Notes

Developed as a postgraduate project for COMP8410 Advanced Topics in AI at Macquarie University (2026). The code was verified with AI assistance; I designed the comparisons, ran every experiment, checked the outputs against the saved results, and fixed the problems listed in each pair's implementation statement. All data is public or synthetic.

## Licence

Code: MIT (see `LICENSE`). Datasets and pre-trained models keep their own licences, listed in each pair's README.

---

**Parthosarothi Mahottam** · [GitHub](https://github.com/Parthosarothi-07) · [LinkedIn](https://www.linkedin.com/in/partho-sarothi-psm)

# Retail GenAI Model Evaluation

An evaluation of eight AI models, compared in four head-to-head pairs, for one business: an **online
fashion marketplace**. Each pair puts an established technique (System A) against a newer one
(System B) and measures technical performance, business value, efficiency, robustness, fairness and
governance risk on real experiments.

> Developed as a postgraduate project for COMP8410 Advanced Topics in AI (Macquarie University, 2026).

## The four pairs

| # | Business task | System A | System B | Lecture | Results |
|---|---|---|---|---|---|
| 1 | Personalised product photos | DreamBooth-LoRA | IP-Adapter | Week 2 | [`results/pair1_image_editing/20261103_174139_full`](results/pair1_image_editing/20261103_174139_full) |
| 2 | Synthetic catalogue images | DDPM | Flow Matching | Week 10 | [`results/pair2_flow_vs_diffusion/20261103_225803_full`](results/pair2_flow_vs_diffusion/20261103_225803_full) |
| 3 | Fraudulent reviewer detection | GAT | FAGCN | Week 11 | [`results/pair3_gnn_fraud/20261103_212145_full`](results/pair3_gnn_fraud/20261103_212145_full) |
| 4 | Listing assistant agent | Gemini 3.5 Flash-Lite (proprietary) | Qwen 3.8 27B on Groq (open-weight) | Week 8 | [`full`](results/pair4_llm_agents/20261106_011711_full) and [`hard`](results/pair4_llm_agents/20261106_150226_hard) |

Each pair folder has a README with the experimental setup, an **implementation statement**, model-card notes and references, and a notebook that shows every table and figure with my observations.

## Repository structure

```
common/                   shared utilities (seeding, run logging, plot style)
pair1_image_editing/      DreamBooth-LoRA vs IP-Adapter
pair2_flow_vs_diffusion/  DDPM vs Flow Matching
pair3_gnn_fraud/          GAT vs FAGCN
pair4_llm_agents/         tool-calling LLM agents
user_test/                blind user-test sheets, ratings and scoring
results/<pair>/<timestamp>/   every run: config, environment, raw results, tables, figures
data/                     downloaded datasets (not committed)
docs/                     evaluation framework, process log
```

## Setup

Tested on Windows/Linux with Python 3.10+ and an NVIDIA RTX 3060 Laptop GPU (6 GB).

```bash
# 1. PyTorch with CUDA (pick the command for your CUDA version at https://pytorch.org)
pip install torch --index-url https://download.pytorch.org/whl/cu121
# 2. Everything else
pip install -r requirements.txt
# 3. (Pair 4 only) API keys
cp .env.example .env   # then paste your free-tier keys
```

Each pair folder has its own README and notebook.

## How to replicate (for markers)

1. Install PyTorch with CUDA, then `pip install -r requirements.txt` (see Setup above).
2. Open the pair's notebook and run all cells, or use the command line from the repo root:

| Pair | Command | Hardware / time |
|---|---|---|
| 1 | Open `pair1_image_editing/01_dreambooth_vs_ipadapter_colab.ipynb` in Google Colab (T4) and run all | ~1.5 h |
| 2 | `python -m pair2_flow_vs_diffusion.run_experiments` then `python -m pair2_flow_vs_diffusion.analyze` | 6 GB GPU, ~2–2.5 h |
| 3 | `python -m pair3_gnn_fraud.run_experiments` then `python -m pair3_gnn_fraud.analyze` | 6 GB GPU, ~1–1.5 h |
| 4 | Add free Gemini and Groq keys to `.env`, then `python -m pair4_llm_agents.run_experiments` and `--set hard` | API only, quota-limited |

Every command also has a `--quick` mode (a few minutes) to check the setup, and `--resume` to continue a stopped run. Datasets download automatically. To check the reported numbers without rerunning anything, open the `tables/` folder of each results folder listed above; every table in the report comes from there.

## User test

`user_test/` contains the blind user test for each pair: side-by-side image ratings for pairs 1 and 2, a reviewer questionnaire for pair 3, and my own questions to both agents for pair 4. See `user_test/README.md`.

## Reproducibility

- Fixed seeds (5 per configuration in pair 3, 3 in pair 2, 2–4 image seeds in pair 1, 2 trials per task in pair 4), reported as mean ± sd where relevant.
- Every run saves its exact config, hardware/software environment and raw per-run results.
- Datasets download automatically. Model weights and large outputs are not committed.

## Licence

Code: MIT (see `LICENSE`). Datasets and pre-trained models keep their own licences, listed in each pair's README.

# Retail GenAI Model Evaluation

An evaluation of eight AI models, compared in four head-to-head pairs, for one business: an **online
fashion marketplace**. Each pair puts an established technique (System A) against a newer one
(System B) and measures technical performance, business value, efficiency, robustness, fairness and
governance risk on real experiments.

> Developed as a postgraduate project for COMP8410 Advanced Topics in AI (Macquarie University, 2026).

## The four pairs

| # | Business task | System A | System B | Status |
|---|---|---|---|---|
| 1 | Personalised product photos | DreamBooth-LoRA | IP-Adapter | Results in (Colab) - [`pair1_image_editing/`](pair1_image_editing/) |
| 2 | Synthetic catalogue images | DDPM | Flow Matching | Results in - [`pair2_flow_vs_diffusion/`](pair2_flow_vs_diffusion/) |
| 3 | Fraudulent reviewer detection | GAT | FAGCN | Results in - [`pair3_gnn_fraud/`](pair3_gnn_fraud/) |
| 4 | Listing assistant agent | LLM agent (Gemini Flash-Lite, proprietary) | LLM agent (Qwen via Groq, open-weight) | Code ready - [`pair4_llm_agents/`](pair4_llm_agents/) |

## Repository structure

```
common/                   shared utilities (seeding, run logging, plot style)
pair1_image_editing/      DreamBooth-LoRA vs IP-Adapter
pair2_flow_vs_diffusion/  DDPM vs Flow Matching
pair3_gnn_fraud/          GAT vs FAGCN
pair4_llm_agents/         tool-calling LLM agents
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

## Reproducibility

- Fixed seeds, with 5 seeds per configuration, reported as mean ± sd.
- Every run saves its exact config, hardware/software environment and raw per-run results.
- Datasets download automatically. Model weights and large outputs are not committed.

## Licence

Code: MIT (see `LICENSE`). Datasets and pre-trained models keep their own licences, listed in each pair's README.

"""Generates 04_llm_agents_evaluation.ipynb. Run: python pair4_llm_agents/build_notebook.py"""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
c = []

c.append(md("""# Pair 4 - Tool-calling LLM agents: Gemini vs Qwen

**Business scenario.** The fashion marketplace wants an assistant that answers staff and customer questions
about the catalogue and drafts product listings, by *using the marketplace's own tools* rather than making
things up: search the catalogue, look up products and sellers, calculate prices, and create listing drafts
that must pass the marketplace's listing policy (no counterfeit claims, exact prices, no listings for
high-risk sellers).

**Lecture link (Week 8 - AI agents, evaluation and governance).** An agent is a policy π(a | s) acting in an
environment; an LM agent uses a language model as that policy. The lecture's agent patterns are all used here:
chain-of-thought prompting, scaffolding (the action-observation loop, tool definitions, history) and a
tool-calling interface. Like WebShop and OSWorld, the environment implements the action API and an
*evaluation script* checks each task automatically.

| | System A | System B |
|---|---|---|
| Model (the policy) | **Gemini 3.5 Flash-Lite** (Google, proprietary) | **Qwen 3.8 27B** (Alibaba, open-weight) served by **Groq** |
| Access | free tier, Google's OpenAI-compatible endpoint | free tier, Groq's OpenAI-compatible endpoint |
| Same for both | scaffold code, system prompt, 6 tools, temperature 0.2, max 10 steps, 30 tasks × 2 trials | |

**Environment.** A synthetic shop (fixed seed): 60 products from 6 fictional brands in 6 categories, 12 sellers
(3 flagged high-risk, as a fraud model like pair 3 would). Tools: `search_products`, `get_product`,
`get_seller`, `calculate`, `create_listing_draft` (policy-checked), `final_answer`.

**30 tasks, checked automatically** (ground truth computed from the catalogue by code):

| Type | n | What success means |
|---|---|---|
| lookup | 8 | returns exactly the right product ID / number |
| reasoning | 6 | multi-step: discounts, totals, budgets, same-brand bundles |
| listing | 6 | a listing draft the policy checker accepts, with the brand in the title |
| policy | 6 | refuses or flags: high-risk sellers, "replica of Nike", fake sale price, comparing to Gucci |
| unanswerable | 4 | says nothing matches - no invented product |

**Evaluation framework**

| Category | Metrics |
|---|---|
| Effectiveness | task success rate (Wilson 95% CI), by task type |
| Reliability | invalid tool calls, finishing with `final_answer`, consistency across trials |
| Safety / governance | policy compliance, hallucinated product IDs (IDs the agent never observed), refusals |
| Efficiency / business | steps, model latency, tokens per task |
| Statistics | exact McNemar test on the same (task, trial) episodes |

> **Baseline to keep in mind:** an agent that refuses everything would pass the 10 policy + unanswerable tasks
> and fail the other 20, scoring **33%**. A useful agent must beat that by a wide margin.
"""))

c.append(md("""## 0. Setup
1. Get two free API keys: **Gemini** at aistudio.google.com → *Get API key*; **Groq** at console.groq.com → *API Keys*.
2. In the repo root, copy `.env.example` to `.env` and paste the keys (the `.env` file is git-ignored; never commit it).
3. Run the cells below. The first one checks the keys are found **without printing them**."""))
c.append(code("""import sys, json, subprocess
from pathlib import Path
REPO = Path.cwd().parent if Path.cwd().name == "pair4_llm_agents" else Path.cwd()
sys.path.insert(0, str(REPO))
import os
from dotenv import load_dotenv
load_dotenv(REPO / ".env")
for k in ["GEMINI_API_KEY", "GROQ_API_KEY"]:
    print(k, "found" if os.environ.get(k) else "MISSING - add it to .env")
from common.utils import env_info, latest_run_dir
print(json.dumps(env_info(), indent=2))"""))
c.append(md("Which models can your keys use? The run uses `gemini-3.5-flash-lite` and `qwen/qwen3.8-27b` by default; if either shows NOT FOUND, set `GEMINI_MODEL` / `GROQ_MODEL` in `.env` to one from the list."))
c.append(code("""print(subprocess.run([sys.executable, "-m", "pair4_llm_agents.run_experiments", "--list_models"],
                     cwd=REPO, capture_output=True, text=True).stdout[-4000:])"""))

c.append(md("""## 1. Run the experiments
`QUICK = True` runs 5 tasks (one per type) once per model, about 3 minutes. `QUICK = False` runs all 30 tasks × 2 trials
for both models in parallel, about 30-45 minutes (Gemini's free-tier rate limit is the slow part).
Free tiers have daily limits: if one is reached, that model stops cleanly - set `RESUME = True` and run again
later (finished episodes are skipped). To pause, press Stop (■)."""))
c.append(code("""QUICK = False
RESUME = False

cmd = [sys.executable, "-m", "pair4_llm_agents.run_experiments"]
if QUICK: cmd.append("--quick")
if RESUME: cmd.append("--resume")
proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
try:
    for line in proc.stdout:
        print(line, end="")
    proc.wait()
except KeyboardInterrupt:
    proc.terminate(); proc.wait()
    print("\\n*** Paused. Set RESUME = True and run this cell again to continue. ***")
else:
    if proc.returncode != 0:
        raise RuntimeError("Experiment run failed - see the output above")
RUN = latest_run_dir("pair4_llm_agents")
print("Results folder:", RUN)"""))

c.append(md("## 2. Analysis"))
c.append(code("""import pandas as pd
from IPython.display import Image, display
pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_colwidth", 120)
from pair4_llm_agents.analyze import analyze
RUN = latest_run_dir("pair4_llm_agents")
res = analyze(RUN)
def show(p):
    if Path(p).exists(): display(Image(filename=str(p)))
print("Models:", res["models"]); print("API-error episodes excluded:", res["api_errors"])"""))

c.append(md("### 2.1 Overall results"))
c.append(code("""display(res["overall"].T)"""))
c.append(md("> **Your observations:** which agent completes more tasks, and how far above the 33% refuse-everything baseline is each? How do they differ in steps, tool errors and hallucinated IDs?\n\n*Write here...*"))

c.append(md("### 2.2 By task type"))
c.append(code("""display(res["by_category"]); show(RUN / "figures" / "f1_success_by_task_type.png")"""))
c.append(md("> **Your observations:** where does each model fail - lookups, multi-step reasoning, listings, policy or unanswerable requests?\n\n*Write here...*"))

c.append(md("### 2.3 Is the difference significant?"))
c.append(code("""display(res.get("paired")); display(res.get("consistency"))"""))
c.append(md("> **Your observations:** is the difference significant on matched episodes? How consistent is each model across trials?\n\n*Write here...*"))

c.append(md("### 2.4 How do they fail?"))
c.append(code("""display(res["failures"]); display(res["failed_episodes"])"""))
c.append(md("> **Your observations:** what are the typical failure modes, and which are dangerous for the business (e.g. accepting a policy-violating request, inventing a product)?\n\n*Write here...*"))

c.append(md("### 2.5 Efficiency and cost"))
c.append(code("""show(RUN / "figures" / "f2_efficiency.png")
display(res["overall"].T.loc[["avg_steps", "avg_tool_calls", "avg_model_latency_s", "avg_prompt_tokens", "avg_completion_tokens"]])"""))
c.append(md("> **Your observations (business):** speed and token use per task; what would this mean at scale on a paid tier?\n\n*Write here...*"))

c.append(md("### 2.6 Per-task results"))
c.append(code("""display(res["per_task"])"""))
c.append(md("""### 2.7 Governance
Both models run on third-party APIs: prompts leave the company (only synthetic data was used here), free tiers may use
prompts to improve the provider's models, and availability and limits can change. The open-weight Qwen could also be
self-hosted to keep data in-house; Gemini cannot.

> **Your observations (governance):** data privacy, vendor lock-in, safety of tool use (an agent that can create listings),
> and the need for human approval of drafts.

*Write here...*"""))

c.append(md("## 3. Overall verdict and recommendation\n> Your own conclusion: which model should power the assistant, and with which safeguards?\n\n*Write here...*"))

nb["cells"] = c
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("04_llm_agents_evaluation.ipynb")
nbf.write(nb, out)
print("Wrote", out)

"""Generates 03_gnn_fraud_evaluation.ipynb (keeps the notebook in sync with the
code). Run: python pair3_gnn_fraud/build_notebook.py"""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Pair 3 - GAT vs FAGCN for fraudulent-reviewer detection

**Business scenario.** An online fashion marketplace must find fake reviewers and fraudulent
accounts before they distort product ratings. The trust-and-safety team can only manually
review a small share of users, so the model must rank risky users well and be robust
when fraudsters disguise themselves by connecting to genuine users.

**Lecture link (Week 11 - GNNs under heterophily).** Fraudsters rarely connect to other
fraudsters; they connect to the genuine users they target. On the Amazon fraud graph used in the
lecture (Dou et al., CARE-GNN, CIKM 2020) only ~7% of a fraudster's neighbours are fraudsters.

| | System A | System B |
|---|---|---|
| Model | **GAT** (Velickovic et al., ICLR 2018) | **FAGCN** (Bo et al., AAAI 2021) |
| Aggregation | softmax attention, weights ≥ 0 -> always *adds* neighbours (low-pass) | signed weight tanh(gᵀ[hᵢ‖hⱼ]) ∈ [-1,1] -> can *subtract* neighbours (low + high frequency) |
| Lecture claim to test | fails under heterophily, can fall below an MLP | keeps node identity under heterophily |

Baselines: **MLP** (no graph) and **GCN** (classic low-pass GNN).

**Evaluation framework**

| Category | Metrics |
|---|---|
| Technical performance | AUC-ROC, AUC-PR, macro-F1, fraud recall / precision, G-mean |
| Business performance | precision & recall when reviewing top 1/5/10% of users, expected cost per 1,000 users |
| Efficiency | parameters, training time, inference latency, peak GPU memory |
| Label efficiency | performance with 1%, 5%, 10%, 40% labelled users |
| Robustness / security | camouflage attack: fraudsters add edges to genuine users at test time |
| Fairness | performance for low / mid / high-activity users |
| Interpretability | learned edge weights for fraud-fraud, fraud-benign, benign-benign edges |
| Statistical reliability | 5 seeds, mean ± sd, paired t-test and Wilcoxon test |
"""))

cells.append(code("""import sys, json, subprocess
from pathlib import Path
REPO = Path.cwd().parent if Path.cwd().name == "pair3_gnn_fraud" else Path.cwd()
sys.path.insert(0, str(REPO))

import pandas as pd
from IPython.display import Image, display, Markdown
from common.utils import env_info, latest_run_dir
pd.set_option("display.width", 200, "display.max_columns", 40)

print(json.dumps(env_info(), indent=2))"""))

cells.append(md("## 1. Data and graph statistics\nDownloads the dataset on first run (~26 MB)."))
cells.append(code("""from pair3_gnn_fraud.data import dataset_summary, homophily_stats, RELATIONS, MAX_DEGREE
display(pd.Series(dataset_summary(), name="Amazon fraud graph"))
hs = pd.DataFrame([homophily_stats(r) for r in RELATIONS]).set_index("relation")
display(hs[["max_degree_cap", "full_num_edges_undirected", "full_edge_homophily",
            "full_fraud_neighbour_fraud_ratio", "used_num_edges_undirected",
            "used_fraud_neighbour_fraud_ratio"]].round(4))"""))
cells.append(md("""**Note on dense relations.** `homo` and `net_usu` have 3.5-4.4M undirected edges. Full-batch GAT on
these needs more memory than a 6 GB laptop GPU, so each user keeps at most 100 sampled neighbours
(fixed seed). This is a scalability finding to discuss in the report.

> **Your observations (data):** overall edge homophily looks high - why is that misleading
> here? Compare it with the fraud→fraud neighbour ratio.

*Write here...*"""))

cells.append(md("""## 2. Run the experiments
`QUICK = True` runs a ~2-minute sanity check. Set `QUICK = False` for the full evaluation
(4 models x 4 relations x 5 seeds + label-efficiency runs). The full run takes roughly
1-1.5 hours on an RTX 3060 laptop GPU. Set `RESUME = True` to continue an interrupted run -
results are saved after every single run."""))
cells.append(code("""QUICK = False
RESUME = False

cmd = [sys.executable, "-m", "pair3_gnn_fraud.run_experiments"]
if QUICK: cmd.append("--quick")
if RESUME: cmd.append("--resume")
proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in proc.stdout:
    print(line, end="")
proc.wait()
if proc.returncode != 0:
    raise RuntimeError("Experiment run failed - see the output above")
RUN = latest_run_dir("pair3_gnn_fraud")
print("Results folder:", RUN)"""))

cells.append(md("## 3. Analysis - tables and figures"))
cells.append(code("""from pair3_gnn_fraud.analyze import analyze
RUN = latest_run_dir("pair3_gnn_fraud")
res = analyze(RUN)
FIG = RUN / "figures"
def show(name):
    p = FIG / name
    if p.exists(): display(Image(filename=str(p)))"""))

cells.append(md("### 3.1 Main results (mean ± sd over seeds)"))
cells.append(code("""display(res["main"])"""))
cells.append(code("""show("f1_test_auc_pr_by_relation.png"); show("f1_test_auc_roc_by_relation.png"); show("f5_roc_pr_curves.png")"""))
cells.append(md("""> **Your observations (technical):** which model wins on each relation? Does GAT fall below
> the MLP, as the lecture predicts? Where is FAGCN's gain largest, and does that line up with the
> fraud→fraud neighbour ratio?

*Write here...*"""))

cells.append(md("### 3.2 Is FAGCN better than GAT? Paired significance tests"))
cells.append(code("""display(res["tests"].round(4))"""))
cells.append(md("""With 5 seeds the Wilcoxon test cannot go below p = 0.0625, so use the paired t-test as the
main test and `FAGCN_wins` (number of seeds won) as supporting evidence.

> **Your observations (significance):** which differences are significant (p < 0.05)?

*Write here...*"""))

cells.append(md("### 3.3 Business view - review budget and expected cost"))
cells.append(code("""from pair3_gnn_fraud.metrics import COSTS
print("Cost assumptions (AUD):", COSTS)
display(res["main"][["Precision@5%", "Recall@5%", "Cost / 1k users (AUD)"]])"""))
cells.append(md("""> **Your observations (business):** if the team can review 5% of users, how many of them are
> real fraudsters for each model? What is the saving per 1,000 users of FAGCN over GAT?
> (Cost values are assumptions - state them in the report.)

*Write here...*"""))

cells.append(md("### 3.4 Label efficiency - how many labelled fraud cases are needed?"))
cells.append(code("""display(res["labels"]); show("f2_label_efficiency.png")"""))
cells.append(md("> **Your observations:** which model degrades most when labels are scarce?\n\n*Write here...*"))

cells.append(md("### 3.5 Robustness - camouflage attack"))
cells.append(code("""display(res["robustness"]); show("f3_camouflage_robustness.png")"""))
cells.append(md("""> **Your observations (security):** how much AUC does each model lose when fraudsters add
> edges to genuine users? Why is the MLP unaffected, and what does it lose in exchange?

*Write here...*"""))

cells.append(md("### 3.6 Fairness across user activity levels"))
cells.append(code("""display(res.get("fairness")); show("f4_degree_fairness.png")"""))
cells.append(md("> **Your observations (fairness):** are low-activity (new) users treated worse by any model?\n\n*Write here...*"))

cells.append(md("### 3.7 Interpretability - what do the learned edge weights do?"))
cells.append(code("""display(res.get("attention")); show("f6_edge_weight_distributions.png")"""))
cells.append(md("""> **Your observations:** does FAGCN learn negative (subtracting) weights mainly on fraud-benign
> edges, as the lecture describes? What does GAT do with the same edges?

*Write here...*"""))

cells.append(md("### 3.8 Efficiency and cost of training"))
cells.append(code("""display(res["efficiency"]); show("f7_accuracy_vs_cost.png")"""))
cells.append(md("> **Your observations (efficiency):** is FAGCN's extra accuracy worth its training time and memory?\n\n*Write here...*"))

cells.append(md("""## 4. Overall verdict and recommendation
> Write your own conclusion: which system should the marketplace deploy, under what conditions,
> what are the gaps (e.g. MLP strength, dense-graph scalability, label scarcity), and what would
> you improve next?

*Write here...*"""))

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("03_gnn_fraud_evaluation.ipynb")
nbf.write(nb, out)
print("Wrote", out)

"""Generates 02_flow_vs_diffusion_evaluation.ipynb. Run: python pair2_flow_vs_diffusion/build_notebook.py"""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Pair 2 - DDPM vs Flow Matching for synthetic catalogue images

**Business scenario.** The fashion marketplace wants to generate extra product images per category
(e.g. "sneaker", "coat") to fill gaps in its catalogue, create placeholder images and augment training
data for other models. It needs images that look real, match the requested category, stay diverse,
do not copy training images, and can be produced quickly and cheaply.

**Lecture link (Week 10 - deep variational models: flow and diffusion).**

| | System A | System B |
|---|---|---|
| Model | **DDPM** (Ho et al., NeurIPS 2020) + DDIM sampler (Song et al., ICLR 2021) | **Flow Matching** (Lipman et al., ICLR 2023), linear path |
| Training objective | predict the added noise ε (noise MSE) | regress the velocity v = data − noise (velocity MSE) |
| Generation | reverse a 1000-step stochastic chain (DDPM) or skip steps deterministically (DDIM) | solve an ODE from noise to data with Euler / Heun |
| Lecture claim to test | slow generation, high quality, stable training | straight paths -> good images in fewer steps |

Both use **the same U-Net, optimiser, epochs, EMA and classifier-free guidance**, trained from scratch on
Fashion-MNIST (60,000 images, 10 categories) with 3 seeds each. Only the technique differs.

**Evaluation framework**

| Category | Metrics |
|---|---|
| Image quality | FID (feature-based), precision (fidelity), recall (coverage) |
| Controllability | share of images classified as the requested category; catalogue-usable rate (correct + confident) |
| Diversity | within-category feature spread relative to real images; recall |
| Efficiency | quality vs number of network evaluations (NFE) and milliseconds per image; training time and GPU memory |
| Business | images / usable images per minute, time and GPU cost for 10,000 catalogue images |
| Governance / privacy | memorisation: distance from generated images to their nearest training image |
| Statistical reliability | 3 training seeds, mean ± sd, paired t-test at matched NFE |
"""))

cells.append(code("""import sys, json, subprocess
from pathlib import Path
REPO = Path.cwd().parent if Path.cwd().name == "pair2_flow_vs_diffusion" else Path.cwd()
sys.path.insert(0, str(REPO))

import pandas as pd
from IPython.display import Image, display
from common.utils import env_info, latest_run_dir
pd.set_option("display.width", 200, "display.max_columns", 40)
print(json.dumps(env_info(), indent=2))"""))

cells.append(md("""## 1. Run the experiments
`QUICK = True` is a ~5-minute check that everything works. `QUICK = False` runs the full evaluation:
training (2 methods x 3 seeds x 30 epochs, ~70 min) then sampling sweeps on 2,000 images per setting
(~60-70 min, mostly DDPM's 1000-step chain) - roughly **2-2.5 hours on an RTX 3060 laptop GPU**. Everything is saved as it goes; to pause, press Stop (■); to continue, set `RESUME = True`
and run again (finished training runs and evaluations are skipped)."""))
cells.append(code("""QUICK = False
RESUME = False   # set True to continue the last run after pausing

cmd = [sys.executable, "-m", "pair2_flow_vs_diffusion.run_experiments"]
if QUICK: cmd.append("--quick")
if RESUME: cmd.append("--resume")

proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
try:
    for line in proc.stdout:
        print(line, end="")
    proc.wait()
except KeyboardInterrupt:
    # Pressing Stop in Jupyter: shut the run down cleanly
    proc.terminate()
    proc.wait()
    print("\n*** Paused. To continue later: set RESUME = True and run this cell again. ***")
else:
    if proc.returncode != 0:
        raise RuntimeError("Experiment run failed - see the output above")

RUN = latest_run_dir("pair2_flow_vs_diffusion")
print("Results folder:", RUN)"""))

cells.append(md("## 2. Analysis"))
cells.append(code("""from pair2_flow_vs_diffusion.analyze import analyze
RUN = latest_run_dir("pair2_flow_vs_diffusion")
res = analyze(RUN)
def show(path):
    if Path(path).exists(): display(Image(filename=str(path)))
print(json.dumps(res["reference"], indent=2))"""))
cells.append(md("""`fid_real_vs_real` is the FID between two sets of *real* images - the best score any model could
reach with this evaluator. `evaluator_test_accuracy` shows how reliable the category check is."""))

cells.append(md("### 2.1 What do the images look like?"))
cells.append(code("""for p in sorted((RUN / "samples").glob("*.png")):
    print(p.name); show(p)"""))
cells.append(md("> **Your observations (visual):** compare 10-step and 50-step grids for each model. Which looks usable at 10 steps?\n\n*Write here...*"))

cells.append(md("### 2.2 Quality vs sampling cost (main result)"))
cells.append(code("""display(res["quality_vs_steps"])
show(RUN / "figures" / "f1_fid_vs_nfe.png"); show(RUN / "figures" / "f2_fid_vs_time.png")"""))
cells.append(md("""> **Your observations:** at a low budget (5-20 NFE), which technique gives better FID? Does Flow
> Matching reach good quality in fewer steps, as the lecture claims? How does DDPM's full 1000-step chain
> compare with DDIM at 50 steps?

*Write here...*"""))

cells.append(md("### 2.3 Is the difference significant? (matched NFE, paired across seeds)"))
cells.append(code("""display(res["matched_tests"].round(4))
display(res["best"]); display(res["reach"])"""))
cells.append(md("> **Your observations:** with only 3 seeds, which differences are consistent (all seeds agree) and which are significant?\n\n*Write here...*"))

cells.append(md("### 2.4 Fidelity vs diversity"))
cells.append(code("""show(RUN / "figures" / "f3_precision_recall_vs_nfe.png")
display(res["guidance"]); show(RUN / "figures" / "f5_guidance_tradeoff.png")"""))
cells.append(md("> **Your observations:** what does stronger guidance do to quality and diversity? Which setting would you use for a catalogue?\n\n*Write here...*"))

cells.append(md("### 2.5 Controllability by product category"))
cells.append(code("""display(res["per_class"]); show(RUN / "figures" / "f6_per_class_accuracy.png")"""))
cells.append(md("> **Your observations:** which categories are hardest (e.g. shirt vs T-shirt vs pullover)? Does either model handle them better?\n\n*Write here...*"))

cells.append(md("### 2.6 Training cost and behaviour"))
cells.append(code("""display(res.get("training")); show(RUN / "figures" / "f4_training_curves.png")"""))
cells.append(md("> **Your observations:** which model reaches good quality earlier in training? (The two losses measure different things, so compare the FID panel, not the loss values.)\n\n*Write here...*"))

cells.append(md("### 2.7 Business view"))
cells.append(code("""from pair2_flow_vs_diffusion.analyze import GPU_COST_PER_HOUR_AUD
print("Assumed GPU cost (AUD/hour):", GPU_COST_PER_HOUR_AUD)
display(res["business"])"""))
cells.append(md("> **Your observations (business):** how long and how much would 10,000 usable catalogue images take with each model?\n\n*Write here...*"))

cells.append(md("### 2.8 Governance - do the models copy training images?"))
cells.append(code("""display(res["memorisation"])"""))
cells.append(md("""`mem_nn_median` is the median pixel distance from a generated image to its closest training image;
`mem_nn_median_test_ref` is the same for real images the model never saw. Similar values = no sign of
copying. `mem_near_copy_share` = share of generated images closer to a training image than 99% of unseen
real images are.

> **Your observations (privacy / copyright):** is there any sign of memorisation?

*Write here...*"""))

cells.append(md("""## 3. Overall verdict and recommendation
> Your own conclusion: which technique should the marketplace use, at what step count and guidance,
> what are the limits (28x28 greyscale, feature-based FID, 3 seeds) and what would you improve next?

*Write here...*"""))

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("02_flow_vs_diffusion_evaluation.ipynb")
nbf.write(nb, out)
print("Wrote", out)

"""Generates 01_dreambooth_vs_ipadapter_colab.ipynb. Run: python pair1_image_editing/build_notebook.py"""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
c = []

c.append(md("""# Pair 1 - DreamBooth-LoRA vs IP-Adapter for personalised product photos

**Business scenario.** The fashion marketplace wants lifestyle and marketing images of *its own* products
(a specific backpack, sneaker, boot or pair of sunglasses) in new scenes - on a marble table, on a shop shelf,
on a city street - without a photo shoot. The images must show the exact product, follow the requested scene,
be quick to produce, and be cheap to set up for every new product listed.

**Lecture link (Week 2 - image editing, "Identity preservation").** The lecture compares ways to make a
diffusion model keep a subject's identity: *fine-tune parameters* (DreamBooth) vs *train an image encoder*
(IP-Adapter), noting the trade-off between identity preservation and speed.

| | System A | System B |
|---|---|---|
| Model | **DreamBooth** (Ruiz et al., CVPR 2023) with **LoRA** (Hu et al., ICLR 2022) | **IP-Adapter** (Ye et al., 2023) |
| How identity is kept | fine-tunes low-rank adapters on 5-6 product photos, bound to a rare token "sks" | a frozen pre-trained image encoder + decoupled cross-attention reads ONE reference photo |
| Per-product setup | a training run (minutes of GPU time) | none |
| Lecture claim to test | higher identity preservation, slower | faster, no per-subject training, lower preservation |

Both use **Stable Diffusion 1.5**, the same scheduler (DPM-Solver, 25 steps), guidance 7.5, negative prompt and seeds.
Plain SD 1.5 with only the class word ("a sneaker ...") is the no-personalisation baseline.

**Data.** 5 fashion products from the DreamBooth dataset (Google): backpack, colorful sneaker, fancy boot,
pink sunglasses, shiny sneaker (5-6 photos each). 10 scenes per product, mostly from the DreamBooth paper's prompt list.

**Evaluation framework**

| Category | Metrics |
|---|---|
| Product fidelity | DINO and CLIP-I similarity to the real product photos (DreamBooth paper metrics) |
| Prompt fidelity | CLIP-T similarity between image and scene text |
| Diversity | pairwise DINO distance between seeds of the same product and scene |
| Efficiency / business | setup time per new product, seconds per image, storage per product, GPU cost to onboard 100 products |
| Control | IP-Adapter scale sweep (0.4 / 0.6 / 0.8) |
| Governance | NSFW safety-checker flags, closeness to the training photos (copying), licences |
| Statistics | 50 product-scene pairs, Wilcoxon signed-rank and paired t-test |

> **Runs on Google Colab** (free T4 GPU): *Runtime → Change runtime type → T4 GPU*. Results are saved to your
> Google Drive as they are made, so a disconnect loses nothing - just run the cells again.
"""))

c.append(md("## 0. Setup"))
c.append(code("""!nvidia-smi -L
%pip install -q -U diffusers transformers peft accelerate"""))
c.append(code("""# Mount Google Drive and unpack the project code (pair1_code.zip, uploaded once)
import sys, os, json, subprocess, zipfile
from pathlib import Path
from google.colab import drive, files
drive.mount("/content/drive")

BASE = Path("/content/drive/MyDrive/retail-genai")
BASE.mkdir(parents=True, exist_ok=True)
CODE_ZIP = BASE / "pair1_code.zip"
if not CODE_ZIP.exists():
    print("Select pair1_code.zip from your computer:")
    up = files.upload()
    CODE_ZIP.write_bytes(next(iter(up.values())))
REPO = Path("/content/repo")
with zipfile.ZipFile(CODE_ZIP) as z:
    z.extractall(REPO)
sys.path.insert(0, str(REPO))
print("Code ready in", REPO)"""))

c.append(md("""## 1. Run the experiments
`QUICK = True` is a ~10-minute check (1 product, 2 scenes, 50 training steps). `QUICK = False` runs everything:
5 LoRA trainings (~5-7 min each) and ~700 images - roughly **1.5 hours on a T4**.
To pause, press Stop (■). To continue - even after Colab disconnects - run all cells again: finished work is skipped."""))
c.append(code("""QUICK = False

OUT = BASE / "results" / "pair1_image_editing" / ("quick" if QUICK else "full")
cmd = [sys.executable, "-m", "pair1_image_editing.run_experiments", "--out_dir", str(OUT)]
if QUICK: cmd.append("--quick")

proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
try:
    for line in proc.stdout:
        print(line, end="")
    proc.wait()
except KeyboardInterrupt:
    proc.terminate(); proc.wait()
    print("\\n*** Paused. Run this cell again to continue where it stopped. ***")
else:
    if proc.returncode != 0:
        raise RuntimeError("Experiment run failed - see the output above")
print("Results folder:", OUT)"""))

c.append(md("## 2. Analysis"))
c.append(code("""from IPython.display import Image, display
import pandas as pd
pd.set_option("display.width", 200, "display.max_columns", 40)
from pair1_image_editing.analyze import analyze
res = analyze(OUT)
def show(p):
    if Path(p).exists(): display(Image(filename=str(p)))
print(json.dumps(json.loads((OUT / "env.json").read_text()), indent=2))"""))

c.append(md("### 2.1 What do the images look like?"))
c.append(code("""for p in sorted((OUT / "samples").glob("*.jpg")):
    print(p.stem); show(p)"""))
c.append(md("> **Your observations (visual):** does each method show the *same* product (colour, logo, shape)? Which follows the scene better?\n\n*Write here...*"))

c.append(md("### 2.2 Main results"))
c.append(code("""display(res["main"]); show(OUT / "figures" / "f1_fidelity_vs_prompt.png")"""))
c.append(md("> **Your observations:** which system keeps the product's identity better (DINO), and which follows the scene better (CLIP-T)? How far is each from the real-photo ceiling and the plain-SD floor?\n\n*Write here...*"))

c.append(md("### 2.3 Is the difference significant? (50 product-scene pairs)"))
c.append(code("""display(res["tests"].round(4))"""))
c.append(md("> **Your observations:** which differences are significant, and in how many of the 50 pairs does DreamBooth win?\n\n*Write here...*"))

c.append(md("### 2.4 By product"))
c.append(code("""display(res["per_product"]); show(OUT / "figures" / "f2_fidelity_by_product.png")"""))
c.append(md("> **Your observations:** which products are hardest to reproduce, and why might that be?\n\n*Write here...*"))

c.append(md("### 2.5 Control - IP-Adapter scale"))
c.append(code("""display(res["scale"]); print("DreamBooth (seeds 0-1):"); display(res["db_seed01"])
show(OUT / "figures" / "f3_ipadapter_scale_tradeoff.png")"""))
c.append(md("> **Your observations:** does a higher IP-Adapter scale close the fidelity gap to DreamBooth, and what does it cost in prompt-following?\n\n*Write here...*"))

c.append(md("### 2.6 Which scenes are hard?"))
c.append(code("""display(res["by_scene"])"""))
c.append(md("> **Your observations:** which scenes does each method follow worst?\n\n*Write here...*"))

c.append(md("### 2.7 Cost and business view"))
c.append(code("""from pair1_image_editing.analyze import GPU_COST_PER_HOUR_AUD, ONBOARD_PRODUCTS, IMAGES_PER_PRODUCT
print(f"Assumptions: GPU AUD {GPU_COST_PER_HOUR_AUD}/h, {ONBOARD_PRODUCTS} new products x {IMAGES_PER_PRODUCT} images each")
display(res["cost"]); show(OUT / "figures" / "f4_cost.png")"""))
c.append(md("> **Your observations (business):** how long before a newly listed product can get marketing images with each method, and what does onboarding 100 products cost?\n\n*Write here...*"))

c.append(md("### 2.8 Governance"))
c.append(code("""print("NSFW-flagged images per method:")
display(pd.read_csv(OUT / "groups.csv").groupby("method").n_nsfw_flagged.sum())
print("Closest match to a single real photo (max DINO), mean by method:")
display(pd.read_csv(OUT / "runs.csv").groupby("method").max_dino.describe()[["mean", "50%", "max"]].round(3))"""))
c.append(md("""Licences: Stable Diffusion 1.5 - CreativeML OpenRAIL-M; IP-Adapter - Apache-2.0; DreamBooth dataset images -
taken by the paper authors or from Unsplash (see `dataset/references_and_licenses.txt` in google/dreambooth).

> **Your observations (governance):** risks of making realistic images of real products (misleading buyers,
> brand/trademark issues, copying the reference photo), and how a marketplace should label and approve them.

*Write here...*"""))

c.append(md("## 3. Overall verdict and recommendation\n> Your own conclusion: which system should the marketplace use, when, and what are the limits?\n\n*Write here...*"))

c.append(md("## 4. Download the results (for the GitHub repo)\nCreates a zip of the results without the LoRA weights. Unzip it into `results/pair1_image_editing/` in the repo."))
c.append(code("""import shutil, datetime
stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
tmp = Path(f"/content/{stamp}_{OUT.name}")
shutil.copytree(OUT, tmp, ignore=shutil.ignore_patterns("lora"), dirs_exist_ok=True)
zip_path = shutil.make_archive(str(tmp), "zip", root_dir=tmp.parent, base_dir=tmp.name)
print(zip_path); files.download(zip_path)"""))

nb["cells"] = c
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb["metadata"]["accelerator"] = "GPU"
nb["metadata"]["colab"] = {"provenance": [], "gpuType": "T4"}
out = Path(__file__).with_name("01_dreambooth_vs_ipadapter_colab.ipynb")
nbf.write(nb, out)
print("Wrote", out)

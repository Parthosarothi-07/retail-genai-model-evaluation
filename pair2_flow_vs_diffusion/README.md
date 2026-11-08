# Pair 2: DDPM vs Flow Matching for synthetic catalogue images

**Lecture:** Week 10, Deep variational models (flow and diffusion)
**Task:** generate realistic, category-correct product images (Fashion-MNIST) quickly and cheaply.

| | System A | System B |
|---|---|---|
| Model | DDPM (Ho et al., NeurIPS 2020) with DDIM sampling (Song et al., ICLR 2021) | Flow Matching (Lipman et al., ICLR 2023), linear path |
| Learns | the noise added at each step | the velocity from noise to data |
| Generates by | reversing a 1000-step noising chain, or DDIM skipping steps | solving an ODE with Euler or Heun steps |

Both share the same class-conditional U-Net (2.5M parameters), training budget and classifier-free
guidance, and both are trained from scratch, so differences come from the technique alone.

## Files

| File | Purpose |
|---|---|
| `02_flow_vs_diffusion_evaluation.ipynb` | Main notebook: runs everything, shows tables, figures and sample grids, with spaces for observations |
| `data.py` | Downloads and loads Fashion-MNIST, scaled to [-1, 1] |
| `unet.py` | Shared U-Net (time and class embeddings, self-attention at 7×7) |
| `methods.py` | DDPM (DDPM/DDIM samplers) and Flow Matching (Euler/Heun samplers) |
| `train.py` | Identical training loop for both (AdamW, cosine LR, EMA, label dropout for CFG) |
| `evaluator.py` | Feature-based FID, precision/recall, category accuracy, diversity, memorisation check |
| `run_experiments.py` | Training plus sampling sweeps, resumable |
| `analyze.py` | Report tables and figures |
| `build_notebook.py` | Regenerates the notebook |

## How to run

```bash
python -m pair2_flow_vs_diffusion.run_experiments --quick   # about 5 min check
python -m pair2_flow_vs_diffusion.run_experiments           # full run, about 2-2.5 h on an RTX 3060 laptop GPU
python -m pair2_flow_vs_diffusion.analyze                   # tables and figures for the latest run
```

## Experimental setup

- **Data:** Fashion-MNIST (Xiao et al., 2017): 60k training and 10k test images, 28×28 greyscale, 10 categories.
- **Training:** 30 epochs, batch size 128, AdamW (lr 5e-4, 500 warm-up steps, cosine decay), EMA 0.999, 10% label dropout, bf16 mixed precision on GPU. 3 seeds per method.
- **Sampling sweep (guidance w = 2):** DDIM with 5, 10, 20, 50, 100 and 250 steps, DDPM ancestral with 1000 steps, Euler with 5, 10, 20, 50 and 100 steps, Heun with 5, 10, 20 and 50 steps. Also a guidance sweep (w = 1, 2, 4) at 50 steps.
- **Evaluation:** 2,000 class-balanced images per configuration (200 per category); the same count for both methods. Inception-based FID is unreliable for 28×28 greyscale images, so FID, precision and recall use features from a Fashion-MNIST classifier trained once with a fixed seed. Its test accuracy and a real-vs-real FID floor are reported in `reference.json`. Because these features are not Inception features, FID values are on a different scale from published Inception-FID numbers and should only be compared within this project.

## Implementation statement

- **What was implemented:** one shared class-conditional U-Net, DDPM (DDPM and DDIM samplers) and Flow Matching (Euler and Heun samplers) trained with an identical loop, a Fashion-MNIST feature extractor for FID/precision/recall, a memorisation check, and paired tests at matched compute.
- **Where it ran:** Windows laptop, RTX 3060 6 GB; about 2–2.5 hours for 6 trainings (2 methods × 3 seeds) and all sampling sweeps.
- **Data:** Fashion-MNIST, downloaded automatically by `data.py`.
- **Results:** `results/pair2_flow_vs_diffusion/20261103_225803_full/` (tables `t1`–`t8`, figures `f1`–`f6`, sample grids; checkpoints stay local).
- **Checks and fixes made while running:** a SciPy API change broke the FID matrix square root (fixed); near-singular covariance matrices gave warnings (small diagonal offset added); evaluation size reduced to 2,000 images per setting to fit the time available; the memorisation check turned out to cover only the first 5 categories, which is reported as a limitation.
- **User test:** blind ratings of fresh samples at matched compute, see `user_test/`.
- Code was written with AI assistance (allowed for code by the unit announcement); I ran every experiment, checked the outputs against the results files, and found and fixed the problems listed below.

## Model card notes (governance)

- **Intended use:** placeholder and augmentation imagery. Not a substitute for real product photos shown to buyers as the actual item.
- **Risks:** generated images could mislead buyers if presented as real, so label them as synthetic. A memorisation check tests whether models copy training images.
- **Licences:** Fashion-MNIST is MIT. The code is MIT.

## References

- Ho, Jain & Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020.
- Song, Meng & Ermon. *Denoising Diffusion Implicit Models.* ICLR 2021.
- Lipman et al. *Flow Matching for Generative Modeling.* ICLR 2023.
- Liu, Gong & Liu. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.* ICLR 2023.
- Ho & Salimans. *Classifier-Free Diffusion Guidance.* 2022.
- Kynkäänniemi et al. *Improved Precision and Recall Metric for Assessing Generative Models.* NeurIPS 2019.
- Xiao, Rasul & Vollgraf. *Fashion-MNIST.* arXiv 2017.

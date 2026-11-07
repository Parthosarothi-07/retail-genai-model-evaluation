# Pair 1: DreamBooth-LoRA vs IP-Adapter for personalised product photos

**Lecture:** Week 2, Image editing (identity preservation)
**Task:** show a specific product in new marketing scenes without a photo shoot.

| | System A | System B |
|---|---|---|
| Model | DreamBooth (Ruiz et al., CVPR 2023) + LoRA (Hu et al., ICLR 2022) | IP-Adapter (Ye et al., 2023) |
| Identity from | fine-tuning on 5-6 product photos ("sks" token) | one reference photo through a pre-trained image encoder |
| Setup per product | a training run | none |

Base model for both: Stable Diffusion 1.5 (DPM-Solver, 25 steps, guidance 7.5). Plain SD 1.5 is the no-personalisation baseline.

## Files

| File | Purpose |
|---|---|
| `01_dreambooth_vs_ipadapter_colab.ipynb` | Colab notebook: setup, run, analysis, observations, results download |
| `data.py` | Downloads the 5 fashion products from the DreamBooth dataset; scene prompts |
| `methods.py` | LoRA training loop, generation, IP-Adapter loading |
| `metrics.py` | DINO, CLIP-I, CLIP-T and diversity |
| `run_experiments.py` | Training, generation and scoring; resumable |
| `analyze.py` | Report tables and figures |
| `build_notebook.py` | Regenerates the notebook |

## How to run (Google Colab, T4 GPU)

1. Zip the `common/` and `pair1_image_editing/` folders as `pair1_code.zip`.
2. Open the notebook in Colab, choose **Runtime → Change runtime type → T4 GPU**, then run all cells. Upload the zip when asked; it is kept in Google Drive.
3. Results are written to `MyDrive/retail-genai/results/pair1_image_editing/`. The last cell downloads them as a zip for this repo.

The full run takes about 1.5 hours: 5 LoRA trainings of 500 steps and about 700 images.

## Experimental setup

- **Products:** backpack, colorful_sneaker, fancy_boot, pink_sunglasses, shiny_sneaker (DreamBooth dataset, 5-6 photos each, centre-cropped to 512×512).
- **DreamBooth-LoRA:** rank 16 on the U-Net attention projections (q, k, v, out), 500 steps, lr 1e-4, batch 1, fp16 mixed precision, horizontal-flip augmentation. Prompt "a photo of sks <class>". No prior-preservation loss, to keep training time practical; LoRA's low rank limits overfitting.
- **IP-Adapter:** `ip-adapter_sd15` with the first product photo as reference, scale 0.6 (sweep 0.4 and 0.8).
- **Generation:** 10 scenes × 5 products. 4 seeds for DreamBooth and IP-Adapter 0.6, 2 seeds for the baseline and the scale sweep.
- **Metrics:** DINO ViT-S/16 and CLIP ViT-B/32 similarities as in the DreamBooth paper, plus seed diversity. Paired tests over the 50 product-scene pairs.

## Model card notes (governance)

- **Intended use:** draft marketing imagery reviewed by staff before publishing. Images must be labelled as AI-generated and must not misrepresent the product.
- **Risks:** realistic images of branded products (trademark and misrepresentation), copying of the reference photo, and the safety checker's false positives and negatives.
- **Licences:** Stable Diffusion 1.5 is CreativeML OpenRAIL-M. IP-Adapter is Apache-2.0. The DreamBooth dataset images were taken by the authors or come from Unsplash (see the dataset's `references_and_licenses.txt`). Code is MIT.

## References

- Ruiz et al. *DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation.* CVPR 2023.
- Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
- Ye et al. *IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models.* arXiv 2023.
- Rombach et al. *High-Resolution Image Synthesis with Latent Diffusion Models.* CVPR 2022.
- Caron et al. *Emerging Properties in Self-Supervised Vision Transformers (DINO).* ICCV 2021.
- Radford et al. *Learning Transferable Visual Models From Natural Language Supervision (CLIP).* ICML 2021.

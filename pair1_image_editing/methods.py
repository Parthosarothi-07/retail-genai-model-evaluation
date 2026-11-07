"""The two personalisation methods compared in pair 1 (Week 2 lecture,
"Identity preservation"). Both use Stable Diffusion 1.5 as the base model.

System A - DreamBooth with LoRA (Ruiz et al., CVPR 2023; Hu et al., ICLR 2022)
    "Fine-tune parameters": a rare token ("sks") is bound to the product by
    fine-tuning low-rank adapters in the U-Net's attention layers on the
    product's 5-6 photos. Needs a training run (minutes) for every new
    product, but stores the identity in the model.

System B - IP-Adapter (Ye et al., 2023)
    "Train an image encoder": a pre-trained adapter turns ONE reference photo
    into image embeddings that are injected through decoupled cross-attention.
    No per-product training; the reference photo is given at generation time.

Same base model, scheduler, step count, guidance scale and seeds for both.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
IP_ADAPTER = ("h94/IP-Adapter", "models", "ip-adapter_sd15.bin")
TOKEN = "sks"
NEGATIVE = "lowres, blurry, deformed, distorted, watermark, text"
GEN = {"num_inference_steps": 25, "guidance_scale": 7.5}

TRAIN_CFG = {
    "steps": 500,
    "lr": 1e-4,
    "rank": 16,
    "batch_size": 1,
    "resolution": 512,
    "seed": 0,
}


def load_pipeline(device):
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float16, variant="fp16")
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def _to_tensor(img, size):
    arr = np.asarray(img.resize((size, size))).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def train_dreambooth_lora(pipe, images, class_noun: str, out_dir: Path, device, cfg: dict | None = None,
                          log=print) -> dict:
    """Fine-tune LoRA adapters on a fresh copy of the U-Net. The pipeline's own
    U-Net is not modified. Returns a summary dict (time, memory, file size)."""
    from diffusers import DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict

    cfg = {**TRAIN_CFG, **(cfg or {})}
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    unet = UNet2DConditionModel.from_pretrained(MODEL_ID, subfolder="unet", torch_dtype=torch.float16,
                                                variant="fp16").to(device)
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=cfg["rank"], lora_alpha=cfg["rank"], init_lora_weights="gaussian",
                                target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    params = []
    for p in unet.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # train LoRA weights in fp32
            params.append(p)
    n_params = sum(p.numel() for p in params)
    noise_sched = DDPMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")

    # Pre-compute latents (each photo + its mirror image) and the prompt embedding
    with torch.no_grad():
        x = torch.stack([_to_tensor(im, cfg["resolution"]) for im in images])
        x = torch.cat([x, x.flip(-1)]).to(device, torch.float16)
        latents = pipe.vae.encode(x).latent_dist.sample() * pipe.vae.config.scaling_factor
        prompt = f"a photo of {TOKEN} {class_noun}"
        ids = pipe.tokenizer(prompt, padding="max_length", max_length=pipe.tokenizer.model_max_length,
                             truncation=True, return_tensors="pt").input_ids.to(device)
        enc = pipe.text_encoder(ids)[0]

    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    unet.train()
    t0 = time.perf_counter()
    losses = []
    for step in range(1, cfg["steps"] + 1):
        idx = torch.from_numpy(rng.integers(0, len(latents), cfg["batch_size"])).to(device)
        z = latents[idx]
        noise = torch.randn_like(z)
        t = torch.randint(0, noise_sched.config.num_train_timesteps, (len(z),), device=device)
        zt = noise_sched.add_noise(z, noise, t)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            pred = unet(zt, t, enc.expand(len(z), -1, -1)).sample
        loss = F.mse_loss(pred.float(), noise.float())
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        if step % 100 == 0 or step == cfg["steps"]:
            log(f"    step {step}/{cfg['steps']} loss={np.mean(losses[-100:]):.4f}")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_time = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0

    out_dir.mkdir(parents=True, exist_ok=True)
    state = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    StableDiffusionPipeline.save_lora_weights(save_directory=str(out_dir), unet_lora_layers=state,
                                              safe_serialization=True)
    size_mb = sum(f.stat().st_size for f in out_dir.glob("*.safetensors")) / 1e6
    del unet, opt, latents
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"train_time_s": train_time, "train_peak_gpu_mb": peak, "lora_params": n_params,
            "lora_size_mb": size_mb, "final_loss_100": float(np.mean(losses[-100:])), **cfg}


@torch.no_grad()
def generate(pipe, prompt: str, seeds: list[int], device, ip_image=None) -> tuple[list, list, float]:
    """Generate one image per seed. Returns images, NSFW flags, seconds per image."""
    gens = [torch.Generator(device=device).manual_seed(s) for s in seeds]
    kwargs = dict(prompt=prompt, negative_prompt=NEGATIVE, num_images_per_prompt=len(seeds),
                  generator=gens, **GEN)
    if ip_image is not None:
        kwargs["ip_adapter_image"] = ip_image
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    out = pipe(**kwargs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    sec = (time.perf_counter() - t0) / len(seeds)
    flags = out.nsfw_content_detected or [False] * len(seeds)
    return out.images, [bool(f) for f in flags], sec


def load_ip_adapter(pipe, scale: float):
    repo, sub, weight = IP_ADAPTER
    pipe.load_ip_adapter(repo, subfolder=sub, weight_name=weight)
    pipe.set_ip_adapter_scale(scale)
    return pipe

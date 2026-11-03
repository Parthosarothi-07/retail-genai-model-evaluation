"""Train one method (DDPM or Flow Matching) with one seed.

Both methods get the identical budget: same U-Net, optimiser, learning-rate
schedule, batch size, epochs, EMA and label-dropout rate. Only the training
objective differs (noise prediction vs velocity regression).
"""
from __future__ import annotations

import copy
import math
import time

import torch

from common.utils import set_seed
from .data import load
from .methods import METHODS
from .unet import UNet, count_params

TRAIN_CFG = {
    "epochs": 30,
    "batch_size": 128,
    "lr": 5e-4,
    "warmup_steps": 500,
    "weight_decay": 0.0,
    "ema_decay": 0.999,
    "label_dropout": 0.1,   # share of labels replaced by the null label (enables CFG)
    "grad_clip": 1.0,
    "unet_channels": (64, 128, 128),
    "train_subset": None,   # None = all 60,000 images (only reduced for quick tests)
}


def train_method(method_name: str, seed: int, device, cfg: dict | None = None,
                 checkpoint_path=None, quick_eval=None, eval_epochs=(), log=print):
    """Returns (ema_model, history, summary). `quick_eval(model, epoch)` is an
    optional callback returning a dict (e.g. a cheap FID) at `eval_epochs`."""
    cfg = {**TRAIN_CFG, **(cfg or {})}
    set_seed(seed)
    method = METHODS[method_name](device=device).to(device)
    model = UNet(ch=tuple(cfg["unet_channels"])).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    x, y = load("train")
    if cfg.get("train_subset"):
        x, y = x[: cfg["train_subset"]], y[: cfg["train_subset"]]
    x, y = x.to(device), y.to(device)
    n = len(x)
    steps_per_epoch = math.ceil(n / cfg["batch_size"])
    total = steps_per_epoch * cfg["epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / cfg["warmup_steps"]) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total))
    )
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history, step = [], 0
    t_start = time.perf_counter()
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        t_ep = time.perf_counter()
        perm = torch.randperm(n, device=device)
        run_loss = 0.0
        for i in range(0, n, cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            xb, yb = x[idx], y[idx].clone()
            drop = torch.rand(len(yb), device=device) < cfg["label_dropout"]
            yb[drop] = model.num_classes
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = method.loss(model, xb, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            sched.step()
            step += 1
            with torch.no_grad():
                d = min(cfg["ema_decay"], (1 + step) / (10 + step))
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(d).add_(pm.detach(), alpha=1 - d)
            run_loss += loss.item() * len(idx)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        rec = {"method": method_name, "seed": seed, "epoch": ep,
               "train_loss": run_loss / n, "epoch_time_s": time.perf_counter() - t_ep}
        if quick_eval is not None and ep in eval_epochs:
            rec.update(quick_eval(ema, method, ep))
        history.append(rec)
        extra = f" quick-FID={rec['quick_fid']:.2f}" if "quick_fid" in rec else ""
        log(f"  {method_name} seed {seed} epoch {ep}/{cfg['epochs']} loss={rec['train_loss']:.4f} "
            f"({rec['epoch_time_s']:.1f}s){extra}")

    summary = {
        "method": method_name, "seed": seed,
        "params": count_params(model),
        "train_time_s": time.perf_counter() - t_start,
        "train_peak_gpu_mb": torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0,
        "epochs": cfg["epochs"], "steps": step, "bf16": use_amp,
    }
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"ema": ema.state_dict(), "cfg": cfg, "summary": summary}, checkpoint_path)
    return ema, history, summary


def load_checkpoint(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = UNet(ch=tuple(ck["cfg"]["unet_channels"])).to(device)
    model.load_state_dict(ck["ema"])
    return model.eval(), ck["summary"]

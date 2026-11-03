"""Run all pair-2 experiments. Resumable: every finished training run and every
evaluation row is saved immediately, and finished work is skipped on --resume.

Usage (from the repo root):
    python -m pair2_flow_vs_diffusion.run_experiments --quick     # ~5 min sanity check
    python -m pair2_flow_vs_diffusion.run_experiments             # full run (~2-2.5 h on RTX 3060 laptop)
    python -m pair2_flow_vs_diffusion.run_experiments --resume    # continue latest run

Phases
  1. Evaluator classifier (trained once, cached) + real-data reference statistics
  2. Train DDPM and Flow Matching, 3 seeds each, identical budget
     (quick FID every 10 epochs -> quality vs training time)
  3. Evaluate every trained model:
       steps sweep   DDPM: DDIM 5/10/20/50/100/250 + DDPM ancestral 1000
                     Flow Matching: Euler 5/10/20/50/100 + Heun 5/10/20/50
       guidance sweep w = 1, 2, 4 at 50 steps (DDIM / Euler)
  4. Sample grids for the report (seed 0)

Outputs: results/pair2_flow_vs_diffusion/<timestamp>/
  runs.csv / runs.jsonl   one row per (method, seed, sampler, steps, guidance)
  train_history.csv       loss + quick FID per epoch
  train_summary.csv       params, training time, peak GPU memory
  reference.json          evaluator accuracy, real-vs-real FID, memorisation reference
  samples/*.png           sample grids;  checkpoints/ (git-ignored)
  config.json, env.json, log.txt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.utils import env_info, get_device, latest_run_dir, make_run_dir, save_json  # noqa: E402
from pair2_flow_vs_diffusion.data import CLASSES, NUM_CLASSES, to_uint8  # noqa: E402
from pair2_flow_vs_diffusion.evaluator import Reference, get_evaluator, predict, fid  # noqa: E402
from pair2_flow_vs_diffusion.methods import METHODS  # noqa: E402
from pair2_flow_vs_diffusion.train import TRAIN_CFG, load_checkpoint, train_method  # noqa: E402

PAIR_NAME = "pair2_flow_vs_diffusion"
GUIDANCE = 2.0
FULL_GRID = {
    "DDPM": [("ddim", s) for s in (5, 10, 20, 50, 100, 250)] + [("ddpm", 1000)],
    "FlowMatching": [("euler", s) for s in (5, 10, 20, 50, 100)] + [("heun", s) for s in (5, 10, 20, 50)],
}
GUIDANCE_SWEEP = {"DDPM": ("ddim", 50), "FlowMatching": ("euler", 50)}
QUICK_GRID = {"DDPM": [("ddim", 10), ("ddim", 50)], "FlowMatching": [("euler", 10), ("euler", 50)]}


def log(msg, run_dir):
    print(msg, flush=True)
    with open(run_dir / "log.txt", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def read_jsonl(path):
    return pd.read_json(path, lines=True) if path.exists() and path.stat().st_size else pd.DataFrame()


@torch.no_grad()
def generate(method, model, n, sampler, steps, guidance, device, seed, bs=500):
    """Class-balanced generation: n/10 images per class. Returns images, labels, seconds/image."""
    y_all = torch.arange(NUM_CLASSES).repeat_interleave(n // NUM_CLASSES)
    gen = torch.Generator(device=device).manual_seed(seed)
    out = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for i in range(0, len(y_all), bs):
        y = y_all[i:i + bs].to(device)
        out.append(method.sample(model, y, steps=steps, sampler=sampler, guidance=guidance, generator=gen).cpu())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return torch.cat(out), y_all, (time.perf_counter() - t0) / len(y_all)


def save_grid(x, path, title=None):
    import matplotlib.pyplot as plt
    imgs = to_uint8(x)[:, 0]  # [100, 28, 28], 10 per class in class order
    rows = [np.concatenate(list(imgs[r * 10:(r + 1) * 10]), axis=1) for r in range(10)]
    grid = np.concatenate(rows, axis=0)
    fig, ax = plt.subplots(figsize=(6, 6.4))
    ax.imshow(grid, cmap="gray", vmin=0, vmax=255)
    ax.set_yticks([14 + 28 * i for i in range(10)])
    ax.set_yticklabels(CLASSES, fontsize=8)
    ax.set_xticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", default=list(METHODS))
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=TRAIN_CFG["epochs"])
    p.add_argument("--n_eval", type=int, default=2000, help="generated images per configuration (class-balanced)")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--train_subset", type=int, default=None, help="train on first N images (testing only)")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.quick:
        args.seeds, args.epochs, args.n_eval = 1, 2, 500

    run_dir = latest_run_dir(PAIR_NAME) if args.resume else None
    if run_dir is None:
        run_dir = make_run_dir(PAIR_NAME, tag="quick" if args.quick else "full")
    device = get_device(args.device)
    grid = QUICK_GRID if args.quick else FULL_GRID
    eval_epochs = (1, 2) if args.quick else tuple(range(10, args.epochs + 1, 10))
    train_cfg = {**TRAIN_CFG, "epochs": args.epochs, "train_subset": args.train_subset}
    save_json(env_info(), run_dir / "env.json")
    save_json({"args": vars(args), "train_cfg": train_cfg, "guidance": GUIDANCE,
               "grid": grid, "guidance_sweep": GUIDANCE_SWEEP}, run_dir / "config.json")
    log(f"Run folder: {run_dir}\nDevice: {device}", run_dir)

    # ---------- Phase 1: evaluator + reference ----------
    evaluator, eval_acc = get_evaluator(device, log=lambda m: log(m, run_dir))
    ref = Reference(evaluator, device, n_real=min(5000, args.n_eval))
    save_json({"evaluator_test_accuracy": eval_acc, "fid_real_vs_real": ref.fid_real_vs_real,
               "mem_nn_median_test_vs_train": float(np.median(ref.test_nn))}, run_dir / "reference.json")
    log(f"Evaluator test accuracy {eval_acc:.4f}; real-vs-real FID {ref.fid_real_vs_real:.3f}", run_dir)

    def quick_eval(model, method, ep):
        x, y, _ = generate(method, model, min(1000, args.n_eval), *(("ddim", 50) if method.name == "DDPM" else ("euler", 50)),
                           GUIDANCE, device, seed=999)
        _, _, f = predict(evaluator, x, device)
        return {"quick_fid": fid(f, ref.test_feats)}

    # ---------- Phase 2: training ----------
    ck_dir = run_dir / "checkpoints"
    summ_path, hist_path = run_dir / "train_summary.jsonl", run_dir / "train_history.jsonl"
    for m in args.methods:
        for s in range(args.seeds):
            ck = ck_dir / f"{m}_seed{s}.pt"
            if ck.exists():
                log(f"Skip training {m} seed {s} (checkpoint exists)", run_dir)
                continue
            log(f"Training {m} seed {s}", run_dir)
            _, hist, summ = train_method(m, s, device, train_cfg, ck, quick_eval, eval_epochs,
                                         log=lambda msg: log(msg, run_dir))
            for h in hist:
                append_jsonl(hist_path, h)
            append_jsonl(summ_path, summ)
            read_jsonl(hist_path).to_csv(run_dir / "train_history.csv", index=False)
            read_jsonl(summ_path).to_csv(run_dir / "train_summary.csv", index=False)
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # ---------- Phase 3: evaluation ----------
    runs_path = run_dir / "runs.jsonl"
    done = read_jsonl(runs_path)
    done_keys = set() if done.empty else {
        f"{r.method}|{r.seed}|{r.sampler}|{r.steps}|{r.guidance}" for r in done.itertuples()}
    for m in args.methods:
        method = METHODS[m](device=device).to(device)
        configs = [(smp, st, GUIDANCE) for smp, st in grid[m]]
        smp, st = GUIDANCE_SWEEP[m]
        configs += [(smp, st, w) for w in (1.0, 4.0)] if not args.quick else []
        for s in range(args.seeds):
            model, summ = load_checkpoint(ck_dir / f"{m}_seed{s}.pt", device)
            for smp, st, w in configs:
                key = f"{m}|{s}|{smp}|{st}|{w}"
                if key in done_keys:
                    continue
                x, y, spi = generate(method, model, args.n_eval, smp, st, w, device, seed=s)
                metrics = ref.evaluate(x, y)
                row = {"method": m, "seed": s, "sampler": smp, "steps": st,
                       "nfe": method.nfe(st, smp), "guidance": w,
                       "sec_per_image": spi, "images_per_sec": 1 / spi, **metrics}
                append_jsonl(runs_path, row)
                read_jsonl(runs_path).to_csv(run_dir / "runs.csv", index=False)
                log(f"  {m} seed {s} {smp}-{st} w={w}: FID={metrics['fid']:.3f} "
                    f"prec={metrics['precision']:.3f} rec={metrics['recall']:.3f} "
                    f"class_acc={metrics['class_acc']:.3f} {spi * 1000:.2f} ms/img", run_dir)
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # ---------- Phase 4: sample grids (seed 0) ----------
    for m in args.methods:
        method = METHODS[m](device=device).to(device)
        model, _ = load_checkpoint(ck_dir / f"{m}_seed0.pt", device)
        for smp, st in grid[m]:
            if st not in (10, 50, 1000):
                continue
            x, _, _ = generate(method, model, 100, smp, st, GUIDANCE, device, seed=0, bs=100)
            save_grid(x, run_dir / "samples" / f"{m}_{smp}{st}.png",
                      f"{m} - {smp.upper()} {st} steps (NFE {method.nfe(st, smp)})")
    from pair2_flow_vs_diffusion.data import load
    xr, yr = load("test")
    idx = torch.cat([torch.nonzero(yr == c)[:10, 0] for c in range(NUM_CLASSES)])
    save_grid(xr[idx], run_dir / "samples" / "real_test_images.png", "Real Fashion-MNIST test images")
    log("Done.", run_dir)


if __name__ == "__main__":
    main()

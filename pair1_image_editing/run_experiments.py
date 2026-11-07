"""Run all pair-1 experiments (designed for Google Colab, T4 GPU, 16 GB).

Usage:
    python -m pair1_image_editing.run_experiments --out_dir <folder> --quick   # ~10 min check
    python -m pair1_image_editing.run_experiments --out_dir <folder>           # full run, ~1.5 h on a T4

Resumable: every LoRA, image and record is saved as soon as it is made, and
anything already in <out_dir> is skipped. On Colab, point --out_dir at Google
Drive so a disconnect loses nothing; just run the same command again.

Phases
  1. Download the 5 fashion products (DreamBooth dataset)
  2. Train a DreamBooth-LoRA for each product (System A)
  3. Generate 10 marketing scenes per product:
       base         plain Stable Diffusion 1.5, class word only (no personalisation), 2 seeds
       dreambooth   "a sks <class> ..." with the product's LoRA, 4 seeds
       ip_0.6       IP-Adapter (System B), 1 reference photo, scale 0.6, 4 seeds
       ip_0.4/0.8   IP-Adapter scale sweep, 2 seeds
  4. Score every image (DINO, CLIP-I, CLIP-T, diversity)
  5. Sample grids per product
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.utils import env_info, get_device, save_json  # noqa: E402
from pair1_image_editing.data import PROMPTS, SUBJECTS, load_images  # noqa: E402
from pair1_image_editing import methods as M  # noqa: E402

PAIR_NAME = "pair1_image_editing"


def log(msg, out_dir):
    print(msg, flush=True)
    with open(out_dir / "log.txt", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def read_jsonl(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def method_plan(seeds: int, sweep_seeds: int, quick: bool):
    """(method name, seeds, ip scale or None)."""
    plan = [("base", list(range(min(2, seeds))), None),
            ("dreambooth", list(range(seeds)), None),
            ("ip_0.6", list(range(seeds)), 0.6)]
    if not quick:
        plan += [("ip_0.4", list(range(sweep_seeds)), 0.4), ("ip_0.8", list(range(sweep_seeds)), 0.8)]
    return plan


def image_path(out_dir, method, subject, p_idx, seed):
    return out_dir / "images" / method / subject / f"p{p_idx:02d}_s{seed}.jpg"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--subjects", nargs="+", default=list(SUBJECTS))
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--sweep_seeds", type=int, default=2)
    p.add_argument("--train_steps", type=int, default=M.TRAIN_CFG["steps"])
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    prompts = PROMPTS
    if args.quick:
        args.subjects, args.seeds, args.train_steps = args.subjects[:1], 1, 50
        prompts = PROMPTS[:2]

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    env = env_info()
    for pkg in ["diffusers", "transformers", "peft", "accelerate"]:
        try:
            env[pkg] = __import__(pkg).__version__
        except Exception:
            pass
    save_json(env, out / "env.json")
    plan = method_plan(args.seeds, args.sweep_seeds, args.quick)
    save_json({"args": vars(args), "train_cfg": {**M.TRAIN_CFG, "steps": args.train_steps},
               "model": M.MODEL_ID, "ip_adapter": M.IP_ADAPTER, "generation": M.GEN,
               "negative_prompt": M.NEGATIVE, "prompts": prompts, "subjects": SUBJECTS,
               "plan": plan}, out / "config.json")
    log(f"Output folder: {out}\nDevice: {device} ({env.get('gpu', 'cpu')})", out)
    if device.type != "cuda":
        log("WARNING: no GPU found. On Colab: Runtime > Change runtime type > T4 GPU.", out)

    # ---------- 1. data ----------
    refs = {s: load_images(s) for s in args.subjects}
    for s, ims in refs.items():
        log(f"  {s}: {len(ims)} photos", out)

    pipe = M.load_pipeline(device)

    # ---------- 2. DreamBooth-LoRA training ----------
    train_path = out / "train.jsonl"
    trained = {r["subject"] for r in read_jsonl(train_path)}
    for s in args.subjects:
        lora_dir = out / "lora" / s
        if s in trained and any(lora_dir.glob("*.safetensors")):
            log(f"Skip training {s} (already done)", out)
            continue
        log(f"Training DreamBooth-LoRA for {s} ({args.train_steps} steps)", out)
        summ = M.train_dreambooth_lora(pipe, refs[s], SUBJECTS[s], lora_dir, device,
                                       {"steps": args.train_steps}, log=lambda m: log(m, out))
        append_jsonl(train_path, {"subject": s, **summ})
        log(f"  done in {summ['train_time_s']:.0f}s, peak {summ['train_peak_gpu_mb']:.0f} MB, "
            f"LoRA {summ['lora_size_mb']:.1f} MB", out)

    # ---------- 3. generation ----------
    gen_path = out / "generation.jsonl"
    done = {(r["method"], r["subject"], r["prompt_idx"]) for r in read_jsonl(gen_path)}

    def run_method(method, seeds, ip_scale):
        for s in args.subjects:
            cls = SUBJECTS[s]
            lora_loaded = False
            for pi, tmpl in enumerate(prompts):
                if (method, s, pi) in done:
                    continue
                if method == "dreambooth" and not lora_loaded:
                    pipe.load_lora_weights(str(out / "lora" / s), weight_name="pytorch_lora_weights.safetensors")
                    lora_loaded = True
                prompt = tmpl.format(f"{M.TOKEN} {cls}" if method == "dreambooth" else cls)
                ip_img = refs[s][0] if ip_scale is not None else None
                try:
                    imgs, flags, sec = M.generate(pipe, prompt, seeds, device, ip_image=ip_img)
                except Exception:
                    log(f"FAILED {method} {s} p{pi}\n{traceback.format_exc()}", out)
                    continue
                for im, seed in zip(imgs, seeds):
                    fp = image_path(out, method, s, pi, seed)
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    im.save(fp, quality=92)
                append_jsonl(gen_path, {"method": method, "subject": s, "prompt_idx": pi, "prompt": prompt,
                                        "scene": tmpl.format(cls), "seeds": seeds, "nsfw_flags": flags,
                                        "sec_per_image": sec, "ip_scale": ip_scale})
                log(f"  {method} {s} p{pi}: {sec:.2f}s/img" + (f" NSFW-flagged {sum(flags)}" if any(flags) else ""), out)
            if lora_loaded:
                pipe.unload_lora_weights()

    for method, seeds, scale in [m for m in plan if m[2] is None]:
        log(f"Generating: {method}", out)
        run_method(method, seeds, None)
    ip_methods = [m for m in plan if m[2] is not None]
    if any((m[0], s, pi) not in done for m in ip_methods for s in args.subjects for pi in range(len(prompts))):
        M.load_ip_adapter(pipe, 0.6)
        for method, seeds, scale in ip_methods:
            log(f"Generating: {method} (IP-Adapter scale {scale})", out)
            pipe.set_ip_adapter_scale(scale)
            run_method(method, seeds, scale)
        pipe.unload_ip_adapter()

    del pipe
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---------- 4. scoring ----------
    from PIL import Image

    from pair1_image_editing.metrics import Scorer, mean_pairwise_distance
    log("Scoring images (DINO, CLIP)", out)
    sc = Scorer(device)
    ref_stats, ref_emb = {}, {}
    for s in args.subjects:
        d, c = sc.dino_embed(refs[s]), sc.clip_image_embed(refs[s])
        ref_emb[s] = (d, c)
        n = len(d)
        ref_stats[s] = {"n_photos": n,
                        "dino_real_vs_real": float(((d @ d.T).sum() - n) / (n * (n - 1))),
                        "clip_i_real_vs_real": float(((c @ c.T).sum() - n) / (n * (n - 1)))}
    save_json(ref_stats, out / "reference.json")

    rows, groups = [], []
    for r in read_jsonl(gen_path):
        s, method, pi = r["subject"], r["method"], r["prompt_idx"]
        if s not in ref_emb:
            continue
        files = [image_path(out, method, s, pi, sd) for sd in r["seeds"]]
        keep = [(f, sd) for f, sd, flag in zip(files, r["seeds"], r["nsfw_flags"]) if not flag and f.exists()]
        if not keep:
            continue
        ims = [Image.open(f).convert("RGB") for f, _ in keep]
        d, c = sc.dino_embed(ims), sc.clip_image_embed(ims)
        t = sc.clip_text_embed([r["scene"]])[0]
        dref, cref = ref_emb[s]
        for k, (f, sd) in enumerate(keep):
            rows.append({"method": method, "subject": s, "prompt_idx": pi, "scene": r["scene"], "seed": sd,
                         "dino": float((d[k] @ dref.T).mean()), "max_dino": float((d[k] @ dref.T).max()),
                         "clip_i": float((c[k] @ cref.T).mean()), "clip_t": float(c[k] @ t),
                         "sec_per_image": r["sec_per_image"], "file": str(f.relative_to(out))})
        groups.append({"method": method, "subject": s, "prompt_idx": pi, "n_images": len(keep),
                       "n_nsfw_flagged": int(sum(r["nsfw_flags"])), "diversity": mean_pairwise_distance(d),
                       "sec_per_image": r["sec_per_image"]})
    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    pd.DataFrame(groups).to_csv(out / "groups.csv", index=False)
    pd.DataFrame(read_jsonl(train_path)).to_csv(out / "train_summary.csv", index=False)
    log(f"Scored {len(rows)} images", out)

    # ---------- 5. sample grids ----------
    import matplotlib.pyplot as plt
    show_methods = [m for m in ["base", "dreambooth", "ip_0.6"] if m in {x[0] for x in plan}]
    labels = {"base": "Plain SD 1.5\n(no product)", "dreambooth": "DreamBooth-LoRA", "ip_0.6": "IP-Adapter (0.6)"}
    for s in args.subjects:
        cols = min(5, len(prompts))
        fig, axes = plt.subplots(len(show_methods) + 1, cols, figsize=(2.4 * cols, 2.5 * (len(show_methods) + 1)))
        for j in range(cols):
            ax = axes[0, j]
            if j < len(refs[s]):
                ax.imshow(refs[s][j])
            ax.set_title("Real photo" + (" (IP ref)" if j == 0 else ""), fontsize=8)
            ax.axis("off")
        for i, m in enumerate(show_methods, start=1):
            for j in range(cols):
                ax = axes[i, j]
                f = image_path(out, m, s, j, 0)
                if f.exists():
                    ax.imshow(Image.open(f))
                ax.set_xticks([]); ax.set_yticks([])
                if i == len(show_methods):
                    ax.set_xlabel(prompts[j].format("…")[:34], fontsize=7)
                if j == 0:
                    ax.set_ylabel(labels[m], fontsize=9)
        fig.suptitle(f"{s.replace('_', ' ')} - seed 0", fontsize=11)
        (out / "samples").mkdir(exist_ok=True)
        fig.savefig(out / "samples" / f"{s}.jpg", dpi=110, bbox_inches="tight")
        plt.close(fig)
    log("Done.", out)


if __name__ == "__main__":
    main()

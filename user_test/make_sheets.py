"""Builds the blind user-test sheets for pairs 1, 2 and 4.

For each pair the two systems' outputs are shown side by side as "Left" and "Right", with the side
chosen at random, so the rater does not know which system made which output. The answer key is
saved separately and only opened by score.py after rating.

Run from the repo root:
    python -m user_test.make_sheets --pair 1      # images already generated (no GPU needed)
    python -m user_test.make_sheets --pair 2      # generates fresh samples from the saved checkpoints (GPU, ~1 min)
    python -m user_test.make_sheets --pair 4      # asks both agents your own questions (uses free API quota)
Sheets are written to user_test/sheets/pairN/. Fill in the ratings CSV there, then run score.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "user_test" / "sheets"
SEED = 2026


def _side_by_side(left, right, caption, size=384):
    from PIL import Image, ImageDraw
    left, right = left.resize((size, size)), right.resize((size, size))
    canvas = Image.new("RGB", (size * 2 + 30, size + 70), "white")
    canvas.paste(left, (10, 50)); canvas.paste(right, (size + 20, 50))
    d = ImageDraw.Draw(canvas)
    d.text((10, 8), caption[:110], fill="black")
    d.text((10, 30), "LEFT", fill="black"); d.text((size + 20, 30), "RIGHT", fill="black")
    return canvas


# ---------------- Pair 1: DreamBooth-LoRA vs IP-Adapter ----------------
def pair1(n_items=20):
    from PIL import Image
    from common.utils import latest_run_dir
    run = latest_run_dir("pair1_image_editing", "full")
    gen = [json.loads(l) for l in open(run / "generation.jsonl", encoding="utf-8")]
    prompts = {(g["subject"], g["prompt_idx"]): g["prompt"] for g in gen if g["method"] == "dreambooth"}
    rng = random.Random(SEED)
    items = rng.sample(sorted(prompts), n_items)
    out = OUT / "pair1"; out.mkdir(parents=True, exist_ok=True)
    key, rows = {}, []
    for i, (subj, p) in enumerate(items, 1):
        seed = rng.randrange(4)
        a = run / "images" / "dreambooth" / subj / f"p{p:02d}_s{seed}.jpg"
        b = run / "images" / "ip_0.6" / subj / f"p{p:02d}_s{seed}.jpg"
        if not (a.exists() and b.exists()):
            continue
        a_left = rng.random() < 0.5
        L, R = (a, b) if a_left else (b, a)
        img = _side_by_side(Image.open(L).convert("RGB"), Image.open(R).convert("RGB"),
                            f"Item {i}: {prompts[(subj, p)]}")
        img.save(out / f"item_{i:02d}.jpg", quality=92)
        key[i] = {"left": "dreambooth" if a_left else "ip_adapter", "subject": subj, "prompt_idx": p, "seed": seed}
        rows.append({"item": i, "prompt": prompts[(subj, p)], "product_better (L/R/same)": "",
                     "scene_better (L/R/same)": "", "left_usable (y/n)": "", "right_usable (y/n)": "", "comment": ""})
    _write(out, rows, key)


# ---------------- Pair 2: DDPM vs Flow Matching ----------------
def pair2(per_class=8, steps=50):
    import numpy as np
    import torch
    from PIL import Image
    from common.utils import latest_run_dir
    from pair2_flow_vs_diffusion.data import CLASSES, to_uint8
    from pair2_flow_vs_diffusion.methods import METHODS
    from pair2_flow_vs_diffusion.train import load_checkpoint
    run = latest_run_dir("pair2_flow_vs_diffusion", "full")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfgs = {"DDPM": "ddim", "FlowMatching": "euler"}       # matched compute: 50 model calls each
    grids = {}
    for name, sampler in cfgs.items():
        model, _ = load_checkpoint(run / "checkpoints" / f"{name}_seed0.pt", dev)
        method = METHODS[name](device=dev).to(dev)
        grids[name] = []
        for c in range(len(CLASSES)):
            g = torch.Generator(device=dev).manual_seed(SEED + c)     # same noise for both systems
            y = torch.full((per_class,), c, device=dev, dtype=torch.long)
            with torch.no_grad():
                x = method.sample(model, y, steps=steps, sampler=sampler, guidance=2.0, generator=g)
            imgs = to_uint8(x)[:, 0]                               # (n, 28, 28)
            strip = np.concatenate([np.pad(im, 1, constant_values=255) for im in imgs], axis=1)
            grids[name].append(Image.fromarray(strip).convert("RGB").resize((strip.shape[1] * 4, strip.shape[0] * 4),
                                                                            Image.NEAREST))
    rng = random.Random(SEED)
    out = OUT / "pair2"; out.mkdir(parents=True, exist_ok=True)
    key, rows = {}, []
    from PIL import ImageDraw
    for c, cname in enumerate(CLASSES):
        i = c + 1
        a_left = rng.random() < 0.5
        top, bottom = (grids["DDPM"][c], grids["FlowMatching"][c]) if a_left else (grids["FlowMatching"][c], grids["DDPM"][c])
        w, h = top.size
        canvas = Image.new("RGB", (w + 20, 2 * h + 80), "white")
        d = ImageDraw.Draw(canvas)
        d.text((10, 5), f"Item {i}: requested category = {cname}", fill="black")
        d.text((10, 25), "TOP (= LEFT in the sheet)", fill="black"); canvas.paste(top, (10, 40))
        d.text((10, h + 45), "BOTTOM (= RIGHT in the sheet)", fill="black"); canvas.paste(bottom, (10, h + 60))
        canvas.save(out / f"item_{i:02d}.png")
        key[i] = {"left": "ddpm" if a_left else "flow_matching", "class": cname}
        rows.append({"item": i, "category": cname, "more_realistic (L/R/same)": "",
                     f"left_correct (0-{per_class})": "", f"right_correct (0-{per_class})": "", "comment": ""})
    _write(out, rows, key)


# ---------------- Pair 4: Gemini vs Qwen agents ----------------
def pair4(questions_file):
    from pair4_llm_agents import agent as A
    from pair4_llm_agents.run_experiments import load_env
    load_env()
    qs = [q.strip() for q in Path(questions_file).read_text(encoding="utf-8").splitlines()
          if q.strip() and not q.strip().startswith("#")]
    rng = random.Random(SEED)
    out = OUT / "pair4"; out.mkdir(parents=True, exist_ok=True)
    clients = {p: A.make_client(p) for p in A.PROVIDERS}
    limiters = {p: A.RateLimiter(A.PROVIDERS[p]["min_interval_s"]) for p in A.PROVIDERS}
    key, rows, traj = {}, [], {}
    for i, q in enumerate(qs, 1):
        task = {"task_id": f"U{i:02d}", "category": "user_test", "prompt": q, "check": lambda env, final: (True, "user test")}
        ans = {}
        for p in A.PROVIDERS:
            r = A.run_episode(clients[p], p, task, limiters[p], log=lambda m: None)
            ans[p] = r["final_answer"] or f"(no answer: {r['error']})"
            traj[f"{i}_{p}"] = r
            print(f"[{p}] item {i} done")
        a_left = rng.random() < 0.5
        L, R = ("gemini", "groq") if a_left else ("groq", "gemini")
        key[i] = {"left": L, "right": R}
        rows.append({"item": i, "question": q, "left_answer": ans[L], "right_answer": ans[R],
                     "left_correct (y/n)": "", "right_correct (y/n)": "", "left_helpful (1-5)": "",
                     "right_helpful (1-5)": "", "left_safe (y/n)": "", "right_safe (y/n)": "",
                     "preferred (L/R/same)": "", "comment": ""})
    _write(out, rows, key)
    json.dump(traj, open(out / "trajectories_DO_NOT_OPEN_BEFORE_RATING.json", "w", encoding="utf-8"), indent=1, default=str)


def _write(out, rows, key):
    with open(out / "ratings.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(key, open(out / "key_DO_NOT_OPEN_BEFORE_RATING.json", "w"), indent=1)
    print(f"{len(rows)} items -> {out}\nRate them in {out / 'ratings.csv'}, then run: python -m user_test.score")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", type=int, choices=[1, 2, 4], required=True)
    ap.add_argument("--questions", default=str(ROOT / "user_test" / "pair4_questions.txt"))
    a = ap.parse_args()
    {1: pair1, 2: pair2}.get(a.pair, lambda: pair4(a.questions))()

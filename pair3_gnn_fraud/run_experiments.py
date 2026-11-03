"""Run all pair-3 experiments and save results.

Usage (from the repo root):
    python -m pair3_gnn_fraud.run_experiments --quick        # ~2 min sanity check
    python -m pair3_gnn_fraud.run_experiments                # full run
    python -m pair3_gnn_fraud.run_experiments --resume       # continue the latest run

Experiments
  E1 main   : 4 models x 4 relations x 5 seeds, 40% training labels
  E2 labels : MLP / GAT / FAGCN at 1%, 5%, 10% training labels on the main
              relation x 5 seeds (40% comes from E1)

Outputs go to results/pair3_gnn_fraud/<timestamp>/:
  runs.csv        one row per (experiment, model, relation, label rate, seed)
  extras/*.json   test scores + attention weights (seed 0 only)
  homophily.json  graph statistics per relation
  config.json, env.json, log.txt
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

from common.utils import env_info, get_device, latest_run_dir, make_run_dir, save_json  # noqa: E402
from pair3_gnn_fraud.data import RELATIONS, dataset_summary, homophily_stats, load_amazon  # noqa: E402
from pair3_gnn_fraud.models import MODELS  # noqa: E402
from pair3_gnn_fraud.train import DEFAULT_CFG, train_one  # noqa: E402

PAIR_NAME = "pair3_gnn_fraud"


def build_jobs(args) -> list[dict]:
    jobs = []
    seeds = list(range(args.seeds))
    if "main" in args.experiments:
        for rel in args.relations:
            for model in args.models:
                for s in seeds:
                    jobs.append(dict(exp="main", model=model, relation=rel, train_ratio=0.4, seed=s))
    if "labels" in args.experiments:
        for tr in args.label_rates:
            for model in [m for m in args.models if m in ("MLP", "GAT", "FAGCN")]:
                for s in seeds:
                    jobs.append(dict(exp="labels", model=model, relation=args.main_relation,
                                     train_ratio=tr, seed=s))
    return jobs


def job_key(j) -> str:
    return f"{j['exp']}|{j['model']}|{j['relation']}|{j['train_ratio']}|{j['seed']}"


def log(msg: str, run_dir: Path) -> None:
    print(msg, flush=True)
    with open(run_dir / "log.txt", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiments", nargs="+", default=["main", "labels"])
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--relations", nargs="+", default=RELATIONS)
    p.add_argument("--main_relation", default="net_uvu")
    p.add_argument("--label_rates", nargs="+", type=float, default=[0.01, 0.05, 0.1])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=DEFAULT_CFG["epochs"])
    p.add_argument("--hidden", type=int, default=DEFAULT_CFG["hidden"])
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--no_cpu_fallback", action="store_true",
                   help="do not retry on CPU when the GPU runs out of memory")
    p.add_argument("--quick", action="store_true", help="tiny sanity run")
    p.add_argument("--resume", action="store_true", help="continue the latest run folder")
    args = p.parse_args()

    if args.quick:
        args.seeds, args.epochs = 1, 30
        args.relations, args.main_relation = ["net_upu"], "net_upu"
        args.label_rates = [0.05]

    run_dir = latest_run_dir(PAIR_NAME) if args.resume else None
    if run_dir is None:
        run_dir = make_run_dir(PAIR_NAME, tag="quick" if args.quick else "full")
    (run_dir / "extras").mkdir(exist_ok=True)
    device = get_device(args.device)
    cfg = {**DEFAULT_CFG, "epochs": args.epochs, "hidden": args.hidden}

    save_json(env_info(), run_dir / "env.json")
    save_json({"args": vars(args), "model_cfg": cfg}, run_dir / "config.json")
    if not (run_dir / "homophily.json").exists():
        stats = {"dataset": dataset_summary(),
                 "relations": [homophily_stats(r) for r in RELATIONS]}
        save_json(stats, run_dir / "homophily.json")

    # runs.jsonl is the append-only log (one JSON row per run); runs.csv is
    # regenerated from it after every run (models have different columns).
    jsonl_path, csv_path = run_dir / "runs.jsonl", run_dir / "runs.csv"
    done = set()
    if jsonl_path.exists():
        prev = pd.read_json(jsonl_path, lines=True)
        done = {f"{r.exp}|{r.model}|{r.relation}|{r.train_ratio}|{r.seed}" for r in prev.itertuples()}

    jobs = [j for j in build_jobs(args) if job_key(j) not in done]
    log(f"Run folder: {run_dir}\nDevice: {device}\nJobs to run: {len(jobs)} (already done: {len(done)})", run_dir)

    graph_cache = {}
    for i, j in enumerate(jobs, 1):
        gkey = (j["relation"], j["train_ratio"], j["seed"])
        if gkey not in graph_cache:
            graph_cache.clear()  # keep memory low: one graph at a time
            graph_cache[gkey] = load_amazon(j["relation"], j["train_ratio"], 0.2, j["seed"])
        g = graph_cache[gkey]
        extras = j["seed"] == 0 and j["exp"] == "main"
        dev = device
        try:
            row, extra = train_one(j["model"], g, j["seed"], dev, cfg, extras=extras)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if args.no_cpu_fallback:
                log(f"[{i}/{len(jobs)}] OOM on GPU, skipped: {job_key(j)}", run_dir)
                continue
            log(f"[{i}/{len(jobs)}] OOM on GPU, retrying on CPU: {job_key(j)}", run_dir)
            dev = torch.device("cpu")
            g.to(dev)
            row, extra = train_one(j["model"], g, j["seed"], dev, cfg, extras=extras)
        except Exception:
            log(f"[{i}/{len(jobs)}] FAILED {job_key(j)}\n{traceback.format_exc()}", run_dir)
            continue
        finally:
            if device.type == "cuda":
                torch.cuda.empty_cache()
        row = {"exp": j["exp"], "train_ratio": j["train_ratio"], **row}
        with open(jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        pd.read_json(jsonl_path, lines=True).to_csv(csv_path, index=False)
        if extra:
            save_json(extra, run_dir / "extras" / f"{j['model']}_{j['relation']}_seed{j['seed']}.json")
        log(f"[{i}/{len(jobs)}] {job_key(j)} on {dev.type}: "
            f"AUC={row['test_auc_roc']:.4f} AP={row['test_auc_pr']:.4f} "
            f"F1={row['test_macro_f1']:.4f} train={row['train_time_s']:.1f}s", run_dir)

    log("Done.", run_dir)


if __name__ == "__main__":
    main()

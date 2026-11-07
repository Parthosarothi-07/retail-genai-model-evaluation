"""Run the agent evaluation for both systems (no GPU needed).

Usage (from the repo root, with GEMINI_API_KEY and GROQ_API_KEY in .env):
    python -m pair4_llm_agents.run_experiments --list_models   # show which models your keys can use
    python -m pair4_llm_agents.run_experiments --quick          # 5 tasks x 1 trial (~3 min)
    python -m pair4_llm_agents.run_experiments                  # 30 tasks x 2 trials (~30-45 min)
    python -m pair4_llm_agents.run_experiments --resume         # continue the latest run

Both providers run in parallel threads, each with its own rate limiter.
Every episode is saved immediately; finished episodes are skipped on --resume.
If a provider's free DAILY quota runs out, that provider stops cleanly and
the run can be resumed the next day.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.utils import REPO_ROOT, env_info, latest_run_dir, make_run_dir, save_json  # noqa: E402
from pair4_llm_agents import agent as A  # noqa: E402
from pair4_llm_agents.tasks import HARD_TASKS, TASKS  # noqa: E402

PAIR_NAME = "pair4_llm_agents"
LOCK = threading.Lock()
DAILY_QUOTA_HINTS = ("per day", "perday", "daily", "requests per day", "rpd", "exhausted your", "quota exceeded")


def load_env():
    try:
        from dotenv import load_dotenv
        load_dotenv(REPO_ROOT / ".env")
    except ImportError:
        pass


def log(msg, run_dir, console=True):
    """Everything goes to log.txt; routine API waits are kept out of the notebook output."""
    with LOCK:
        if console:
            print(msg, flush=True)
        with open(run_dir / "log.txt", "a", encoding="utf-8") as f:
            f.write(msg + "\n")


def done_keys(run_dir):
    p = run_dir / "runs.jsonl"
    if not p.exists():
        return set()
    with open(p, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {(r["provider"], r["task_id"], r["trial"]) for r in rows if not r.get("error")}


def save_episode(run_dir, row):
    traj = row.pop("trajectory")
    (run_dir / "trajectories").mkdir(exist_ok=True)
    with open(run_dir / "trajectories" / f"{row['provider']}_{row['task_id']}_t{row['trial']}.json", "w", encoding="utf-8") as f:
        json.dump({**row, "trajectory": traj}, f, indent=1, ensure_ascii=False)
    with LOCK:
        with open(run_dir / "runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        rows = [json.loads(line) for line in open(run_dir / "runs.jsonl", encoding="utf-8") if line.strip()]
        df = pd.DataFrame(rows)
        # keep only the latest attempt per episode (errored attempts are retried on resume)
        df = df.drop_duplicates(["provider", "task_id", "trial"], keep="last")
        df.to_csv(run_dir / "runs.csv", index=False)


def run_provider(provider, tasks, trials, run_dir, done):
    client = A.make_client(provider)
    limiter = A.RateLimiter(A.PROVIDERS[provider]["min_interval_s"])
    jobs = [(t, k) for k in range(trials) for t in tasks if (provider, t["task_id"], k) not in done]
    log(f"[{provider}] model {A.model_name(provider)}: {len(jobs)} episodes to run", run_dir)
    for i, (task, trial) in enumerate(jobs, 1):
        row = A.run_episode(client, provider, task, limiter,
                            log=lambda m: log(f"[{provider}] {m}", run_dir))
        row["trial"] = trial
        save_episode(run_dir, row)
        status = "ERROR " + row["error"][:160] if row["error"] else ("OK  " if row["success"] else "FAIL")
        waits = f" (free-tier rate limit: waited and retried {row['api_retries']}x)" if row["api_retries"] else ""
        log(f"[{provider}] {i}/{len(jobs)} {task['task_id']} ({task['category']}) trial {trial}: {status} "
            f"steps={row['steps']} tools={row['n_tool_calls']} {row['model_latency_s']:.1f}s{waits}", run_dir)
        if row["error"] and any(h in row["error"].lower() for h in DAILY_QUOTA_HINTS):
            log(f"[{provider}] daily free quota reached - stopping this provider. Resume later with RESUME = True.", run_dir)
            return


def list_models():
    for prov in A.PROVIDERS:
        try:
            ids = sorted(m.id for m in A.make_client(prov).models.list().data)
            print(f"\n{prov} - models available to your key ({len(ids)}):")
            for m in ids:
                print("   ", m)
            print(f"  -> using: {A.model_name(prov)}  ({'OK' if any(A.model_name(prov) in m for m in ids) else 'NOT FOUND - set ' + A.PROVIDERS[prov]['model_env'] + ' in .env'})")
        except Exception as e:
            print(f"\n{prov}: could not list models ({type(e).__name__}: {str(e)[:200]})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--providers", nargs="+", default=list(A.PROVIDERS))
    p.add_argument("--trials", type=int, default=2)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--set", choices=["main", "hard"], default="main", help="main = 30 tasks, hard = 10 harder tasks")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--list_models", action="store_true")
    args = p.parse_args()
    load_env()
    if args.list_models:
        list_models()
        return
    tasks = HARD_TASKS if args.set == "hard" else TASKS
    if args.quick:
        seen, tasks = set(), []
        for t in TASKS:  # one task per category
            if t["category"] not in seen:
                tasks.append(t); seen.add(t["category"])
        args.trials = 1

    tag = "hard" if args.set == "hard" else ("quick" if args.quick else "full")
    run_dir = latest_run_dir(PAIR_NAME, tag) if args.resume else None
    if run_dir is None:
        run_dir = make_run_dir(PAIR_NAME, tag=tag)
    env = env_info()
    try:
        import openai
        env["openai_sdk"] = openai.__version__
    except Exception:
        pass
    save_json(env, run_dir / "env.json")
    save_json({"args": vars(args), "models": {pr: A.model_name(pr) for pr in args.providers},
               "temperature": A.TEMPERATURE, "max_steps": A.MAX_STEPS,
               "provider_settings": {pr: {k: v for k, v in A.PROVIDERS[pr].items() if k != "key_env"} for pr in args.providers},
               "tasks": [{k: t[k] for k in ("task_id", "category", "prompt")} for t in tasks],
               "system_prompt": A.SYSTEM_PROMPT}, run_dir / "config.json")
    done = done_keys(run_dir)
    log(f"Run folder: {run_dir}\nTasks: {len(tasks)} x {args.trials} trials per model; already done: {len(done)}", run_dir)
    with ThreadPoolExecutor(max_workers=len(args.providers)) as ex:
        futs = [ex.submit(run_provider, pr, tasks, args.trials, run_dir, done) for pr in args.providers]
        for f in futs:
            f.result()
    summarise(run_dir, tasks, args.trials, args.providers)
    log("Done.", run_dir)


def summarise(run_dir, tasks, trials, providers):
    df = pd.read_csv(run_dir / "runs.csv")
    log("\nSummary (whole run folder):", run_dir)
    for pr in providers:
        d = df[df.provider == pr]
        ok_rows = d[d.error.isna()] if "error" in d else d
        left = len(tasks) * trials - len(ok_rows)
        log(f"  {pr:7s} finished {len(ok_rows)}/{len(tasks) * trials}  success {int(ok_rows.success.sum())}  "
            f"API waits {int(d.api_retries.sum())}" + (f"  -> {left} left: run again with RESUME = True" if left else ""), run_dir)


if __name__ == "__main__":
    main()

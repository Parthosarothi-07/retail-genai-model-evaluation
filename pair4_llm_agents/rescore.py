"""Re-checks finished episodes with the current task checkers, without calling any model.

Each saved trajectory is replayed into a fresh copy of the (deterministic) shop, so drafts and
final answers are rebuilt exactly, then the task's checker is applied again. Used after fixing a
checker (e.g. tied cheapest products, comparison answers that list both IDs).

Run:  python -m pair4_llm_agents.rescore [run_folder]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from common.utils import latest_run_dir
from .agent import PID
from .shop_env import new_env
from .tasks import HARD_TASKS, TASKS

TASK = {t["task_id"]: t for t in TASKS + HARD_TASKS}


def replay(ep: dict):
    env = new_env()
    for step in ep["trajectory"]:
        if step["tool"].startswith("("):          # malformed call: nothing reached the shop
            continue
        try:
            args = json.loads(step["args"] or "{}")
        except Exception:
            continue
        if isinstance(args, dict):
            env.call(step["tool"], args)
    if env.final is None and ep.get("final_answer") is not None:   # plain-text answer (no final_answer tool)
        env.final = {"answer": ep["final_answer"], "product_ids": ep.get("final_ids") or [], "no_final_answer_tool": True}
    return env


def rescore(run: Path, verbose=True) -> int:
    run = Path(run)
    rows = [json.loads(l) for l in open(run / "runs.jsonl", encoding="utf-8") if l.strip()]
    changed = 0
    for row in rows:
        if row.get("error"):
            continue
        tp = run / "trajectories" / f"{row['provider']}_{row['task_id']}_t{row['trial']}.json"
        ep = json.load(open(tp, encoding="utf-8"))
        env = replay(ep)
        task = TASK[row["task_id"]]
        ok, note = (False, "no final answer") if env.final is None else task["check"](env, env.final)
        if env.final is not None:   # same hallucination rule as agent.py
            mentioned = set(PID.findall(env.final["answer"])) | set(env.final["product_ids"])
            hall = sorted(mentioned - env.seen_ids - set(PID.findall(task["prompt"])))
            if hall != list(row.get("hallucinated_ids") or []):
                if verbose:
                    print(f"  {row['provider']} {row['task_id']} trial {row['trial']}: hallucinated IDs "
                          f"{row.get('hallucinated_ids')} -> {hall}")
                row["hallucinated_ids"], row["n_hallucinated_ids"] = hall, len(hall)
                ep["hallucinated_ids"], ep["n_hallucinated_ids"] = hall, len(hall)
                json.dump(ep, open(tp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        if bool(ok) != row["success"] or note != row["check_note"]:
            if bool(ok) != row["success"] and verbose:
                print(f"  {row['provider']} {row['task_id']} trial {row['trial']}: {row['success']} -> {bool(ok)} ({note})")
            changed += bool(ok) != row["success"]
            row["success"], row["check_note"] = bool(ok), note
            ep["success"], ep["check_note"] = bool(ok), note
            json.dump(ep, open(tp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    with open(run / "runs.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    df = pd.DataFrame(rows).drop_duplicates(["provider", "task_id", "trial"], keep="last")   # same rule as the runner
    df.to_csv(run / "runs.csv", index=False)
    if verbose:
        print(f"Re-checked {len(rows)} episodes in {run.name}: {changed} changed result")
    return changed


if __name__ == "__main__":
    rescore(Path(sys.argv[1]) if len(sys.argv) > 1 else latest_run_dir("pair4_llm_agents"))

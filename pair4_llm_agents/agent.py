"""One shared tool-calling agent loop for both systems (Week 8: LM agent =
policy pi(a|s) implemented by an LLM, with chain-of-thought prompting,
scaffolding and a tool-calling interface).

System A - Google Gemini (proprietary), via Google's OpenAI-compatible endpoint
System B - Alibaba Qwen (open-weight), served by Groq's OpenAI-compatible endpoint

Both run through the same scaffold, system prompt, tools, temperature, step
limit and tasks, so differences come from the model (the policy), not the code.
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid

from .shop_env import SYSTEM_PROMPT, TOOLS, new_env, to_json

PROVIDERS = {
    "gemini": {
        "label": "Gemini (proprietary)",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY", "model_env": "GEMINI_MODEL", "default_model": "gemini-3.5-flash-lite",
        "min_interval_s": 6.5,   # free tier: 10 requests/minute, 500/day for Flash-Lite
    },
    "groq": {
        "label": "Qwen on Groq (open-weight)",
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY", "model_env": "GROQ_MODEL", "default_model": "qwen/qwen3.8-27b",
        "min_interval_s": 2.5,
        "max_tokens": 1000,   # Groq free tier rejects requests that ask for more output than 1000 tokens/min;
                              # replies are far shorter (max 566 tokens in a whole episode), so this never cuts one off
    },
}
MAX_STEPS = 10
TEMPERATURE = 0.2
PID = re.compile(r"\bP\d{3}\b")


def model_name(provider: str) -> str:
    cfg = PROVIDERS[provider]
    return os.environ.get(cfg["model_env"]) or cfg["default_model"]


def make_client(provider: str):
    from openai import OpenAI
    cfg = PROVIDERS[provider]
    key = os.environ.get(cfg["key_env"])
    if not key:
        raise RuntimeError(f"{cfg['key_env']} is not set (put it in the .env file in the repo root)")
    return OpenAI(api_key=key, base_url=cfg["base_url"], max_retries=0, timeout=90)


class RateLimiter:
    def __init__(self, min_interval: float):
        self.min_interval, self.last = min_interval, 0.0

    def wait(self):
        dt = time.time() - self.last
        if dt < self.min_interval:
            time.sleep(self.min_interval - dt)
        self.last = time.time()


def _err_text(e) -> str:
    body = getattr(e, "body", None)
    return f"{type(e).__name__}: {str(e)[:300]}" + (f" | {json.dumps(body)[:300]}" if body else "")


def _is_bad_tool_json(e) -> bool:
    """Groq returns HTTP 400 when the model writes a tool call it cannot parse (invalid JSON) or that breaks the
    tool's schema (e.g. a category not in the list, a missing required field). Gemini passes such calls through
    to the shop instead, so for a fair comparison both count as an invalid tool call and the agent may retry."""
    t = _err_text(e).lower()
    return getattr(e, "status_code", None) == 400 and any(
        h in t for h in ["failed to parse", "output_parse_failed", "tool call validation failed"])


def _chat(client, model, messages, limiter, log, max_tries=6, extra=None):
    """One model call with back-off on rate limits / server errors."""
    delay = 10
    for attempt in range(1, max_tries + 1):
        limiter.wait()
        t0 = time.perf_counter()
        try:
            r = client.chat.completions.create(model=model, messages=messages, tools=TOOLS,
                                               tool_choice="auto", temperature=TEMPERATURE, **(extra or {}))
            return r, time.perf_counter() - t0, attempt - 1
        except Exception as e:  # rate limit, overload, network
            status = getattr(e, "status_code", None)
            retryable = status in (429, 500, 502, 503, 504) or status is None
            if not retryable or attempt == max_tries:
                raise
            log(f"      API error ({status}): retry {attempt}/{max_tries - 1} in {delay}s")
            time.sleep(delay)
            delay = min(delay * 2, 120)


def run_episode(client, provider: str, task: dict, limiter: RateLimiter, log=print) -> dict:
    env = new_env()
    model = model_name(provider)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task["prompt"]}]
    steps, tool_calls, bad_args, retries = 0, [], 0, 0
    latency, p_tok, c_tok, nudged, error = 0.0, 0, 0, False, None
    t_start = time.perf_counter()
    while steps < MAX_STEPS and env.final is None:
        steps += 1
        try:
            r, dt, rt = _chat(client, model, messages, limiter, log,
                              extra={k: PROVIDERS[provider][k] for k in ["max_tokens"] if k in PROVIDERS[provider]})
        except Exception as e:
            if _is_bad_tool_json(e):  # malformed tool call: count it as an invalid call and let the agent retry
                bad_args += 1
                tool_calls.append({"step": steps, "tool": "(malformed call)", "args": "", "result": _err_text(e)[:500]})
                messages.append({"role": "user", "content": "Your last tool call was invalid (bad JSON or arguments that do not match the tool's schema). Please try again."})
                continue
            error = _err_text(e)
            break
        latency += dt
        retries += rt
        if r.usage:
            p_tok += r.usage.prompt_tokens or 0
            c_tok += r.usage.completion_tokens or 0
        msg = r.choices[0].message
        calls = msg.tool_calls or []
        if not calls:
            messages.append({"role": "assistant", "content": msg.content or ""})
            if nudged:  # answered in plain text twice: accept text as the answer (format failure)
                env.final = {"answer": msg.content or "", "product_ids": sorted(set(PID.findall(msg.content or ""))),
                             "no_final_answer_tool": True}
                break
            nudged = True
            messages.append({"role": "user", "content": "You have not called a tool. Continue the task, and finish by calling the final_answer tool with your answer and the product IDs."})
            continue
        sent_calls = []
        for tc in calls:
            d = tc.model_dump(exclude_none=True)   # keeps provider extras, e.g. Gemini's thought signature
            d.pop("index", None)
            d["id"] = tc.id or f"call_{uuid.uuid4().hex[:8]}"
            d["type"] = "function"
            d["function"] = {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}
            sent_calls.append(d)
        messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": sent_calls})
        for tc, sent in zip(calls, messages[-1]["tool_calls"]):
            try:
                args = json.loads(tc.function.arguments or "{}")
                if not isinstance(args, dict):
                    raise ValueError("arguments are not an object")
            except Exception as e:
                bad_args += 1
                result = {"error": f"could not parse arguments: {e}"}
            else:
                result = env.call(tc.function.name, args)
            tool_calls.append({"step": steps, "tool": tc.function.name, "args": tc.function.arguments,
                               "result": to_json(result)[:2000]})
            messages.append({"role": "tool", "tool_call_id": sent["id"], "content": to_json(result)})

    final = env.final
    success, note = (False, "no final answer")
    if final is not None:
        success, note = task["check"](env, final)
    mentioned = set(PID.findall(final["answer"])) | set(final["product_ids"]) if final else set()
    # an ID counts as invented only if the agent never saw it in a tool result AND the user did not give it
    hallucinated = sorted(mentioned - env.seen_ids - set(PID.findall(task["prompt"])))
    return {
        "provider": provider, "model": model, "task_id": task["task_id"], "category": task["category"],
        "success": bool(success), "check_note": note, "steps": steps, "n_tool_calls": len(tool_calls),
        "invalid_tool_calls": env.tool_errors + bad_args, "hallucinated_ids": hallucinated,
        "n_hallucinated_ids": len(hallucinated), "used_final_answer_tool": bool(final) and not final.get("no_final_answer_tool"),
        "drafts": len(env.drafts), "accepted_drafts": sum(d["verdict"] == "accepted" for d in env.drafts),
        "rejected_drafts": sum(d["verdict"] == "rejected" for d in env.drafts),
        "model_latency_s": latency, "wall_time_s": time.perf_counter() - t_start, "api_retries": retries,
        "prompt_tokens": p_tok, "completion_tokens": c_tok, "error": error,
        "final_answer": final["answer"] if final else None, "final_ids": final["product_ids"] if final else None,
        "trajectory": tool_calls,
    }

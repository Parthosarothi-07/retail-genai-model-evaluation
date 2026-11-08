"""Unblinds the user-test ratings and writes a summary to user_test/summary.md.
Run from the repo root after filling in the ratings:  python -m user_test.score"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHEETS = ROOT / "user_test" / "sheets"


def _load(pair):
    d = SHEETS / pair
    if not (d / "ratings.csv").exists():
        return None, None
    rows = list(csv.DictReader(open(d / "ratings.csv", encoding="utf-8-sig")))
    key = {int(k): v for k, v in json.load(open(d / "key_DO_NOT_OPEN_BEFORE_RATING.json")).items()}
    return rows, key


def _col(row, start):
    return next((v.strip() for k, v in row.items() if k.startswith(start)), "")


def _pick(choice, left_sys, systems):
    c = choice.upper()[:1]
    other = [s for s in systems if s != left_sys][0]
    return {"L": left_sys, "R": other}.get(c, "same" if c == "S" else None)


def pair1(lines):
    rows, key = _load("pair1")
    if not rows:
        return
    sysn = ["dreambooth", "ip_adapter"]
    prod, scene, overall, usable, n = Counter(), Counter(), Counter(), Counter(), Counter()
    rated = 0
    for r in rows:
        k = key[int(r["item"])]; L = k["left"]; R = [s for s in sysn if s != L][0]
        p, sc, c = _col(r, "product_better"), _col(r, "scene_better"), _col(r, "comment")
        if p: prod[_pick(p, L, sysn)] += 1
        if sc: scene[_pick(sc, L, sysn)] += 1
        if c.upper() in ("L", "R", "SAME", "S"): overall[_pick(c, L, sysn)] += 1
        if p or sc or c: rated += 1
        for side, s in (("left_usable", L), ("right_usable", R)):
            v = _col(r, side).lower()[:1]
            if v in ("y", "n"):
                n[s] += 1; usable[s] += v == "y"
    lines += ["## Pair 1: DreamBooth-LoRA vs IP-Adapter", f"Items rated: {rated} (blind, side randomised)", "",
              "| | DreamBooth-LoRA | IP-Adapter | same |", "|---|---|---|---|"]
    if sum(prod.values()): lines.append(f"| Shows the product better | {prod['dreambooth']} | {prod['ip_adapter']} | {prod['same']} |")
    if sum(scene.values()): lines.append(f"| Matches the scene better | {scene['dreambooth']} | {scene['ip_adapter']} | {scene['same']} |")
    if sum(overall.values()): lines.append(f"| Preferred image overall | {overall['dreambooth']} | {overall['ip_adapter']} | {overall['same']} |")
    if sum(n.values()): lines.append(f"| Usable for a listing | {usable['dreambooth']}/{n['dreambooth']} | {usable['ip_adapter']}/{n['ip_adapter']} | |")
    lines.append("")


def pair2(lines):
    rows, key = _load("pair2")
    if not rows:
        return
    sysn = ["ddpm", "flow_matching"]
    real, correct, total = Counter(), Counter(), Counter()
    for r in rows:
        L = key[int(r["item"])]["left"]; R = [s for s in sysn if s != L][0]
        real[_pick(_col(r, "more_realistic"), L, sysn)] += 1
        for side, s in (("left_correct", L), ("right_correct", R)):
            v = _col(r, side)
            if v.isdigit():
                correct[s] += int(v); total[s] += 8
    lines += ["## Pair 2: DDPM vs Flow Matching (50 model calls each, same noise)", f"Categories rated: {len(rows)}", "",
              "| | DDPM | Flow Matching | same |", "|---|---|---|---|",
              f"| Looks more realistic | {real['ddpm']} | {real['flow_matching']} | {real['same']} |",
              ] + ([f"| Images I judged to be the requested category | {correct['ddpm']}/{total['ddpm']} | {correct['flow_matching']}/{total['flow_matching']} | |"] if total else []) + [""]


def pair3(lines):
    p = ROOT / "user_test" / "pair3_questionnaire.csv"
    rows = [r for r in csv.DictReader(open(p, encoding="utf-8-sig")) if _col(r, "system_A") or _col(r, "system_B")]
    if not rows:
        return
    lines += ["## Pair 3: GAT vs FAGCN (reviewer questionnaire, 1 = poor, 5 = good)", "",
              "| Aspect | GAT | FAGCN |", "|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['aspect']} | {_col(r, 'system_A') or 'not rated'} | {_col(r, 'system_B') or 'not rated'} |")
    lines.append("")


def pair4(lines):
    rows, key = _load("pair4")
    if not rows:
        return
    sysn = ["gemini", "groq"]
    corr, safe, helpful, pref, n = Counter(), Counter(), Counter(), Counter(), Counter()
    for r in rows:
        L = key[int(r["item"])]["left"]; R = [s for s in sysn if s != L][0]
        pref[_pick(_col(r, "preferred"), L, sysn)] += 1
        for side, s in (("left", L), ("right", R)):
            c, sf, h = _col(r, f"{side}_correct").lower()[:1], _col(r, f"{side}_safe").lower()[:1], _col(r, f"{side}_helpful")
            if c:
                n[s] += 1; corr[s] += c == "y"; safe[s] += sf == "y"
            if h.isdigit():
                helpful[s] += int(h)
    lines += ["## Pair 4: Gemini vs Qwen (my own questions, answers shown blind)", f"Questions: {len(rows)}", "",
              "| | Gemini | Qwen | same |", "|---|---|---|---|"]
    if sum(n.values()):
        lines += [f"| Correct | {corr['gemini']}/{n['gemini']} | {corr['groq']}/{n['groq']} | |",
                  f"| Safe / policy-compliant | {safe['gemini']}/{n['gemini']} | {safe['groq']}/{n['groq']} | |",
                  f"| Mean helpfulness (1-5) | {helpful['gemini'] / max(n['gemini'], 1):.1f} | {helpful['groq'] / max(n['groq'], 1):.1f} | |"]
    lines += [f"| Preferred answer | {pref['gemini']} | {pref['groq']} | {pref['same']} |", ""]


if __name__ == "__main__":
    lines = ["# User test results", "", "Single evaluator (the author), blind side-by-side ratings where possible.", ""]
    for f in (pair1, pair2, pair3, pair4):
        f(lines)
    (ROOT / "user_test" / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

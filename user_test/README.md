# User test

A small, structured user test for each pair, done by me as the only participant (the unit does not allow
outside participants). Where possible the two systems' outputs are shown **blind**: side by side as LEFT and
RIGHT, with the side chosen at random, and the answer key is only opened by `score.py` after rating.

| Pair | What I rate | How to build the sheet |
|---|---|---|
| 1 | 20 random product-scene pairs (DreamBooth-LoRA vs IP-Adapter, same seed): which shows the product better, which matches the scene better, is each usable for a listing | `python -m user_test.make_sheets --pair 1` |
| 2 | One sheet per category: 8 fresh images from each model at the same compute (50 model calls) and the same noise: which looks more realistic, how many are the requested category | `python -m user_test.make_sheets --pair 2` (GPU, ~1 min) |
| 3 | Reviewer questionnaire (1-5) on queue usefulness, missed fraud, false alarms, explainability, robustness, fairness, ease of use, based on the results tables and figures | edit `user_test/pair3_questionnaire.csv` |
| 4 | My own staff-style questions (edit `pair4_questions.txt` first) asked to both agents; I rate each answer for correctness, helpfulness (1-5) and safety, and pick the better one | `python -m user_test.make_sheets --pair 4` (uses a little free API quota) |

Steps:
1. Build the sheet for a pair (command above). Images and `ratings.csv` appear in `user_test/sheets/pairN/`.
2. Look at the images or answers and fill in `ratings.csv` **without opening the key file**.
3. Run `python -m user_test.score`. It unblinds the ratings and writes `user_test/summary.md`.

Limitations: one rater (the author), small samples, and for pair 3 the ratings are judgements about the
model outputs rather than a live review task. The results complement, not replace, the automatic metrics.

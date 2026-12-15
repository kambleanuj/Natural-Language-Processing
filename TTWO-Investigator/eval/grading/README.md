# Two checks for Anuj (about 2-3 hours in total)

## 1. Relation extraction: `eval/drafts/a_relations_review.csv` (50 rows, about 20 minutes)
Each row is one relation the system pulled out of a sentence (`evidence`). Fill in:
- `correct`: `y` = every part right (subject, metric, value, kind, period); `p` = partly right (write the wrong part
  in `correction`); `n` = wrong.
- `status`: write `checked`.
Kinds: `level` = the reported amount, `prior` = last year's comparison, `change_up` / `change_down` = a % increase /
decrease, `share` = "accounted for X%", `guidance` = a forecast. Full guide: `eval/drafts/README_a_relations_review.md`.

## 2. Answer grading: `eval/grading/grade_answers.csv` (157 rows, about 2 hours)
Each row: a test question, its checked reference answer, and ONE system's answer. You do not see which system wrote
it (on purpose, so no system gets favoured). Answers that declined were scored automatically and are not in the sheet.
In `grade (y / p / n)` write:
- `y` = correct: the key fact(s) of the reference are there and nothing important is wrong;
- `p` = partly: some key facts right, but one is missing or one extra statement is wrong;
- `n` = wrong: the main fact is wrong, or it answers a different question.
Judge only against the reference answer; extra true details are fine. If unsure, write a short note.
Do NOT open `grading_key.json` before you are done (it says which system wrote what).

Afterwards: `python eval/build/score_grading.py` turns your grades into per-system accuracy with confidence intervals.

## 3. Contradiction pairs: `eval/grading/check_contradiction_pairs.csv` (21 rows, about 15 minutes)
Natural statement pairs from the checked evaluation questions; the label was drafted by Claude. Leave
`your_label` empty if you agree, otherwise write the right one:
`contradiction` (same thing, same period, same kind of source, values disagree), `different_period`
(different time, or a later statement updating an earlier plan), `different_entity` (company figure vs outside
estimate), `different_scope` (different subject or measure), `terminology` (different metric names or bases,
e.g. Net Bookings vs revenue), `consistent` (they agree).

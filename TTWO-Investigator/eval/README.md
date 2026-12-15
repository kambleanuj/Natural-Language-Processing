# Evaluation set

- `build/draft_queries.py`: the questions, draft answers and verbatim evidence quotes (written by Claude).
- `build/verify_queries.py`: checks every quote against the frozen snapshot, maps it to chunk ids,
  assigns the fixed dev/test split (19 dev / 50 test, stratified by type, seed 20261211) and writes
  `drafts/queries_draft.jsonl`. Run: `python eval/build/verify_queries.py`.
- `drafts/queries_review.md` (read) + `drafts/queries_review.csv` (Anuj fills in verdicts).

Rules (CLAUDE.md): only questions Anuj has checked become gold (`status: checked`); **test** questions
are never used for training or tuning; **dev** questions may be used to tune router weights and
thresholds. The reference evidence is tied to snapshot `f8bea7c6d220`; a new snapshot needs re-verification.

## Retrieval evaluation
`python experiments/b_retrieval_eval.py --split dev --allow-draft` (pipeline check, labelled DRAFT) /
`--split test` (only after all queries are checked). Metrics: Hit@k, Recall@k, MRR, nDCG@k,
EvidenceCoverage@k (share of evidence items retrieved), with bootstrap 95% CIs and paired comparisons.
A long quote (8+ words) that appears verbatim in another document (e.g. IR copy of an SEC release)
counts as the same evidence.

## Check status (2026-12-12)
Anuj checked all 69 questions (50 test, 19 dev) against their verbatim source quotes, using
`drafts/queries_check_simple.csv` (question, answer and quote side by side). All 69 verdicts were OK;
his returned sheet is `drafts/queries_check_anuj_2026-12-12.csv`. `drafts/queries_draft.jsonl` now has
`status: checked` (file name kept so all scripts still work); the pre-check version is
`drafts/queries_draft_before_check.jsonl`. `verify_queries.py` now refuses to overwrite checked queries.
Not checked by Anuj: the `intent` column and "other acceptable sources".

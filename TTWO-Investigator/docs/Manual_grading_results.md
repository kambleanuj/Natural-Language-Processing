# Manual answer grading on the 50 test questions (2026-12-14)

Grader: Anuj, blind to the system (answers shuffled, system names hidden; key in `eval/grading/grading_key.json`).
Sheets: `eval/grading/grade_answers_returned_2026-12-14.csv` (157 rows) + `grade_answers_part2_returned_2026-12-14.csv`
(18 rows; added after Claude found that the first sheet used strict-mode TriGate answers instead of the balanced
pipeline). Declines and answers to the 5 unanswerable questions were scored automatically.
Script: `eval/build/score_grading.py`; results `experiments/results/h_manual_grading_test.json`.
Score over the 45 answerable questions: y = 1, p = 0.5, n or decline = 0. 95% bootstrap CIs (seed 0).

| system | score (CI) | fully correct | answered | of answered: y / p / n | unanswerable declined |
|---|---|---|---|---|---|
| pipeline, TriGate balanced, 12B | **0.60** (0.47-0.72) | 22/45 | 34/45 | 22 / 10 / 2 | **5/5** |
| agent, warm start, 12B (app default) | 0.56 (0.42-0.69) | 21/45 | 32/45 | 21 / 8 / 3 | **5/5** |
| old full system (old verifier), 12B | **0.67** (0.54-0.78) | 25/45 | 37/45 | 25 / 10 / 2 | 2/5 |
| pipeline, TriGate balanced, 4B | 0.43 (0.31-0.56) | 14/45 | 28/45 | 14 / 11 / 3 | 4/5 |
| agent, warm start, 4B | 0.46 (0.33-0.58) | 15/45 | 30/45 | 15 / 11 / 4 | 4/5 |
| old full system, 4B | 0.39 (0.27-0.52) | 13/45 | 24/45 | 13 / 9 / 2 | 4/5 |
| basic RAG (dense top-6), 4B | 0.47 (0.34-0.59) | 14/45 | 35/45 | 14 / 14 / **7** | 4/5 |

Paired differences (same 45 questions):
- 12B vs 4B, pipeline: **+0.17 (CI +0.07..+0.28)**, 12 wins / 2 losses: the model size is the clearest effect.
- pipeline 12B vs agent 12B: +0.04 (CI -0.04..+0.13): no reliable difference (same as the automatic metrics).
- pipeline 4B vs basic RAG 4B: -0.03 (CI -0.19..+0.12): no reliable difference in score, but basic RAG shows
  **7 wrong answers** of 35 vs 3 of 28, and the pipeline answers 7 fewer questions: verification trades coverage
  for fewer wrong answers.
- pipeline 12B vs old full system 12B: -0.07 (CI -0.20..+0.07): no reliable difference; the old system answered
  more but declined only 2/5 unanswerable questions (TriGate: 5/5).

Agreement with the automatic proxy: the ranking matches number recall (12B > 4B; pipeline ~ agent; basic RAG
competitive on 4B). Limits: one grader; 45 questions, so differences below ~0.1 are not reliable.

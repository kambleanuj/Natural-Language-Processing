# "Newest source wins" fix (2026-12-14)

## Why
Laptop demo, question "when was gta 6 released" (a demo question, not one of the 69 evaluation items).
The 12B agent answered "May 26, 2026" with TriGate P(correct) 0.82. Correct: November 19, 2026 (about 40
passages in the snapshot say so; a Nov 20, 2026 article reports day-one sales). Reproduced on the Mac mini.

Cause, step by step:
1. The question names no period, so retrieval applies no time filter. Its top 6: four May 2025 news
   passages ("now coming May 26, 2026"), one Nov 2025 passage that does not mention the date, one Nov 2026
   passage (day-one sales). The first passage with "November 19, 2026" was at rank 8.
2. The writer copied the majority date.
3. TriGate accepted: every claim IS stated in the passage it cites. It checks support, not whether a
   newer document replaced the statement ("supported but superseded").

## What changed
- `src/ttwo/retrieval/search.py`: for questions with no period (TimeConstraint empty), the top 20 fused
  candidates are re-fused by weighted RRF with the same candidates ordered newest first
  (`recency_fuse`, weight `RECENCY_WEIGHT`). Relevance still decides which passages compete.
- `src/ttwo/generation/answer.py`: for questions with no period, "latest" or "over time" questions, the
  prompt lists the passage dates newest first and says a newer statement replaces an older one (timeline
  questions: describe the change in date order). Passages are not renumbered. Questions naming a period
  get no note.
- Switch off both with `TTWO_NO_RECENCY=1` (ablation). `experiments/agent_eval.py` names runs with the fix
  `..._recency`. Tests: `tests/test_recency.py` (6); full suite 152 passed.

## Weight chosen on dev retrieval (router "auto", 18 answerable dev questions)
| recency weight | Hit@5 | MRR | EvidenceCov@10 |
|---|---|---|---|
| 0 (before) | 0.722 | 0.392 | 0.736 |
| **0.25 (chosen)** | 0.722 | **0.411** | 0.736 |
| 0.5 | 0.722 | 0.357 | 0.736 |
| 1.0 | 0.722 | 0.323 | 0.736 |

0.25: two dev questions up (Q021, Q050), none down. 0.5 lowers two (Q017 address, Q040 GTA V vs VI
comparison): too much recency pushes out older documents that hold the answer. Files:
`experiments/results/b_retrieval_dev_w200_rec{0,0.25,0.5,1}.json`.
With 0.25 the GTA demo question gets a "November 19, 2026" passage into the top 6, and the 12B agent
answers "GTA 6 was released on November 19, 2026" (after one retry, P(correct) 0.67).

## Dev answers, live pipeline with TriGate balanced (19 dev questions; code frozen before the run,
`experiments/frozen/recency_dev_20261214.sha256`)
| | number recall | all numbers right | term recall | answerable shown | unanswerable declined |
|---|---|---|---|---|---|
| 12B before | 0.525 | 0.353 | 0.436 | 13/18 | 1/1 |
| **12B with fix** | **0.635** | **0.438** | 0.474 | 14/18 | 1/1 |
| 4B before | 0.431 | 0.294 | 0.314 | 12/18 | 1/1 |
| 4B with fix | 0.411 | 0.188 | 0.350 | 13/18 | 1/1 |

Only questions without a period changed (Q026, Q033, Q040, Q050, Q064): the fix is isolated as designed.
- 12B: Q033 number recall 0 -> 1, Q040 0.5 -> 0.75, Q050 declined -> answered, Q026 terms up; Q064 terms
  slightly down.
- 4B: Q040 and Q050 now answered, Q064 better; but Q033 now declined (was correct), and Q026 (timeline) is
  worse: it lost the November 19 date.
- Reading: helps 12B on dev, mixed for 4B. 19 questions, 5 changed: suggestive, not significant. The
  weight was chosen on the same dev questions, so the 12B gain is optimistic.
- The test-set numbers in `docs/Final_test_results.md` were made BEFORE this fix and are unchanged.
  A test run of the fix would be a further look at the test set (Anuj's decision; to be disclosed).

## Limits
- "No period in the question" is detected by regex (`parse_query_time`); a question that names its period
  in an unusual way gets the recency push although it should not.
- TriGate still has no "superseded" feature; the fix works only by getting newer passages to the writer.

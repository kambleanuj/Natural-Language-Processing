# Investigator agent: results (2026-12-13)

Code: `src/ttwo/agent/` (agent.py = LangGraph loop, tools.py = tools, ask.py = CLI). Tests: `tests/test_agent_offline.py` (11).
Evaluation: `experiments/agent_eval.py` → `experiments/results/agent_{dev,test}_<llm>.json`; runs `data/train/agent/` (not published).
Pipeline numbers are replayed from `trigate_test.py` (same questions, same LLM, same gate in balanced mode).

## 1. What it is

A ReAct-style agent built as a LangGraph state graph: `plan → act → plan → ... → write_and_check → (plan again | finish)`.
- **plan:** the LLM writes a thought and picks the next action as JSON. Constrained decoding against a JSON schema means
  even a 4B model always returns a valid action.
- **tools (our own components):**
  - `search` with the router or one retriever: BM25 (from scratch), dense, LSA, structured relations, hybrid;
  - `investigate` (rule-based decomposition, section D);
  - `read`;
  - `calculate`: safe arithmetic, and it refuses numbers that are not in the found evidence;
  - `compare`: rule-based contradiction typing, section E.
- **write_and_check:** a separate grounded writer (cite-every-sentence prompt) writes the answer from the passages the
  planner selected. TriGate scores it. If it is rejected, TriGate's reasons ("number from the wrong table column",
  "claim X not supported") go back to the planner, which may investigate further and answer once more.
- **Budgets:** 6 tool steps and 2 answers per question.

The LLM decides which tools to use, with which queries, and when it has enough evidence. Facts come only from
retrieved passages.

Live examples (12B, 2026-12-13):
- **"Which company owns the studio that develops Borderlands, and who is that company's CEO?"** It used structured
  search (Take-Two owns Gearbox), then a CEO search that returned boilerplate, so it rephrased and found Strauss Zelnick.
  Accepted at 0.80.
- **"Net bookings in FY2031?"** It declined at once because the period is in the future.

## 2. Development history (dev only)

| version | change | dev 12B number recall | answerable shown | mean recall among shown |
|---|---|---|---|---|
| v1 | first version | 0.474 | 13/18 | 0.69 |
| v2 | fixes from reading dev failures, see below | 0.604 | 14/18 | 0.81 |
| pipeline (TriGate balanced) | — | 0.525 | 13/18 | 0.74 |

v2 fixes:
1. `calculate` refuses numbers not found in the evidence (v1 invented "480 − 460" for Q041).
2. A rejected answer must be followed by new work (Q069 answered twice from the same passages).
3. Prompt: change words **and** strategy after a failed search (Q049 searched dense three times).

The code was then frozen (`experiments/frozen/agent_freeze_20261213T1210.sha256`).

**Bug found during the test run, fixed and disclosed:** in some test questions, the forced answer at the end of the
budget was refused by fix 2 ("no new work"), forced again, refused again, and so on, until LangGraph's recursion
limit stopped the program. This happened for 12B and 4B after 19 of 50 questions.
- Fix: a used-up budget always ends the question, without an answer if none was accepted. Regression test added.
- Only `agent.py` changed (`experiments/frozen/*_loopfix.sha256`).
- The 19 saved answers per model were kept. The fix only affects questions that would have crashed, plus the label
  of one decline path, which counts the same in scoring.
- The remaining 31 questions per model ran with the fixed code.

## 3. Results on the checked questions

**Disclosure:** the test set had been seen before (first evaluation, TriGate second look). Agent settings were chosen on
dev only. Automatic proxies; in "number recall" a decline counts as 0.

### Test, 50 questions (45 answerable, 5 unanswerable)

| system | LLM | number recall | all numbers right | false abstention | unanswerables declined | answerable shown | mean recall among shown | median s |
|---|---|---|---|---|---|---|---|---|
| **agent** | 12B | 0.367 | 0.268 | 0.467 | **5/5** | 24/45 | **0.753** | 47.8 |
| pipeline, TriGate balanced | 12B | **0.532** | **0.410** | 0.244 | **5/5** | 34/45 | 0.740 | 16.3 |
| pipeline, old verifier + fix | 12B | 0.531 | 0.439 | 0.289 | 4/5 | 32/45 | 0.777 | 16.7 |
| draft, no checking | 12B | 0.612 | 0.500 | 0.133 | 4/5 | 39/45 | 0.720 | 6.9 |
| **agent** | 4B | 0.200 | 0.125 | 0.556 | **5/5** | 20/45 | 0.533 | 13.9 |
| pipeline, TriGate balanced | 4B | **0.326** | **0.200** | 0.378 | 4/5 | 28/45 | 0.567 | 4.9 |

### Dev, 19 questions (18 answerable, 1 unanswerable)

| system | LLM | number recall | answerable shown | mean recall among shown | median s |
|---|---|---|---|---|---|
| agent v2 | 12B | **0.604** | 14/18 | **0.806** | 50.1 |
| pipeline, TriGate balanced | 12B | 0.525 | 13/18 | 0.743 | 22.2 |
| agent | 4B | 0.436 | 11/18 | **0.742** | 18.7 |
| pipeline, TriGate balanced | 4B | 0.431 | 12/18 | 0.667 | 5.2 |

### Warm start, dev only (added 2026-12-13, Anuj's request)
Rule fixed before the run (`experiments/frozen/agent_freeze_20261213T1424_warm.sha256`): the pipeline's first stage runs
first; TriGate accept -> that answer; TriGate abstain -> decline; TriGate retry -> the planner takes over with the
pipeline's passages and TriGate's reasons, and may answer once more (TriGate stage 2). Not tuned after the run.
Files: `experiments/results/agent_dev_<llm>_warm.json`, logs `experiments/logs/agent_dev_<llm>_warm.log`.

| system | LLM | number recall | answerable shown | mean recall among shown | unanswerable declined | median s |
|---|---|---|---|---|---|---|
| **agent, warm start** | 12B | **0.678** | **15/18** | **0.847** | 1/1 | 22.5 |
| agent, cold start (v2) | 12B | 0.604 | 14/18 | 0.806 | 1/1 | 50.1 |
| pipeline, TriGate balanced | 12B | 0.525 | 13/18 | 0.743 | 1/1 | 22.2 |
| agent, warm start | 4B | 0.344 | 11/18 | 0.646 | 1/1 | 9.4 |
| agent, cold start | 4B | 0.436 | 11/18 | 0.742 | 1/1 | 18.7 |
| pipeline, TriGate balanced | 4B | **0.431** | 12/18 | 0.667 | 1/1 | 5.2 |

Reading: for 12B the warm start is the best checked policy on dev and as fast as the pipeline (the planner works only on
the questions TriGate sent back). For 4B it is worse than both: the 4B planner's extra steps after a rejection rarely
produce an accepted answer. 19 questions is small (the cold-start dev gain did not transfer to test), so this is a
hypothesis. ### Warm start on test (run once, 2026-12-13, Anuj's decision; a FURTHER look at the test set)
Same frozen rule (`experiments/frozen/agent_freeze_20261213T1454_warm_test.sha256`; it differs from the dev freeze only by
optional app callbacks that the evaluation does not use). Files: `experiments/results/agent_test_<llm>_warm.json`.

| system | LLM | number recall | all numbers right | false abstention | unanswerables declined | answerable shown | mean recall among shown | median s |
|---|---|---|---|---|---|---|---|---|
| agent, warm start | 12B | 0.462 | 0.350 | 0.289 | **5/5** | 32/45 | 0.684 | 20.8 |
| agent, cold start | 12B | 0.367 | 0.268 | 0.467 | **5/5** | 24/45 | 0.753 | 47.8 |
| pipeline, TriGate balanced | 12B | **0.532** | **0.410** | 0.244 | **5/5** | 34/45 | 0.740 | 16.3 |
| agent, warm start | 4B | **0.357** | **0.225** | 0.333 | 4/5 | 30/45 | 0.572 | 8.8 |
| agent, cold start | 4B | 0.200 | 0.125 | 0.556 | 5/5 | 20/45 | 0.533 | 13.9 |
| pipeline, TriGate balanced | 4B | 0.326 | 0.200 | 0.378 | 4/5 | 28/45 | 0.567 | 4.9 |

Where the difference comes from (answerable questions, sum of number recall):

| LLM | questions TriGate accepted at stage 1 | agent / pipeline | questions sent back (agent vs fixed 2nd search) | agent / pipeline |
|---|---|---|---|---|
| 12B | 24 | 14.07 / 14.07 (identical) | 21 | **4.40 / 6.67** |
| 4B | 19 | 9.50 / 9.50 (identical) | 26 | **4.80 / 3.53** |

Reading: the warm start fixed the cold agent's main problem (12B: 32/45 answered instead of 24/45, 2× faster). It then
competes with the pipeline only on the questions TriGate sends back. There, the agent is **worse than the fixed second
search for 12B** (it lost 3 questions the pipeline answered correctly: Q009, Q032, Q056) and **better for 4B** (5 extra
answers, two fully correct). This is the opposite of dev (12B better, 4B worse), so on 21-26 questions the difference is
not stable: **no reliable gain from agentic re-investigation over the fixed second search** on this data.



### Bank check: how often does each path win? (added 2026-12-13; bank, NOT the evaluation questions)
Script `experiments/agent_bank_check.py` (frozen, see `experiments/frozen/README.txt`), seed 0, 160 bank questions per
model that TriGate sent back at stage 1: stored fixed second search vs warm-start agent, automatic grading.
Corrected 2026-12-13: "answer removed" items are unanswerable (first summary counted them as answerable; re-scored).

| answerable questions | 4B (n = 91) | 12B (n = 82) |
|---|---|---|
| both right / only fixed / only agent / neither | 9 / 13 / 6 / 63 | 8 / 16 / 4 / 54 |
| fixed second search correct | 0.242 | 0.293 |
| agent correct | 0.165 | 0.146 |
| perfect picker | 0.308 | 0.341 |
| perfect-picker gain over best single path (95% CI) | +0.066 (0.022-0.110) | +0.049 (0.012-0.098) |

Unanswerable declined (fixed / agent): 4B 64+0 both, 5 only agent of 69; 12B 76 both, 2 only agent of 78.
**Reading:** the agent is worse than the fixed second search on this larger sample; a picker between them could add
only ~5-7 points. Most failures are shared and are search misses, which led to PoolRank (`docs/PoolRank_results.md`).

## 4. Honest reading

1. **The dev gain did not transfer to test.** On test the agent answers far fewer questions (12B: 24/45 vs 34/45).
   Its answers are as accurate as the pipeline's (mean recall among shown 0.75 vs 0.74), and it declines all
   5 unanswerable questions. It is about 3× slower.
2. **Where it loses:** 11 test questions were answered by the pipeline and declined by the agent; 1 the other way.
   Many agent drafts score 0.0: the writer says "insufficient evidence" from the passages the agent chose. The
   pipeline's fixed first search (router top-6 + investigator evidence) gives the writer better evidence than the
   agent's separate 5-passage searches. Also, TriGate was calibrated on pipeline drafts, not agent drafts.
3. 19 dev questions are too few to tune an agent: the v1 → v2 improvement was partly noise.
4. **Tool use** (12B, test): search 105, answer 62, read 38, calculate 10, investigate 9, compare 7, decline 9; on average
   3.4 tool steps per question. The planner rarely uses `investigate` and `compare`.

## 5. What would likely help (NOT tested; any test number for it would be a further look at the test set)
- ~~Warm start~~: built and run on dev and test, see section 3.
- Pick-or-Abstain (choose between fixed second search and agent): bank check says the ceiling is +5 to +7 points; not built. PoolRank built instead (`docs/PoolRank_results.md`).
- Calibrate TriGate on agent drafts: an agent run over the bank, about 4–5 h for 12B.
- Give the writer the router's top passages in addition to the agent's selection.

## 6. Limits
Automatic proxy metrics; small dev set; single seed (temperature 0); Mac mini timings only; a bug fix during the test run (disclosed).

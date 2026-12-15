# PoolRank: learned passage picker for the second stage (2026-12-13)

Anuj's request after the bank check: "fix the evidence and the writer". All numbers below are on the automatic
**calibration bank**, never on the 69 evaluation questions. Labels are automatic (silver).

## 1. Diagnosis: search, not writer (`experiments/evidence_diagnosis.py` -> `experiments/results/evidence_diagnosis.json`)
On the sent-back answerable bank questions where both the fixed second search and the agent were wrong:

| | 4B (63) | 12B (54) |
|---|---|---|
| search miss: no prompt had a passage printing the answer | 42 | 42 |
| writer miss: such a passage was in the prompt | 20 | 11 |
| answer not in the corpus | 1 | 1 |

Fixed second search correct when its prompt had the answer passage: 4B 21/46, 12B 24/36; without it: 1/45, 0/46.
"Answer passage" = a chunk printing the gold string (same rule the bank uses to hide answers); approximate, a short
number can also match an unrelated chunk.

## 2. PoolRank (`src/ttwo/retrieval/poolrank.py`, `experiments/poolrank_eval.py`)
Pool = stage-1 passages + top 20 of each retriever (auto, hybrid, BM25, dense, structured). A logistic regression
scores each candidate from 22 readable features (reciprocal rank per retriever, number of lists, in stage 1,
fiscal-period fit, question-word overlap, number density, document type); the top 8 go to the writer.
Trained on the 383 bank questions with a visible gold answer; evaluated out-of-fold (5-fold GroupKFold by bank group).

Share of questions whose 8 passages contain an answer passage (383 questions, 12B stage 1):

| passages | share |
|---|---|
| stage-1 prompt | 0.55 |
| fixed second search (today) | 0.67 |
| BM25 top 8 | 0.62 |
| unlearned RRF of the whole pool (ablation) | 0.60 |
| **PoolRank (out-of-fold)** | **0.88** (vs fixed: +0.21, 95% CI 0.17-0.26) |
| answer anywhere in the pool (ceiling) | 0.92 |

The gain is on the XBRL number questions (285/318 vs 196/318); on the 64 text questions PoolRank ties (51 vs 51).
Largest weights: period of another quarter (-1.19), question-word overlap (+1.12), period unknown (+0.70),
number density (+0.53), period same / column for it (+0.44 / +0.42), BM25 rank (+0.26).

## 3. Does the writer answer better? (`experiments/poolrank_writer.py` -> `experiments/results/poolrank_writer_gemma3*.json`)
Same 160 sent-back questions per LLM as the bank check (seed 0). Second stage redone with PoolRank's 8 passages;
same writer, TriGate (balanced) and automatic grading. Answerable questions use out-of-fold picks; unanswerable ones
use the final model with the same hidden chunks. The PoolRank stage runs without stage-1 computed values (favours
the fixed path).

| | 4B | 12B |
|---|---|---|
| answerable / unanswerable | 91 / 69 | 82 / 78 |
| draft correct: fixed second search | 0.242 | 0.293 |
| draft correct: agent | 0.165 | 0.146 |
| **draft correct: PoolRank stage** | **0.352** (+0.110, CI 0.011-0.209) | **0.537** (+0.244, CI 0.122-0.366) |
| shown and correct: fixed | 0.165 | 0.268 |
| **shown and correct: PoolRank** | **0.319** (CI of gain 0.055-0.253) | **0.488** (CI of gain 0.098-0.341) |
| shown but wrong (answerable) fixed / PoolRank | 8 / 8 | 4 / 6 |
| unanswerable declined fixed / agent / PoolRank | 0.93 / 1.00 / 0.97 | 0.97 / 1.00 / 0.96 |
| median seconds of the stage | 4.6 | 14.0 |

Question pairs (fixed / PoolRank right): 4B 16 both, 16 only PoolRank, 6 only fixed, 53 neither;
12B 19 both, 25 only PoolRank, 5 only fixed, 33 neither.

## 4. Honest reading
1. Better passages turn into better answers: +11 (4B) and +24 (12B) points of correct drafts on sent-back bank
   questions, with confidence intervals above zero; declining unanswerable questions stays about the same.
2. Not yet shown on real questions. The bank is template-like (318 of 383 are XBRL questions); PeriodTwin looked good
   on templates and did not transfer. The next check is the 19 dev questions, then (Anuj's decision) one test run.
3. Not yet in the pipeline or the agent: this only replaced the stored second stage in an offline replay.
4. Limits: automatic labels and answer-passage matching; one seed; TriGate was fitted on this same bank (its
   decisions are optimistic here for every path alike).

## 5. Dev questions (19 checked questions; 18 answerable, 1 unanswerable), 2026-12-13
PoolRank wired into the pipeline (`StageRunner(picker=...)`, `GatedPipeline(poolrank=True)`) and the warm-start agent
(on a retry its workspace is seeded with PoolRank's 8 passages). Code frozen before the run
(`experiments/frozen/poolrank_dev_20261213.sha256`). All runs live; `experiments/agent_eval.py`
(`--system pipeline`, `--poolrank`, `--warm`), results `experiments/results/agent_dev_<llm>_{pipeline,pipeline_poolrank,warm,warm_poolrank}.json`.
The live pipeline run without PoolRank reproduced the stored pipeline numbers exactly (both LLMs).

| dev, number recall (decline = 0) | 4B | 12B |
|---|---|---|
| pipeline, fixed second search | 0.431 (12/18 shown) | 0.525 (13/18) |
| **pipeline + PoolRank** | 0.422 (11/18) | **0.598** (13/18) |
| warm-start agent | 0.344 (11/18) | **0.678** (15/18) |
| warm-start agent + PoolRank | 0.422 (11/18) | 0.525 (12/18) |

Unanswerable question declined by every system. Median seconds unchanged (4B ~5-10 s, 12B ~21-22 s).

Only 6-9 dev questions reach the second stage, so each table row moves by single questions:
* pipeline + PoolRank, 12B: 2 questions better (Q033 0 -> 1, Q040 0.5 -> 0.75), none worse.
* pipeline + PoolRank, 4B: Q005 gained, Q064 lost (1.0 -> declined), Q049 (0.17) declined.
* agent + PoolRank vs agent, 12B: Q033 and Q040 worse, Q050 now declined; 4B: Q005 and Q064 gained, Q033 lost.

**Reading.** On dev, PoolRank neither clearly helps nor hurts: the differences are 1-3 questions in both directions,
far inside the noise of 19 questions. The bank result (section 3, 160 sent-back questions per LLM, confidence intervals
above zero) remains the main evidence; dev only says nothing broke. Seeding the agent with PoolRank did not reproduce
the agent's earlier dev gain for 12B. A test run would be a further look at the test set (Anuj's decision).

## 6. Test questions (50 checked; 45 answerable, 5 unanswerable): FURTHER LOOK at the test set, 2026-12-13
Run once on Anuj's decision after the dev run, with the code frozen for dev (hashes re-checked before the run, unchanged).
Pipeline + PoolRank live; compared with the stored TriGate-balanced pipeline (the live pipeline reproduced the stored
numbers exactly on dev). Results `experiments/results/agent_test_gemma3{4b,12b}_pipeline_poolrank.json`.

| test | 4B | 12B |
|---|---|---|
| pipeline, fixed second search: number recall (shown) | 0.326 (28/45) | 0.532 (34/45) |
| **pipeline + PoolRank** | **0.310** (27/45) | **0.479** (34/45) |
| all numbers right: fixed / PoolRank | 0.200 / 0.179 | 0.410 / 0.359 |
| shown answers with no right number: fixed / PoolRank | 4 / 4 | 1 / 3 |
| unanswerable declined | 4/5 both | 5/5 both |

Stage 1 was identical to the stored run on every changed question, so every difference comes from PoolRank's stage.
* 12B, worse (4): Q010 and Q056 (GTA V unit sales, now declined), Q011 (recurrent spending, 1.0 -> 0.5), Q027
  (headcount, now the wrong years 9,639 -> 9,998 instead of 12,928); better (2): Q052 (0.5 -> 1.0), Q055 (declined -> 0.6);
  Q053 now shown but scores 0.
* 4B, worse: Q037 and Q056 (now declined); better: Q055 (0.2 -> 0.6); Q032 now shown, scores 0.

**Reading (negative result).** On real questions PoolRank does not help and probably hurts a little (12B -0.053,
4B -0.016; a few questions each way, so not significant either way). This matches the bank breakdown: PoolRank gained
only on the template-style XBRL questions (318 of the 383 training questions) and tied on text questions, while the
test questions are mostly news, game and narrative questions, where its picks drop passages the fixed targeted search
keeps (e.g. GTA V unit sales). Same lesson as PeriodTwin: a model trained on template questions does not transfer.
**Decision: PoolRank stays off by default** (pipeline, agent, app). The bank-check diagnosis (most failures are search
misses) still holds; a fix would need training questions that look like the real ones (e.g. LLM-written questions over
news and narrative passages), not more XBRL templates.

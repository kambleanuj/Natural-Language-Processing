# TriGate: calibrated accept / search-again / abstain gate (section F)

Status 2026-12-13. Every number below comes from these scripts (seed 20261213, configs inside the
result files): `experiments/trigate_collect.py`, `trigate_claims.py`, `trigate_eval.py`, `trigate_test.py`.
Results: `experiments/results/trigate_bank_<llm>.json`, `trigate_{dev,test}_<llm>.json`,
`trigate_shown_precision.txt`. Gates: `models/trigate/gate_<llm>.json` (not published).

## 1. What it is (simple version)

The LLM writes a draft answer. TriGate splits it into claims and collects clues for each one:
rule checks (numbers, names, periods), NLI, the LLM's own yes/no probability, retrieval scores,
and three new table clues found by reading drafts:
- **column check**: is the number taken from the table column for the asked period?
- **row check**: is it from the right row (e.g. "total liabilities" vs "total liabilities and equity")?
- **agreement**: does a second, targeted search give the same answer?

A small logistic regression per stage (C=0.3) turns the clues into P(correct). Then:
**accept** if P ≥ threshold, otherwise **search again once**, then accept or **abstain**.
Unsupported claims are dropped from an accepted answer (back-off).

Modes (chosen on the bank only, before any dev/test TriGate output was read; stored in the gate files):
- **balanced (default)**: threshold 0.5.
- **strict**: threshold certified by Learn-then-Test (exact binomial, alpha 0.10, delta 0.10),
  4B: 0.93, 12B: 0.96.

**Adopted 2026-12-13 (Anuj's decision):** TriGate balanced is the system's answer checker, replacing the
old verifier. Reasons: on the checked test set it is about equal on answer quality, it declined all 5
unanswerable questions with 12B (old system 2/5 in the first run), and it is the more original component.

Changes from the proposal: one retry instead of two (a second retry needs another calibrator);
a single threshold certified for the whole two-stage policy (separate per-stage tests certified nothing).

## 2. Calibration bank (training/tuning data, automatic labels = silver)

586 questions built from our own corpus, never from the 69 checked questions: 318 XBRL figure questions
(gold from SEC XBRL company facts, independent of our extraction), 64 verbatim-span QA, 1 fact item,
203 unanswerable by construction (future periods 50, past periods 52, other companies 47, evidence removed 54).
Leak filters plus hand curation removed questions that overlap the 69 checked ones.
**Disclosure:** bank v2 repaired 5 gold answers (aliases) and dropped 5 items. These were found by
reading high-scoring answers that were graded wrong (`data/train/trigate/bank_v2_changes.json`).

Both stages are generated for every question and stored, so every policy below is an offline replay.
Numbers are means over 200 random group splits (fit / calibrate / evaluate, grouped by metric).

### gemma3:12b (bank)

| policy | shown | wrong among shown | correct (of answerable) | unanswerables declined |
|---|---|---|---|---|
| no gate | 0.59 | 0.467 | 0.45 | 0.78 |
| old verifier | 0.37 | 0.425 | 0.30 | 0.87 |
| LLM self-check only | 0.61 | 0.414 | 0.51 | 0.82 |
| rules AND self-check | 0.31 | 0.315 | 0.30 | 0.90 |
| all three agree | 0.28 | 0.269 | 0.30 | 0.92 |
| **TriGate balanced (0.5)** | 0.45 | **0.195** | **0.52** | **0.92** |
| TriGate strict (alpha 0.10) | 0.09 | 0.082 | 0.12 | 0.99 |

### gemma3:4b (bank)

| policy | shown | wrong among shown | correct (of answerable) | unanswerables declined |
|---|---|---|---|---|
| no gate | 0.60 | 0.592 | 0.35 | 0.75 |
| old verifier | 0.24 | 0.568 | 0.14 | 0.87 |
| LLM self-check only | 0.63 | 0.562 | 0.39 | 0.76 |
| all three agree | 0.41 | 0.453 | 0.32 | 0.86 |
| **TriGate balanced (0.5)** | 0.35 | **0.215** | **0.39** | **0.93** |
| TriGate strict (alpha 0.10) | 0.04 | 0.078 | 0.06 | 0.99 |

Ranking quality (stage 1, higher AUROC / lower AURC is better), 12B: TriGate AUROC 0.912, AURC 0.190,
ECE 0.109; answer self-check 0.787 / 0.259; claim self-check 0.768 / 0.277; rules 0.538; NLI 0.531;
retrieval 0.496. 4B: TriGate 0.888 / 0.306, best other 0.647 / 0.422.

Claim scorer (12B claims, 585, incl. synthetic altered claims; cross-validated by document):
accuracy 0.901, errors caught 0.843, false alarms 0.057. Old verifier 0.843 / 0.912 / 0.208;
LLM self-check 0.862 / 0.803 / 0.095; NLI 0.834 / 0.791 / 0.134.

Ablations (12B, strict mode, share of shown answers): without the table position checks the gate
answers 3% instead of 9% and is empty in 163/200 splits; without the self-check 4%. The position checks
and self-check matter most; removing rules+NLI or retrieval changes little. Model choice: see 2b.

## 2b. Which classifier? Logistic regression vs trees vs neural networks
`experiments/trigate_models.py` (results `trigate_models_<llm>.json`): same clues and splits, 100 splits, trained on fit+cal,
judged on the evaluation part; balanced policy at 0.5. NN = scikit-learn MLP with early stopping; "tuned" picks size and L2
strength by 3-fold CV inside the training part only. (This replaces an earlier unscripted LR-vs-trees check.)

| model | 4B AUROC s1 | 4B wrong among shown | 4B correct | 12B AUROC s1 | 12B AUROC s2 | 12B wrong among shown | 12B correct |
|---|---|---|---|---|---|---|---|
| **logistic regression (used)** | **0.898** | 0.207 | **0.398** | **0.928** | 0.922 | 0.189 | **0.524** |
| random forest | 0.874 | **0.151** | 0.383 | 0.926 | **0.934** | **0.176** | 0.496 |
| gradient boosting | 0.883 | 0.220 | 0.389 | 0.907 | 0.921 | 0.208 | 0.494 |
| NN 1 layer (16) | 0.800 | 0.333 | 0.352 | 0.825 | 0.861 | 0.288 | 0.478 |
| NN 2 layers (64, 32) | 0.852 | 0.217 | 0.365 | 0.885 | 0.904 | 0.239 | 0.494 |
| NN tuned (inner CV) | 0.852 | 0.225 | 0.365 | 0.870 | 0.897 | 0.252 | 0.491 |

Neural networks are worse than logistic regression on every measure for both LLMs (also worse calibrated: 12B ECE 0.148-0.151
vs 0.101). With ~500 training answers and ~40 clues they overfit. Random forest shows slightly fewer wrong answers but answers
less and gives fewer correct ones. Logistic regression stays: best or tied, best calibrated, and its weights are explainable.

### The guarantee does not hold well (negative result)
The strict mode promises "at most 10% wrong among shown answers, with 90% confidence". On the bank:
- it answers nothing at all in 115/200 (12B) and 147/200 (4B) splits;
- among splits where it answers, error exceeds alpha in **33%** (12B) of splits, not ≤10%.
  At alpha 0.2–0.3 the share is 19–29%.
Likely reasons: questions about the same metric are not exchangeable, and the evaluation parts are
small (a few shown answers each). So the certificate is reported, but not relied on. That is why
balanced is the default.

## 3. Checked questions (gold, Anuj-verified 2026-12-12)

**Disclosure: this is a second look at the test set.** TriGate's weights and thresholds come only from
the bank, but the idea was motivated by failures seen in the first test run. Dev = 19, test = 50
questions (45 answerable, 5 unanswerable). Automatic proxy metrics from `h_end_to_end_eval.py`;
in "recall over all", a decline counts as 0.

Test, recall over all answerable questions:

| policy | 4B number recall | 4B false abstention | 12B number recall | 12B false abstention | 12B unanswerables declined |
|---|---|---|---|---|---|
| draft, no gate | 0.462 | 0.13 | 0.612 | 0.13 | 4/5 |
| first run: full system | 0.324 | 0.47 | 0.580 | 0.18 | 2/5 |
| old verifier + short-answer fix | 0.404 | 0.29 | 0.531 | 0.29 | 4/5 |
| **TriGate balanced** | 0.326 | 0.38 | 0.532 | 0.24 | **5/5** |
| TriGate strict | 0.091 | 0.87 | 0.033 | 0.96 | 5/5 |

Test, quality of the answers actually shown (answerable questions with gold numbers; `trigate_shown_precision.txt`):

| policy | 12B shown | 12B all numbers right | 12B none right | 12B mean recall among shown | 4B mean recall among shown |
|---|---|---|---|---|---|
| draft, no gate | 34 | 20 | 3 | 0.72 | 0.54 |
| first run: full | 34 | 19 | 3 | 0.72 | 0.68 |
| old verifier + short fix | 28 | 18 | 1 | 0.78 | 0.59 |
| **TriGate balanced** | 28 | 16 | 1 | 0.74 | 0.57 |

**Honest reading:**
1. On the real test questions, balanced TriGate is **about equal to the old verifier with the
   short-answer bug fixed**. It is not clearly better. The large bank gains (wrong-among-shown 0.47 → 0.20)
   **did not transfer**. The bank is mostly single-figure XBRL questions; the test set has multi-document,
   news and text questions where the table clues do not fire.
2. The one clear gain: 12B TriGate declined **5/5 unanswerable** test questions (first-run full system: 2/5).
3. Fixing the short-answer bug alone lifts the 4B full system from 0.324 to 0.404 number recall.
   This is the cheapest real improvement found tonight.
4. Strict mode is useless in practice: it refuses 87–96% of answerable questions.
5. Dev (19) shows the same pattern (12B: TriGate 0.525, old+fix 0.627, no gate 0.844 number recall).

The grading sheets `experiments/results/trigate_grading_sheet_{dev,test}_<llm>.csv` let Anuj mark each
answer yes/partly/no. That is the gold measurement; the numbers above are automatic proxies.

## 4. Live check
`python -m ttwo.gate.ask "<question>" --llm gemma3:12b [--mode strict]` ran end to end on 2026-12-13
(needs `TTWO_OLLAMA_URL=http://127.0.0.1:11435` with `scripts/ollama_lowmem.sh`, or the normal Ollama).
- 4B, goodwill March 31 2025: the draft took the wrong column → re-searched → abstained (correct behaviour).
- 4B, net bookings FY2031: declined (correct).
- 12B, goodwill March 31 2025: accepted at 0.81. The text contains the right net value ($1,057.3M) but
  states the gross amount ($6,944.6M) first, so the strict grader would count it wrong. Bank question, not independent.
- Cosmetic bug: the model sometimes echoes the prompt template "INSUFFICIENT EVIDENCE: <what is missing>".

## 4b. Orchestration with LangGraph (added 2026-12-13, Anuj's request)
The control loop now runs as a LangGraph `StateGraph` (`src/ttwo/gate/graph.py`; langgraph 1.3.3 on langchain-core 1.9.4):
nodes `search_and_draft_1` → `check` → (`search_and_draft_2` → `check`) → `finish`, with a conditional edge after `check`
(accept / retry / abstain). Retrieval, drafting, clues and the calibrated scorer are unchanged; LangGraph only runs the loop.
Check: `tests/test_trigate_graph.py` replays all 138 stored dev/test runs (69 questions × 2 LLMs × 2 modes) and every
decision equals the plain-Python controller; 5 synthetic cases cover every path. Live: 2 questions with 4B gave the same
results as before. So all numbers in this document are unchanged by the switch. No LangSmith tracing is enabled.

## 5. Limits
- Bank labels are automatic (silver); 1 fact item only; most items are XBRL figures.
- Gold repairs were found by looking at model answers (disclosed above).
- The guarantee assumes new questions are exchangeable with bank questions; the test set is not.
- One retry only. Calibrated per LLM: a new model needs a new bank run (~4 h for 12B on the Mac mini).
- Latency: 12B ~20–30 s per question with checks on the Mac mini (laptop not measured).

## 6. Memory note (setup)
llama.cpp's host prompt cache made gemma3:12b use ~18 GB on 16 GB machines. `scripts/ollama_lowmem.sh`
starts a private Ollama on port 11435 with `LLAMA_ARG_CACHE_RAM=0`. Set
`TTWO_OLLAMA_URL=http://127.0.0.1:11435` before running. Needed on the MacBook Air too (not yet tested there).

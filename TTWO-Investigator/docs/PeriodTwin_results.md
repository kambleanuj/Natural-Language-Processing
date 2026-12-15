# PeriodTwin: first results (2026-12-12)

Proposal 1 from `reports/Improving TTWO Investigator beyond RAG.md`: contrastive LoRA fine-tuning of
bge-small-en-v1.5, using the same paragraph from another quarter's release ("twin") as a hard negative.

## What was built
- `src/ttwo/train/periodtwin_data.py`: fiscal-period parser (FY ends March 31), metadata prefix,
  twin alignment (number/date-masked TF-IDF cosine >= 0.85; same-period matches = extra positives),
  template queries from the fact table, inverse-cloze pseudo-queries, split by fiscal period
  (Q3 FY2025 held out entirely). Data: 3,255 of 4,579 chunks have a twin (mean 6.7); 1,508 train
  queries, 152 held-out queries, 3,133 pseudo-queries.
- Correction to the report's design: a number-perturbed chunk is only a valid negative when the query
  states the number, so those copies are used only for claim-style queries (182 in train).
- Found and fixed: a later release repeats this quarter's figure as its prior-year column, so twins
  containing the answer value are dropped as negatives.
- `src/ttwo/train/periodtwin_train.py`: LoRA written from scratch (r=8, alpha=16, on query/key/value;
  221,184 trained parameters of 33.6M; merged after training, merge verified lossless), InfoNCE with
  masked false negatives (tau 0.05), distillation to the frozen model on pseudo-queries (lambda 0.1),
  3 epochs, batch 16, lr 5e-4, gradient checkpointing. ~10-12 min per run on the Mac mini (MPS).
- Negative-type arms: `twin` (ours), `bm25` (standard published recipe), `none` (in-batch only).
- `tests/test_periodtwin.py`: 5 tests (period parser, prefix, masking, perturbation, LoRA merge).

## Results (3 seeds, mean ± std)

**Held-out quarter Q3 FY2025** (152 synthetic template queries; never trained on; used for model
selection only). Results files: `experiments/results/periodtwin_*.json`.

| model | MRR | Hit@10 | median rank | top hit from wrong quarter |
|---|---|---|---|---|
| frozen bge-small | 0.039 | 0.072 | 255.5 | 0.546 |
| frozen + metadata prefix | 0.034 | 0.079 | 169.0 | 0.500 |
| trained, no hard negatives | 0.140 ± 0.005 | 0.338 ± 0.051 | 18.3 ± 2.9 | 0.320 ± 0.084 |
| trained, BM25 negatives | 0.137 ± 0.038 | 0.340 ± 0.069 | 21.0 ± 4.4 | 0.535 ± 0.211 |
| **trained, twin negatives** | 0.151 ± 0.034 | 0.303 ± 0.067 | 21.0 ± 2.8 | **0.149 ± 0.090** |

**Dev questions** (18 answerable, DRAFT: not yet checked by Anuj, so a pipeline check, not a result).
Files: `experiments/results/DRAFT_b_retrieval_dev_w200_*.json`.

| dense model | dense MRR | dense Hit@5 | auto MRR | auto EvidenceCov@10 |
|---|---|---|---|---|
| bge-small (current) | 0.177 | 0.278 | 0.392 | **0.736** |
| frozen + prefix | **0.255** | **0.389** | **0.531** | 0.708 |
| twin (3 seeds) | 0.241 ± 0.076 | 0.389 ± 0.096 | 0.452 ± 0.030 | 0.659 ± 0.023 |
| BM25 negatives | 0.087 ± 0.011 | 0.204 ± 0.032 | 0.491 ± 0.056 | 0.616 ± 0.032 |
| no hard negatives | 0.159 ± 0.026 | 0.315 ± 0.032 | 0.414 ± 0.020 | 0.665 ± 0.014 |

## What this means (honest reading)
1. **Twins do what they were designed for.** Across 3 seeds they cut "top hit from the wrong quarter"
   to 15% vs 54% with the standard BM25-negative recipe and 32% with no hard negatives. This is the
   one robust effect specific to twins.
2. **Any training helps a lot on the template-style held-out queries** (median rank ~255 -> ~20),
   but MRR/Hit@10 differences between the three trained arms are within seed noise.
3. **On real dev questions, the training-free metadata prefix is as good as PeriodTwin** for dense
   retrieval alone (0.255 vs 0.241 ± 0.076; seed 1's 0.33 was a lucky seed). The standard BM25
   recipe hurts dense badly (0.087), so twins are clearly the safer training recipe.
4. **In the full system (auto), PeriodTwin does not help**: the router's BM25 + time filter already
   handle periods. Prefix alone gives the best auto MRR; the original setup keeps the best evidence
   coverage. With 18 questions all auto confidence intervals overlap.
5. Likely reason training does not transfer: the training queries are narrow templates
   ("What was {metric} in {period}?"); dev questions are more varied.

## Round 2: varied LLM-written training questions (2026-12-12)

**What changed.** `src/ttwo/train/periodtwin_llmq.py` asks gemma3:4b (Ollama, temperature 0.7, seed 0,
JSON schema) to write, for one twin chunk, two questions that name its period and one that names no
period. Filters: the named period must parse to the chunk's period; the period-free question may not
mention any period, year or "quarter"; 6-40 words ending in "?"; and a BM25 round trip (chunk, a copy
or a twin must be in BM25's top 20). Period-free questions count the chunk, its copies and its twins
as positives and get no hard negatives. 1,150 chunks -> 3,366 questions -> **1,976 kept** (819 failed
the round trip, 328 wrong period or format, 220 period-free questions that mentioned a period, 23 had
no usable negative). 1,762 train (563 period-free) + 214 held-out from Q3 FY2025 (66 period-free).
Training uses template + LLM questions (`--data both`, 3,270 questions, ~23 min per run).
Runner: `experiments/periodtwin_llm_runs.sh`; table: `experiments/results/periodtwin_llm_summary.md`.

**Held-out quarter, both question sets** (3 seeds; frozen rows re-run in this round, small MPS
differences from round 1, e.g. median rank 249.5 vs 255.5):

| model | MRR template | MRR LLM | Hit@10 LLM | wrong quarter @1 template | wrong quarter @1 LLM |
|---|---|---|---|---|---|
| frozen | 0.032 | 0.237 | 0.411 | 0.553 | 0.689 |
| frozen + prefix | 0.036 | 0.311 | 0.533 | 0.480 | 0.655 |
| twin, template only | 0.151 ± 0.034 | 0.426 ± 0.036 | 0.670 ± 0.033 | **0.149 ± 0.090** | **0.149 ± 0.060** |
| bm25, template only | 0.137 ± 0.038 | 0.403 ± 0.008 | 0.620 ± 0.024 | 0.535 ± 0.211 | 0.245 ± 0.057 |
| none, template only | 0.140 ± 0.005 | 0.440 ± 0.031 | 0.678 ± 0.042 | 0.320 ± 0.084 | 0.151 ± 0.057 |
| twin, template + LLM | 0.165 ± 0.017 | 0.495 ± 0.013 | 0.785 ± 0.020 | 0.189 ± 0.180 | 0.286 ± 0.068 |
| bm25, template + LLM | **0.192 ± 0.050** | 0.515 ± 0.027 | 0.794 ± 0.005 | 0.390 ± 0.157 | 0.318 ± 0.064 |
| none, template + LLM | 0.164 ± 0.036 | **0.531 ± 0.029** | **0.816 ± 0.010** | 0.439 ± 0.266 | 0.268 ± 0.085 |

**Dev questions** (18, DRAFT; compare with the round-1 dev table above):

| dense model | dense MRR | dense Hit@5 | auto MRR | auto EvidenceCov@10 |
|---|---|---|---|---|
| frozen + prefix (round 1) | 0.255 | 0.389 | 0.531 | 0.708 |
| twin, template + LLM | 0.286 ± 0.023 | **0.444 ± 0.000** | 0.593 ± 0.037 | **0.736 ± 0.000** |
| bm25, template + LLM | 0.121 ± 0.038 | 0.278 ± 0.056 | **0.606 ± 0.046** | 0.690 ± 0.000 |
| none, template + LLM | **0.295 ± 0.026** | 0.407 ± 0.032 | 0.550 ± 0.044 | 0.718 ± 0.032 |

**Honest reading.**
1. **Varied questions help every arm.** MRR on the LLM held-out questions rises from ~0.40-0.44 to
   ~0.50-0.53, and on dev the trained dense model now beats the free prefix trick (0.29 vs 0.26).
   Round 1's guess (narrow templates were the bottleneck) is supported.
2. **The twin-specific advantage shrinks.** With varied questions, "no hard negatives" is as good
   or better on ranking, and twins' wrong-quarter edge is gone on the LLM held-out questions
   (0.286 vs 0.268, within noise). It survives only on template questions and with large variance
   (0.19 ± 0.18). Even template-only "none" already has 0.151 wrong-quarter on the LLM questions,
   so wrong-quarter@1 on templates partly measured template overfitting.
3. **In the full system, twin + LLM is the best balanced option on dev:** auto MRR 0.593 (vs 0.531
   prefix, 0.392 original) while keeping the original's evidence coverage (0.736). BM25 negatives
   wreck dense alone again (0.121) but the router compensates. With 18 draft questions all these
   confidence intervals overlap: **not a confirmed result.**
4. Caveats: the LLM held-out questions come from the same LLM and passed a BM25 filter (they favour
   wording BM25 can find); period-free questions treat twins as correct, so they cannot measure
   period errors at all; dev was used to compare arms, so the test split stays the only unbiased check.

## Not done yet
- The period-subspace loss (implemented,
  flag `--lambda-period`, not yet run), convex score fusion instead of RRF (step 6), a forgetting
  check on general queries.
- No decision changed in the default system configuration; the dev set is draft and tiny.
- Test split not run (blocked until Anuj checks the questions).

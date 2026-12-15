# Final evaluation on the checked test questions (2026-12-12)

Questions: 69 drafted by Claude, **all 69 checked by Anuj** against their verbatim source quotes
(`eval/drafts/queries_check_anuj_2026-12-12.csv`). Split fixed before the check: 50 test / 19 dev.
Everything below is on the **50 test questions**, run after the check.
(Scripts ran once each, except F, re-run after a crash fix; H summaries were recomputed from saved rows.) The system configuration
(chunks, router, k, embedding model, LLM, thresholds) was chosen earlier on dev and was **not changed
after seeing these numbers**. Snapshot `f8bea7c6d220`. Mac mini M6 16 GB; laptop not measured yet.

Result files (config, snapshot and code hash inside): `experiments/results/b_retrieval_test_*.json`,
`d_multistep_test.json`, `f_verifier_test.json`, `h_end_to_end_test_gemma34b.json`,
`h_end_to_end_test_gemma312b.json`, `g2_depth_chunks_test.json`, `g5_lsa_dims_test.json`,
`g6_embeddings_test.json`. Logs: `experiments/logs/`.

## B. Retrieval (45 answerable test questions with evidence; 95% bootstrap CIs)

| strategy | Hit@5 | MRR | nDCG@10 | EvidenceCov@10 |
|---|---|---|---|---|
| BM25 (from scratch) | 0.56 [0.40,0.69] | **0.43** [0.30,0.56] | **0.40** | **0.55** |
| dense (bge-small) | 0.31 | 0.22 | 0.21 | 0.34 |
| LSA (200 dims) | 0.38 | 0.21 | 0.21 | 0.35 |
| structured (entities/facts) | 0.27 | 0.14 | 0.15 | 0.27 |
| hybrid (fixed RRF) | 0.44 | 0.30 | 0.27 | 0.44 |
| **auto (router, system default)** | **0.56** | 0.35 [0.25,0.47] | 0.32 | 0.47 |

- The router beats dense (+0.14 MRR, CI excludes 0), LSA (+0.14) and structured (+0.21), and is level
  with fixed hybrid (+0.06, CI includes 0). **It does not beat BM25 alone** (−0.08, CI [−0.23,+0.08],
  wins/losses 14/15). On dev the router was ahead; on test BM25 alone is as good. Most test questions
  use exact financial wording ("Net Bookings", "fiscal second quarter"), where lexical matching is strong.
- **Ablation, query expansion off:** router MRR 0.35 → 0.31 (BM25 unchanged); no reliable difference at this sample size.
- **400-word chunks:** router MRR 0.42, EvidenceCov@10 0.57 (vs 0.35 / 0.47 with 200 words), reading
  about 50% more text per 10 passages. G2 pairs at *roughly* similar budgets: 0.47 (200w@10, 1,577
  tokens) vs 0.44 (400w@5, 1,129); 0.68 (200w@20, 3,133) vs 0.57 (400w@10, 2,366). The 200-word side
  reads 30-40% more text in both pairs, so **no chunk size is shown to win at equal budget**.

## D. Multi-step retrieval

20 test questions have 2+ evidence items; the decomposer split 6 of them. On those 6, all evidence was
retrieved for **0/6 with one search, 1/6 with multi-step at the same budget of 10 passages (Q039), and
2/6 with the uncut union (Q039, Q042)**. Over all 20: coverage 0.47 vs 0.47 at the same budget (union
0.52); all-evidence 0.15 vs 0.20 (union 0.25), CIs overlap. **This is weak evidence for a benefit on test.**
Most contradiction questions were not split (one step only), so they cannot gain.

> Correction (2026-12-12, 22:30): an earlier version of this file said "6/6". That was a misreading of
> the log by Claude; the rows in `d_multistep_test.json` give the numbers above.

## F. Verifier, evaluated on its own (253 claims: 98 correct, 155 deliberately wrong)

Correct claims = the checked reference answers (set A) and verbatim evidence sentences (set B); wrong
claims = one controlled change (number +20%, period, entity, increase/decrease).

| system | precision | recall (errors caught) | F1 | false alarms on correct claims |
|---|---|---|---|---|
| **our verifier** (numbers + entities + periods + NLI) | 0.86 | **0.90** | 0.88 | 22/98 |
| NLI only | 0.81 | 0.92 | 0.86 | 33/98 |
| numbers only | 0.88 | 0.59 | 0.71 | 12/98 |
| LLM self-check (gemma3:12b YES/NO) | **0.97** | 0.84 | **0.90** | **4/98** |

- Our verifier catches more errors than the LLM self-check (90% vs 84%; numbers 69/76 vs 64/76, periods
  24/26 vs 19/26) but raises **5x more false alarms** (22 vs 4). On set A (paraphrased reference answers)
  it wrongly rejects 16/45 correct claims. Overall F1 is about the same (0.88 vs 0.90); the self-check
  needs a 12B model call per claim, our verifier needs no LLM call (its speed was not measured here).
- The brief says a self-check prompt is not sufficient on its own; these numbers suggest the right
  design is a **combination** (planned: TriGate), not either alone.
- Bug found by this run: an impossible date in a perturbed claim ("June 31") crashed the date parser;
  fixed (returns no date) with a unit test, then the evaluation was re-run.

## End-to-end answers (`experiments/h_end_to_end_eval.py`; 45 answerable + 5 not answerable)

Automatic proxies: **number recall** (share of the reference answer's numbers in the answer) and term
recall, computed over all answerable questions with a decline counted as 0; "supported" = share of
claims our verifier accepts (measured the same way for every system, but note it is our own verifier).

| system (LLM) | number recall | all numbers right | false abstention | unanswerables declined | claims supported | median s |
|---|---|---|---|---|---|---|
| LLM alone (4B) | 0.00 | 0.00 | 0.96 | 5/5 | – | 1.6 |
| basic RAG: dense top-6 (4B) | 0.41 | 0.26 | 0.22 | 4/5 | 0.61 | 2.3 |
| full, first draft before verification (4B) | **0.46** | **0.30** | 0.13 | 3/5 | – | 2.7 |
| **full system (4B)** | 0.32 | 0.23 | 0.47 | 4/5 | **1.00** | 4.1 |
| full, first draft (12B) | 0.61 | 0.50 | 0.13 | 4/5 | – | 10.4 |
| **full system (12B)** | **0.58** | **0.45** | 0.18 | 2/5 | **1.00** | 14.5 |

What this shows:
1. **The LLM alone cannot do the task**: with no documents gemma3:4b declines 96% of questions.
2. **The full 4B system does not beat basic RAG on correct numbers: 0.32 vs 0.41** (declines count 0).
   Its first draft, before verification, is slightly ahead (0.46 vs 0.41; no CI computed), so the loss
   comes from the verify/abstain step.
3. **Verification makes every shown claim checkable, at a large cost in coverage with 4B.** Our
   verifier accepts 61% of basic RAG's claims; the rest are not necessarily wrong, because that verifier
   rejects 22% of correct claims (section F). The full system's 1.00 is true by construction.
   But with 4B it abstains on 47% of answerable questions (21/45). In 4 of these the first draft was
   fully right and was rejected anyway (e.g. Q007 "$3.79 billion [1]"). **Corrected 2026-12-13:** the
   cause is a bug, not a matching weakness: the old `split_claims` drops sentences with fewer than 8
   letters, so a short answer yields no claims, gets verdict `no_claims` and is rejected unchecked. This
   hit 10/50 test drafts (4B) and 2/19 dev drafts. Fixed in TriGate (`ttwo.gate.signals.split_units`);
   see `docs/TriGate_results.md` ("old verifier + short-answer fix").
4. **12B is the best quality option**: 0.58 number recall, 45% of answerable questions with every
   number right, 18% false abstention, at 14.5 s median per question (Mac mini). Verification costs it
   little coverage (0.61 → 0.58).
5. **Unanswerable questions are not handled well enough**, especially by 12B (2/5 declined):
   - Q059 (Q3 FY2027 actual results, not yet reported): both models answered with guidance instead
     of saying the actual figure does not exist; 12B's guidance numbers also differ from the source.
   - Q060 (PC release date): 12B answered with a related fact plus "INSUFFICIENT EVIDENCE" inside
     the text, which the decline detector does not count.
   - Q068 (false premise "Nordic regulator"): 12B answered "Iraq banned GTA 6", which is what the
     reference answer says; the metric counts it as a failure because the question is marked
     not answerable. One of the five "failures" is a measurement artefact.
6. Prompt-following weakness of 4B: it sometimes outputs the template literally
   ("INSUFFICIENT EVIDENCE: <what is missing>").

## G. Configuration checks on test (dev chose; test only reports)

| experiment | dev choice | on test | decision |
|---|---|---|---|
| G1/G2 chunk size | 200 words | 400 better per k; no equal-budget comparison available | 200 kept because it was fixed on dev |
| G5 LSA dims | 200 (no clear effect on dev) | 400 dims better (MRR 0.30 vs 0.21); 800 no further gain | report; LSA weight in the router is small |
| G6 embedding | bge-small | inside the router MiniLM is best (MRR 0.47 vs bge-small 0.35, bge-base 0.43); dense-only bge-base best (0.24) | report; not switched on test evidence |
| G7 LLM | 4B on laptop, 12B quality option | 12B clearly better end to end (above) | recommend 12B where memory allows; measure on the MacBook |

Changing any of these now because of test results would be tuning on the test set. They are reported
as findings for the recommendations section.

## Failure analysis (summary)

| # | failure | evidence | likely cause | fix (not applied to these numbers) |
|---|---|---|---|---|
| 1 | Router does not beat BM25 | MRR 0.35 vs 0.43 | test questions are lexical; dense is weak on period-specific financial text (see PeriodTwin) | route exact-terminology questions to BM25 only; PeriodTwin model |
| 2 | Verifier false alarms | 22/98 correct claims rejected; 4B abstains on 47% | short answers dropped unchecked (`no_claims` bug, 10/50 drafts); paraphrases not matched | carry question context into claims; TriGate combiner |
| 3 | Unanswerables answered | 12B declined 2/5 | model answers a nearby question (guidance for actuals) | question-period vs evidence-period check before answering |
| 4 | Contradiction questions not decomposed | no coverage gain on any contradiction question | decomposer patterns do not cover them | "conflicts" pattern that retrieves each source separately |
| 5 | Date parser crash | f_verifier test run | no guard for impossible dates | fixed + unit test |

## Limitations

- 50 test questions: CIs are wide (±0.13 MRR). Differences smaller than ~0.1 are not reliable.
- Questions, reference answers and quotes were drafted by Claude and checked by Anuj against the quote
  (not by re-reading full documents). Each fact has one reference source; a correct passage from
  another source counts as a miss.
- Answer quality uses automatic proxies (number and term recall). A manual grading sheet is saved
  (`experiments/results/h_grading_sheet_test_*.csv`) but not filled in.
- "Claims supported" uses our own verifier, so it is not an independent quality measure.
- All timings are Mac mini numbers; the MacBook Air (fanless) is not measured yet.

# TTWO Investigator: An Evidence-First Multi-Document Investigation System for Financial Intelligence

**Technical report** · NLP Examination WS2026 · SRH Hochschule Heidelberg · Anuj Kamble · December 2026

Repository files referenced in this report are given as paths. All numbers come from scripts in `experiments/`;
each result file stores its configuration, seed, snapshot id and code hash.

---

## Abstract

TTWO Investigator answers questions about Take-Two Interactive from 131 heterogeneous documents (SEC filings, investor-relations
PDFs, news articles). It does not stop at retrieve-and-generate. Documents are classified, de-duplicated and turned into
entities and relations. A router combines four retrievers, one of them BM25 implemented from scratch, according to the
question's characteristics and its fiscal period. Multi-part questions are decomposed and their results combined. A local LLM
(gemma3, 4B or 12B) answers only from numbered passages with a citation for every fact. A calibrated verifier, **TriGate**, checks
every claim and decides to accept, search again or decline. Conflicting statements are typed (contradiction vs different period,
entity, scope or terminology), and the result is shown as an evidence ledger that keeps supported facts, inferences, conflicts,
missing information and uncertainty apart. Two LangGraph controllers drive this loop: a fixed pipeline and a ReAct investigator
agent. On 50 author-checked test questions, blind manual grading gives the 12B pipeline a score of **0.60** (agent 0.56; 4B
0.43–0.46; basic RAG 0.47). The model-size effect is the most reliable (+0.17, 95% CI +0.07..+0.28), and all 5 unanswerable
questions are declined. We also report negative results: the router does not beat BM25 alone on test; three fine-tuned
transformers beat their baselines on held-out synthetic data but do not transfer to real questions; a learned passage picker
(PoolRank) improves a large automatically labelled set but not the test set.

---

## 1. Introduction and task

The brief asks for a functioning NLP application for heterogeneous, unstructured documents. It must connect information across
sources, identify contradictions, extract relationships, give traceable answers, and separate supported facts from inferred
conclusions, conflicting evidence and missing information. "A conventional chatbot or a basic RAG pipeline alone is
insufficient." Seven mandatory components (A–G) and an evaluation with at least 50 independently verified test queries are
required.

We chose **financial intelligence on Take-Two Interactive** (publisher of Grand Theft Auto, NBA 2K, Borderlands; Rockstar, 2K,
Zynga). This domain naturally produces the phenomena the brief cares about:
- one figure reported on different bases (Net Bookings vs GAAP net revenue);
- near-identical quarterly releases that differ only in the period;
- news outlets restating company figures loosely ("revenue" for retail sales);
- plans that change over time (the GTA VI release date moved twice).

Design principles:
1. **Evidence first.** No fact without a cited passage; decline rather than guess.
2. **Measured, not assumed.** Every component has a baseline, a result file and an honest reading.
3. **Runs on the available hardware.** One 16 GB Apple-silicon Mac, no cloud service, local LLMs via Ollama.

## 2. Data

### 2.1 Sources and scope
| source | documents | format | rights and handling |
|---|---|---|---|
| SEC EDGAR (CIK 0000946581): 10-K, 10-Q, 8-K with exhibits; XBRL company facts | 56 | HTML/iXBRL, JSON | public; declared User-Agent, ≤ 10 requests/s |
| Take-Two investor relations: earnings releases, decks, prepared remarks, 11 quarters (Q4 FY24 – Q2 FY27) | 43 | PDF (242 scanned pages → OCR) | copyrighted; site terms restrict automated collection and generative-AI use → saved by hand for non-commercial university research; not redistributed (link list only) |
| News (GameSpot, Variety, IGN, GamesIndustry.biz, The Game Business, heise, GamesBeat, …) | 32 | PDF / text | copyrighted; many sites block crawlers → saved by hand; link list only |

Time window: fiscal 2025 to the snapshot date (December 2026). Take-Two's fiscal year ends 31 March, so Q2 FY2027 =
July–September 2026. Provenance, licence notes and the legal assessment of every source are in `docs/SOURCES.md`; scope and
known limitations in `docs/SCOPE.md`; rebuild instructions in `DATASET.md`.

### 2.2 Preprocessing and its justification
| step | choice | why |
|---|---|---|
| provenance | record per document (URL, publisher, dates, licence note, sha256); append-only raw store | traceability; raw data is never overwritten |
| extraction | PDF text layer, Tesseract OCR for image-only pages, HTML → text (drops the hidden iXBRL header) | 242 IR pages are scanned; SEC HTML carries a machine header that would pollute retrieval |
| cleaning (3 versions) | page-break and hyphenation repair, boilerplate removal, article-body spans for news, reported period per document | each version fixed problems found by reading the output |
| representation | 200-word chunks with 40-word overlap; metadata per chunk (title, type, publisher, date, period) | equal-budget comparison (G1/G2) and the generation test (G4) favoured 200 words |
| snapshot | frozen collection `snap_2026-12-11b`, id **f8bea7c6d220**: 131 documents, 4,579 chunks, manifest of content hashes | all evaluation is repeatable; the application never changes it |

## 3. System architecture

![architecture](architecture/architecture.png)

*Figure 1. System architecture (FMC block diagram; PDF: `docs/architecture/architecture.pdf`).*

The system has three paths:
- **Build path (offline, once per snapshot):** collectors → raw store → clean → classify → near-duplicates → NER →
  relations → chunks → snapshot → four indexes.
- **Query path:** question → router and time understanding → four retrievers → weighted RRF → (decomposition) → grounded
  writer → TriGate → accept / search again / decline → evidence ledger → browser.
- **Upload path:** a new PDF/HTML/TXT runs through the same stations and is added in memory to all four indexes, without
  rebuilding (`src/ttwo/app/live.py`).

Figure 2 follows one real question through the query path, with the recorded output of every step and both answer modes.

![query flow](architecture/query_flow.png)

*Figure 2. Query flow for "when was gta 6 released" (gemma3:12b, recorded run; PDF: `docs/architecture/query_flow.pdf`).*

Software: Python 3.12, FastAPI (web API), LangGraph (state-graph controllers), scikit-learn (TF-IDF, logistic regression, SVD),
PyTorch/transformers (embeddings, NLI, fine-tuning), Ollama (local LLM serving). A map from every block to its source file and
line is in `docs/CODE_TOUR.md`.

## 4. Methodology and design decisions

### 4.1 Intelligent document processing (A)
- **Classification.** Nine document types (10-K, 10-Q, 8-K, press release, subsidiary list, earnings and investor
  presentation, prepared remarks, news) from TF-IDF over word 1–2-grams with multinomial logistic regression. The EDGAR
  wrapper line, which names the form type, is removed to prevent label leakage. Evaluated with StratifiedGroupKFold
  (copies grouped), 3 seeds: **macro-F1 0.987** vs keyword rules 0.970 and majority 0.044; on a time split (train before
  2026, test after) 1.000 vs 0.970.
- **Near-duplicates (from scratch).** Word 5-gram shingles, MinHash with 128 hash functions, LSH with 32 bands × 4 rows,
  then exact Jaccard and containment on candidates. Pairs are typed copy / template / overlap. LSH recovered 125/125 pairs
  found by brute force. A first version called 54 periodic 8-K cover pages "copies" (precision 0.16); checking "template"
  (same publisher and type, different date) first gave 10/10 on the reference copies.
- **Named entities.** Gazetteer of 234 entities (140 subsidiaries parsed from the 10-K Exhibit 21.1), alias linking (GTA 6 =
  GTA VI = Grand Theft Auto VI), and typed values (MONEY, PERCENT, UNITS, DATE, FISCAL_PERIOD) normalised to one form.
- **Relations.** metric_value (level, prior, change, share, guidance), release_date, has_role, develops. Graded by the author
  on 50 random relations disjoint from the development sentences: **40% fully correct, 90% at least partly correct**;
  roles 10/10, release dates 7/10, money/percent values 3/30 fully correct (typical errors: a range cut to one bound, a lost
  unit, missing scope).
- **Metadata and incremental addition.** Every chunk carries type, publisher, date and reported period. Uploads are added to
  BM25, LSA (folded in), the dense matrix and the structured index without rebuilding (tested).

### 4.2 Adaptive retrieval engine (B)
**BM25 (implemented from scratch, `src/ttwo/retrieval/bm25.py`):**

score(q, d) = Σ_t IDF(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 − b + b·|d|/avgdl)), with IDF(t) = ln((N − df + 0.5)/(df + 0.5) + 1),
k1 = 1.5, b = 0.75.

- The tf term saturates, so repeating a word helps less and less.
- IDF rewards rare terms.
- b normalises for chunk length.

**Other retrievers:**
- **dense:** bge-small-en-v1.5, 384-d normalised vectors, exact cosine search;
- **LSA:** TF-IDF → truncated SVD with 200 dimensions, implemented with scikit-learn's SVD; new documents are folded in;
- **structured:** entities, relations and XBRL facts.

**Router (`router.py`):** reads query features and sets retriever weights. Exact phrases, form codes and amounts → BM25 ↑;
why/how → LSA ↑; who/owns/CEO or two entities → structured ↑; metric names → structured ↑. The reasons are shown to the user.
A fine-tuned intent classifier was trained as an alternative (§4.3); the rules were kept because they were better on
realistic questions.

**Time (`temporal.py`):** fiscal periods are parsed with the 31 March year end. A soft period filter is relaxed if too few
chunks remain; "latest" orders by date, newest first; "over time" keeps all periods.

**Fusion:** weighted Reciprocal Rank Fusion, RRF(d) = Σ_r w_r / (60 + rank_r(d)) (Cormack et al., 2009). Ranks are fused
instead of scores because BM25 and cosine scales are not comparable.

**Recency fusion (added after a demo failure, §7):** for questions that name no period, the top 20 candidates are fused once
more with their newest-first order (weight 0.25, chosen on dev). The writer is also told the passage dates and that a newer
statement replaces an older one.

### 4.3 Transformer-based language understanding (C)
Tasks implemented:
- intent classification;
- semantic similarity (dense retrieval);
- NER (gazetteer + typed values);
- natural language inference (claim support in TriGate);
- contradiction detection (6 labels);
- relationship extraction.

Three task-specific transformers were **fine-tuned**, each against baselines with 3 seeds:

| model | method | baseline comparison | result | used? |
|---|---|---|---|---|
| **Intent classifier** | bge-small fine-tuned, 7 query types, 1,298 generated training questions; learning curve 10/25/50/100% | TF-IDF + LR, hand rules | held-out templates macro-F1 **0.83** vs TF-IDF 0.55, rules 0.93; realistic questions 0.57 vs 0.46 and 0.61 | no: rules better on realistic questions |
| **PeriodTwin** | bge-small + **LoRA implemented from scratch** (r = 8, α = 16 on query/key/value; 221,184 of 33.6M parameters trained; update W + (α/r)·B·A with B initialised to zero; merge verified lossless), InfoNCE with **period-twin hard negatives** (the same paragraph from another quarter) | frozen model, BM25 negatives, no hard negatives | wrong-quarter top-1 **0.15** vs 0.54 (BM25 negatives) and 0.32 (none); in the full system no gain over the router (BM25 + time filter) | no |
| **ScopeTwin** | DeBERTa-v3-xsmall NLI cross-encoder → 7 labels; 4,527 label-by-construction pairs from the corpus (one controlled edit per pair); counterfactual and period losses; ablations plain/notags/nonatural | rule checker, zero-shot NLI | synthetic held-out **0.98** vs rules 0.72, zero-shot 0.30; natural pairs 0.25–0.33 | no: the rule checker is better on natural pairs |

Architecture choice: small encoders (33M and 22M parameters), because they train in minutes on the laptop GPU and match
the 16 GB budget. All three beat their baselines on held-out data from the training distribution and do not transfer to real
questions. That is the main lesson of §8, and the reason the running system uses rules and simpler learned models.

### 4.4 Multi-step information retrieval (D)
`decompose.py` recognises 9 patterns (guidance check, two periods, outlook vs final, source gap, two entities, owner chain,
timeline, conflicts, single). Each sub-question is retrieved separately; extracted values are combined into computed
statements (difference, % change, comparison, chain, timeline). These are entered in the ledger as **inferred**, and become
**missing** if a step finds no evidence. Example: "How does GTA VI's first-day sales compare with GTA V's first 24 hours?" →
$3.79 billion vs about $800 million ≈ 4.7×.

### 4.5 Contradiction and evidence intelligence (E)
`contradiction.py` compares two extracted facts. The fixed rule order rules out the benign explanations first:
1. terminology (related metrics or bases);
2. scope (subject, platform, measure);
3. entity (company report vs third-party estimate);
4. period (different periods, windows, or a plan or forecast restated more than 30 days later);
5. only then values (rounding tolerance of half a unit of the last digit, order-of-magnitude check).

NLI is the fallback when no comparable value exists. The **evidence ledger** (`view.py`) shows these sections separately:
- supported facts;
- "accepted, unsure" claims;
- inferred values;
- conflicting evidence;
- explained differences;
- missing information;
- TriGate's P(correct) as uncertainty.

Every factual claim keeps its [n] citation.

### 4.6 Self-evaluating response generation (F)
- **Grounded writer.** The writer only sees numbered passages, must cite [n] after every fact, keeps Net Bookings, GAAP
  revenue and retail sales apart, and replies "INSUFFICIENT EVIDENCE: <what is missing>" when the passages do not contain the
  answer.
- **First verifier.** Rule checks (numbers, entities, periods found in the cited passage) + NLI. It was evaluated on its own
  (§6.4) against an LLM self-check.
- **TriGate.** Clues per claim and per answer:
  - rule checks, NLI entail/contradict, and the LLM yes/no logit (one clue among ~40, never the judge);
  - retrieval scores;
  - table-column and period position;
  - agreement between the first and second search.

  A logistic regression per stage turns them into P(correct). Accept at ≥ 0.5 ("balanced"); otherwise one targeted second
  search; then accept or decline. Unsupported claims are dropped from an accepted answer.
- **Training data.** TriGate is trained on a **calibration bank of 586 automatically labelled questions** built from the
  corpus, never from the 69 evaluation questions: XBRL figure questions with gold from SEC company facts, verbatim-span
  questions, and 203 unanswerable-by-construction questions.
- **Model choice.** Logistic regression beat random forest, gradient boosting and MLPs on AUROC and calibration for both LLMs
  (12B stage-1 AUROC 0.928 vs RF 0.926, MLP 0.825–0.885). Its weights are explainable.
- **Strict mode.** A strict mode with a Learn-then-Test certified threshold was built, but it declined almost everything, and
  its guarantee did not hold on held-out splits. It is reported, not used.

### 4.7 Controllers: pipeline and investigator agent
Both controllers are LangGraph state graphs whose nodes are our own code.
- **Pipeline:** search_and_draft_1 → check → [search_and_draft_2 → check] → finish. The second search re-searches the weak
  claims with BM25 and fixed hybrid fusion (k = 8).
- **Investigator agent (ReAct):** warm_start → plan ⇄ act → write_and_check → finish | decline. A JSON-constrained planner
  (the same LLM) chooses one tool per step:
  - search (with a strategy);
  - investigate (decomposition);
  - read;
  - calculate (refuses numbers not found in the evidence);
  - compare;
  - answer, or decline.

  Budget: 6 tool steps and 2 answers. TriGate is the stopping rule, and its reasons are fed back to the planner.
- **Warm start:** the agent begins with the pipeline's first search and draft, and plans only when TriGate asks for more
  evidence. A cold-start agent answered too few questions (§6.6).

### 4.8 Resource-constrained optimisation and model selection (G)
All experiments ran on a Mac mini M6 (16 GB, Apple MPS). Quality numbers use the 19 dev questions; these were run before the
author's check of the questions, which then confirmed all 69 unchanged.

| item | experiment | finding | decision |
|---|---|---|---|
| chunk size | 200 vs 400 words at equal text budget (G1/G2) | 10 × 200 w coverage 0.74 (1,582 tokens) vs 5 × 400 w 0.71 (1,285 tokens); no size wins at equal budget | 200 words, 40 overlap |
| retrieval depth | k = 1…20 (G2) | coverage 0.08 → 0.74 at k = 10, 0.79 at k = 20 for twice the text | 10 candidates ranked, 6 passages to the writer |
| exact vs approximate | own IVF vs flat (G3) | 4,579 vectors: flat 0.041 ms, IVF nprobe 16 recall 0.92; IVF pays off from ~10⁵ vectors | exact flat search |
| embedding model | MiniLM / bge-small / bge-base (G6) | alone bge-base best (Hit@5 0.33 vs 0.28 / 0.17); inside the hybrid no measurable difference; bge-base 2× storage, 9× encode time | bge-small |
| context length, latency | 3/6/10 passages × 200/400 words (G4) | 6 × 200 w: 12.5 s, verified 0.67, supported 0.85; 10 passages no better | 6 passages × 200 words |
| model size | gemma3 1B / 4B / 12B (G7) | 1B ignores citations; 4B 2.3 GB, 2.2 s, numbers 0.73; 12B 7.2 GB, numbers 0.84; on test 12B clearly better (§6.3) | 12B for quality, 4B where speed matters |
| LSA dimensions | 50…800 (G5) | no consistent trend (noise with 18 questions) | 200 |

Final configuration: 200-word chunks; router "auto" (BM25 + bge-small dense + structured + LSA 0.5) with weighted RRF and
recency fusion; exact vector search; 6 passages; gemma3:12b at temperature 0 (4B as the fast option); TriGate balanced;
pipeline or agent with warm start (the app default is the agent).

## 5. Evaluation methodology

- **Evaluation set.** 69 distinct questions (50 test, 19 dev; split stratified by type with a fixed seed **before** checking).
  Each has a reference answer, type, answerability, contradiction label and verbatim evidence quotes mapped to chunk ids.
  - Types on test: numeric 12, contradiction 12, temporal 6, exact 4, relationship 4, semantic 4, multi-hop 4, unanswerable 4
    (+1 unanswerable among the others).
  - Drafted with AI help, then **all 69 checked by the author** against the source quotes.
  - Test questions were never used for training or tuning; dev was used for thresholds and weights only.
- **Separation from training data.** TriGate, PoolRank and the fine-tuned models were trained on automatically generated data
  from the corpus. Leak filters removed overlaps with the 69 questions.
- **Metrics.**
  - Retrieval: Hit@k, MRR, nDCG@10, EvidenceCoverage@10, AllEvidence@10.
  - Answers: number recall and term recall (declines count 0), "all numbers right", false abstention, unanswerables declined.
  - **Blind manual grading** by the author: 175 distinct answers from 7 systems, shuffled with the system hidden, graded
    y / p / n; declines and answers to unanswerable questions scored automatically.
  - Runtime: median seconds.
- **Statistics.** Bootstrap 95% CIs (10,000 resamples, seed 0) and paired bootstrap for differences.
- **Protocol.** Code frozen by sha256 before dev and test runs (`experiments/frozen/`). Every later look at the test set is
  disclosed in the result documents.

## 6. Results

### 6.1 Retrieval (B), 45 answerable test questions
| strategy | Hit@5 | MRR | nDCG@10 | EvidenceCov@10 |
|---|---|---|---|---|
| BM25 (from scratch) | 0.56 | **0.43** | **0.40** | **0.55** |
| dense (bge-small) | 0.31 | 0.22 | 0.21 | 0.34 |
| LSA (200 dims) | 0.38 | 0.21 | 0.21 | 0.35 |
| structured | 0.27 | 0.14 | 0.15 | 0.27 |
| hybrid (fixed RRF) | 0.44 | 0.30 | 0.27 | 0.44 |
| **router (auto)** | **0.56** | 0.35 | 0.32 | 0.47 |

- The router beats dense, LSA and structured: +0.14 to +0.21 MRR, CIs exclude 0.
- It is level with fixed hybrid fusion: +0.06, CI includes 0.
- It **does not beat BM25 alone**: −0.08, CI [−0.23, +0.08].
- **Ablation, query expansion off:** router MRR 0.35 → 0.31 (not significant).
- 400-word chunks raise MRR to 0.42 but read about 50% more text.

### 6.2 End-to-end baselines (first test run, automatic proxies)
| system | number recall | all numbers right | false abstention | unanswerables declined | median s |
|---|---|---|---|---|---|
| LLM alone (4B, no documents) | 0.00 | 0.00 | 0.96 | 5/5 | 1.6 |
| basic RAG, dense top-6 (4B) | 0.41 | 0.26 | 0.22 | 4/5 | 2.3 |
| full system, first version (4B) | 0.32 | 0.23 | 0.47 | 4/5 | 4.1 |
| full system, first version (12B) | 0.58 | 0.45 | 0.18 | 2/5 | 14.5 |
| **TriGate balanced pipeline (12B)** | 0.53 | 0.41 | 0.24 | **5/5** | 16.3 |

- The LLM alone cannot do the task.
- With 4B, the first verifier cost too much coverage. Part of this was a bug: short answers produced no claims and were
  rejected unchecked; the bug is fixed.
- TriGate trades a little recall for declining all unanswerable questions.

### 6.3 Manual blind grading (test, 45 answerable questions; y = 1, partly = 0.5, wrong or declined = 0)
| system | score (95% CI) | fully correct | answered | wrong among answered | unanswerables declined |
|---|---|---|---|---|---|
| **pipeline, TriGate balanced, 12B** | **0.60** (0.47–0.72) | 22 | 34 | 2 | 5/5 |
| agent, warm start, 12B (app default) | 0.56 (0.42–0.69) | 21 | 32 | 3 | 5/5 |
| first full system, 12B | 0.67 (0.54–0.78) | 25 | 37 | 2 | 2/5 |
| pipeline, TriGate balanced, 4B | 0.43 (0.31–0.56) | 14 | 28 | 3 | 4/5 |
| agent, warm start, 4B | 0.46 (0.33–0.58) | 15 | 30 | 4 | 4/5 |
| first full system, 4B | 0.39 (0.27–0.52) | 13 | 24 | 2 | 4/5 |
| basic RAG, 4B | 0.47 (0.34–0.59) | 14 | 35 | **7** | 4/5 |

Paired differences on the same questions:
- **12B vs 4B (pipeline): +0.17, CI +0.07..+0.28.** This is the clearest effect.
- Pipeline vs agent (12B): +0.04, CI −0.04..+0.13.
- Pipeline vs basic RAG (4B): −0.03, CI −0.19..+0.12. The score is similar, but basic RAG shows 7 wrong answers vs 3: verification
  trades coverage for fewer wrong answers.
- The manual ranking agrees with the automatic number recall.

### 6.4 Verifier evaluated independently (F): 253 claims (98 correct, 155 with one controlled error)
| system | precision | errors caught | F1 | false alarms on correct claims |
|---|---|---|---|---|
| our verifier (numbers + entities + periods + NLI) | 0.86 | **0.90** | 0.88 | 22/98 |
| NLI only | 0.81 | 0.92 | 0.86 | 33/98 |
| numbers only | 0.88 | 0.59 | 0.71 | 12/98 |
| LLM self-check (12B yes/no) | **0.97** | 0.84 | **0.90** | **4/98** |

The rule-based verifier catches more errors, while the self-check raises fewer false alarms. This motivated TriGate, which
combines both.

**TriGate on the calibration bank (12B, mean of 200 group splits):**
- wrong among shown answers: **0.195** (no gate 0.467, self-check only 0.414, three-checks-agree 0.269);
- correct answers: 0.52;
- unanswerables declined: 0.92;
- stage-1 AUROC 0.912 (answer self-check alone 0.787).

On the test set TriGate is about equal to the bug-fixed first verifier. The bank gains did not transfer; the clear gain is
5/5 unanswerables declined.

### 6.5 Combined evidence (D), 8 dev questions with 2+ evidence items
The writer receives all evidence, all but one item, or one item only, padded to the same number of passages. In the strict
variant the filler passages may not contain the reference's numbers.

| | all evidence | best single item | mean with one item removed | difference (CI) | questions that need the combination |
|---|---|---|---|---|---|
| **12B, strict** | **0.73** | 0.52 | 0.51 | **+0.21 (+0.06..+0.35)** | **5/8** |
| 12B, normal | 0.79 | 0.71 | 0.64 | +0.08 (−0.02..+0.22) | 2/8 |
| 4B, strict | 0.48 | 0.46 | 0.42 | +0.02 | 1/8 |

With 12B the answer depends on combining evidence. 4B does not combine evidence reliably. In the normal variant, one passage
is often enough, because the corpus repeats facts across documents. On test, decomposition split 6 of 20 multi-evidence
questions and retrieved all evidence for 1/6 (single search 0/6): retrieval-level evidence for D remains weak.

### 6.6 Agent vs pipeline
- **Warm start.** The warm start fixed the cold-start agent's main problem. On test, 12B answered 32/45 questions instead of
  24/45, about twice as fast.
- **Where the two differ.** On questions TriGate accepts at stage 1, agent and pipeline are identical. On the questions it
  sends back, the agent was worse than the fixed second search for 12B (summed number recall 4.40 vs 6.67) and better for 4B
  (4.80 vs 3.53); on dev the opposite.
- **Larger sample.** On 160 bank questions per model, the fixed second search is right more often (12B 0.29 vs 0.15).
- **Conclusion.** There is no reliable gain from agentic re-investigation on this data. The agent is kept as the app default
  for its transparent investigation trace; the pipeline is the measured best.

### 6.7 Contradiction typing (E)
| test set | accuracy (6 labels) | real contradictions found | false contradictions |
|---|---|---|---|
| 21 natural pairs from the evaluation questions (labels checked by the author) | **0.81** | 4/5 | 0/16 |
| 60 blind pairs (labels drafted independently, no real contradiction among them) | 0.14 | – | 6 |

Most blind-set errors are different_period → different_scope, a label-convention difference. The plan-update rule (§7)
reduced false contradictions on the blind set from 9 to 6.

## 7. Failure analysis
| # | failure | evidence | cause | action |
|---|---|---|---|---|
| 1 | router does not beat BM25 | test MRR 0.35 vs 0.43; exact-term questions 0.37 vs 0.75 | test questions use exact financial wording; dense retrieval is period-blind | reported; candidate fix: route exact-term questions to BM25 only |
| 2 | search misses dominate | of answerable bank questions both paths got wrong, 42 had no passage with the answer in any prompt (writer misses: 11–20) | the passage with the answer never reaches the writer | PoolRank built (§8); not adopted |
| 3 | outdated fact accepted | demo: "when was gta 6 released" → "May 26, 2026", accepted at P = 0.82; correct: November 19, 2026 | no period → no time filter; 4 of 6 passages were May-2025 news; TriGate checks support, not whether a newer source supersedes it | recency fusion + newest-source rule (dev 12B number recall 0.525 → 0.635; 4B 0.431 → 0.411); plan restated later = different period |
| 4 | short answers rejected unchecked | 10/50 test drafts (4B) | sentences under 8 letters produced no claims | fixed in TriGate's claim splitter |
| 5 | wrong table column | e.g. total liabilities taken from the wrong row or year | near-identical tables in quarterly reports | TriGate column/row clues |
| 6 | 4B cannot combine evidence | §6.5 | small model | 12B for multi-document questions |
| 7 | money/percent relations partly wrong | 3/30 fully correct | ranges cut to one bound, units and scope lost | reported; relations are not used as answer evidence |
| 8 | agent loop crash | 19 test questions into the first run | a refused forced answer was forced again | budget always ends the question; regression test |
| 9 | slow on the demo laptop | first look on MacBook Air: 12B answers 66–255 s (Mac mini 20–45 s) | fanless, single loaded model | to be measured; 4B or pipeline for live demos |

## 8. Unexpected results and negative results
1. **Fine-tuned models did not transfer.** Intent, PeriodTwin and ScopeTwin all beat their baselines on held-out data from
   their training distribution (templates or synthetic edits) and lost to rules on realistic data. Synthetic training data
   teaches the generator's patterns, not the documents' variation.
2. **PoolRank (learned passage picker).** It raised the share of second-stage prompts that contain the answer from 0.67 to
   0.88 on the bank (out-of-fold, CI +0.17..+0.26), and the 12B draft accuracy there from 0.29 to 0.54. On the test set it was
   slightly worse (12B number recall 0.532 → 0.479), because it learned the bank's XBRL template questions. It is off by
   default.
3. **TriGate's bank gains did not transfer** to the test set; its certified strict mode did not hold its guarantee.
4. **The router does not beat BM25 alone** on test, although it did on dev.
5. **The wording of a question changes retrieval.** "When was GTA VI released?" is accepted at once (P = 0.93); "when was gta
   6 released" needed a second search.

## 9. Limitations
- **Test set size.** 50 test questions give wide CIs; differences below about 0.1 are not reliable. Each fact has one
  reference source, so a correct passage from another document counts as a retrieval miss.
- **Who checked what.** Questions, reference answers and quotes were drafted with AI help and checked by the author against
  the quotes, not by re-reading every document; one grader did the manual grading.
- **Repeated test use.** The test set was used more than once (TriGate, agent, PoolRank runs); every look is disclosed, and no
  setting was changed because of test results except where stated.
- **Machine.** G-experiment quality numbers are on dev; all timings are from the Mac mini. The demo laptop is slower and not
  systematically measured.
- **Legal.** The IR and news texts are used under a research exception; confirmation of its applicability is pending, and the
  texts are not redistributed.
- **Detection gaps.** The contradiction checker is weak on independently labelled pairs. TriGate cannot recognise "supported
  but superseded" facts by itself; only the recency fusion and the writer rule address it.

## 10. Recommendations and conclusions
**Recommended configuration:** gemma3:12b, pipeline with TriGate balanced (best measured score); the agent with warm start
where an investigation trace is wanted; 4B only where speed matters more than correctness; 200-word chunks, exact vector
search, bge-small, 6 passages.

**Next steps, ordered by expected value:**
1. **Better retrieval for the second search.** A learned picker trained on realistic, LLM-written questions over news and
   narrative passages rather than XBRL templates.
2. **A "superseded" clue in TriGate.** A newer passage that states a different value for the same slot should block acceptance.
3. **Route exact-term questions to BM25.** Evaluated on a fresh test set.
4. **More test questions with several acceptable sources per fact**, and a second grader.
5. **Systematic latency and memory measurement on the demo laptop.**

**Conclusion.** The system meets every requirement of the brief:
- several formats with classification, de-duplication, entities, relations and incremental indexing;
- four retrievers with automatic combination and BM25 from scratch;
- six NLU tasks with three fine-tuned transformers and baselines;
- multi-step decomposition whose answers depend on combined evidence (12B);
- typed contradictions and a ledger that keeps facts, inferences, conflicts, gaps and uncertainty apart;
- a calibrated, independently evaluated verifier that searches again or declines;
- measured resource trade-offs.

Its most valuable property is not a high score but the refusal to show unproven answers, with all 5 unanswerable test
questions declined (12B), together with an honest record of what did not work.

---

## References
- Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I., & Lei, L. (2021). *Learn then Test: Calibrating predictive algorithms to achieve risk control.* arXiv:2110.01052.
- Broder, A. Z. (1997). On the resemblance and containment of documents. *Compression and Complexity of Sequences*.
- Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *SIGIR 2009*.
- Deerwester, S., Dumais, S. T., Furnas, G. W., Landauer, T. K., & Harshman, R. (1990). Indexing by latent semantic analysis. *JASIS* 41(6).
- Gemma Team (2025). *Gemma 3 Technical Report.* Google DeepMind.
- He, P., Gao, J., & Chen, W. (2021). *DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing.* arXiv:2111.09543.
- Hu, E. J., Shen, Y., Wallis, P., et al. (2021). *LoRA: Low-rank adaptation of large language models.* arXiv:2106.09685.
- Lane, H., Howard, C., & Hapke, H. M. (2019). *Natural Language Processing in Action.* Manning.
- Oord, A. van den, Li, Y., & Vinyals, O. (2018). *Representation learning with contrastive predictive coding.* arXiv:1807.03748.
- Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in Information Retrieval* 3(4).
- Smith, R. (2007). An overview of the Tesseract OCR engine. *ICDAR 2007*.
- Vajjala, S., Majumder, B., Gupta, A., & Surana, H. (2020). *Practical Natural Language Processing.* O'Reilly.
- Xiao, S., Liu, Z., Zhang, P., & Muennighoff, N. (2023). *C-Pack: Packaged resources to advance general Chinese embedding* (BGE models). arXiv:2309.07597.
- Yao, S., Zhao, J., Yu, D., et al. (2023). *ReAct: Synergizing reasoning and acting in language models.* ICLR 2023.
- Software: FastAPI, LangGraph, scikit-learn, PyTorch, Hugging Face transformers / sentence-transformers, Ollama, Tesseract.

## Appendix A. Reproducibility
Installation, configuration and a command for every result: `README.md`. Data access and rebuild: `DATASET.md`.
Requirement-by-requirement evidence: `docs/Requirements_check.md`. Code map: `docs/CODE_TOUR.md`. Offline tests: 158.

## Appendix B. AI usage
The project was developed with substantial help from an AI coding assistant. Tools, significant prompts, generated
components, verification steps and corrections are documented in `docs/AI_USAGE_LOG.md` and summarised in
`docs/AI_USAGE_DECLARATION.md`.

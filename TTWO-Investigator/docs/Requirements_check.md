# Requirements check against the official brief (2026-12-14)

Source: `~/Downloads/NLP_Examination_WS2026.pdf` (4 pages), read sentence by sentence. Each requirement
sentence is listed with where the project meets it. Technical report and AI usage declaration are left
out on purpose (Anuj: written later).

Legend: **OK** = built and measured. **WEAK** = built, but the evidence is thin or the measured quality is
poor (an examiner can attack it). **MISSING** = not done.

## 2. Assignment
| requirement | status | where |
|---|---|---|
| functioning NLP application in Python | OK | `src/ttwo/`, app `python -m ttwo.app.server`; runs on Mac mini and MacBook (152/153 tests) |
| "a conventional chatbot or a basic RAG pipeline alone is insufficient" | OK | router over 4 retrievers, decomposition, TriGate verify/retry/abstain, contradiction typing, agent; basic RAG is a measured baseline (`docs/Final_test_results.md`) |

## 3. Domain and dataset
| requirement | status | where |
|---|---|---|
| one domain | OK | financial intelligence, Take-Two Interactive |
| own legally usable dataset | **WEAK** | 131 docs, snapshot `f8bea7c6d220`. SEC verified. IR PDFs saved by hand; use in the LLM pipeline relies on German UrhG s.60d, **"to be confirmed with the professor" still open** (`docs/SOURCES.md` S3). News PDFs saved by hand, URL list only |
| provenance, scope, limitations documented | OK | `docs/SOURCES.md`, `docs/SCOPE.md` (limitations section), provenance record on every document |
| no confidential / identifiable personal data | OK | executives only (public statements); no usernames |

## 4A. Intelligent document processing
| requirement | status | where |
|---|---|---|
| at least three formats or source types | OK | HTML (SEC iXBRL), PDF (IR + news, OCR for image pages), TXT; XBRL JSON; sources SEC / IR / news; upload takes PDF/HTML/TXT |
| automatic document classification | OK | `ingest/classify.py`, TF-IDF+LR macro-F1 0.987 vs rules 0.970 vs majority 0.044; used on every upload |
| duplicate and near-duplicate detection | OK | `ingest/dedup.py` MinHash+LSH from scratch; LSH 125/125 pairs vs brute force; copy detection 10/10 (small reference set) |
| named entity extraction | OK (no accuracy number) | `ingest/entities.py` gazetteer NER (140 subsidiaries from 10-K Ex. 21.1); 92 curated gazetteer rows still `draft` |
| relationship extraction | OK, quality measured (2026-12-14) | graded by Anuj, 50 random relations (`experiments/results/a_relations_manual_check.json`): fully correct 0.40 [0.26, 0.54], at least partly 0.90; roles 10/10, release dates 7/10, money/percent values 3/30 fully right (23 partly: ranges cut to one bound, lost units, missing scope or period) |
| metadata management | OK | provenance fields, doc type, reported period, snapshot manifest; edit metadata on upload (`live.set_metadata`) |
| incremental addition without rebuilding | OK | `app/live.py`: upload added in memory to BM25, LSA (fold-in), dense, relation index; saved and reloaded at start; test `test_structured_add_doc_equals_build` |
| justify preprocessing and representation | OK (for report) | clean_v1..v3, 200-word chunks (G1/G2), reasons in AI log |

## 4B. Adaptive retrieval engine
| requirement | status | where |
|---|---|---|
| at least three approaches incl. lexical and semantic | OK | BM25, dense (bge-small), LSA, structured entity/relation index |
| automatic selection / combination by query characteristics | OK | `retrieval/router.py` (features -> weights, weighted RRF, reasons shown in UI); recency fusion 2026-12-14 |
| exact, semantic, temporal, relationship queries | OK / **WEAK** quality | all 4 types in the test set (4/4/6/4 questions); router MRR per type on test: exact 0.37 (BM25 0.75), semantic 0.04 (BM25 0.43): the router chooses badly on these types (n = 4 each) |
| one algorithm from scratch + maths | OK | BM25 (`retrieval/bm25.py`), also LSA, IVF, MinHash, LoRA from scratch |

## 4C. Transformer-based language understanding
| requirement | status | where |
|---|---|---|
| at least three tasks | OK | intent classification, NLI, contradiction detection, semantic similarity, NER, relation extraction |
| train / fine-tune at least one transformer | OK | intent (bge-small fine-tuned), PeriodTwin (LoRA bge-small), ScopeTwin (DeBERTa NLI, 7-way); 3 seeds |
| compare against a baseline | OK | intent vs TF-IDF+LR and rules (fine-tuned 0.83 test / 0.57 OOD vs TF-IDF 0.55 / 0.46, rules 0.93 / 0.61); ScopeTwin vs rules and zero-shot; PeriodTwin vs frozen |
| justify architecture | OK (for report) | reasons in `docs/ScopeTwin_results.md`, `docs/PeriodTwin_results.md` |
| note | | intent OOD labels are `DRAFT` (not checked); rules still beat the fine-tuned intent model out of distribution, so the router uses the rules (honest negative result) |

## 4D. Multi-step information retrieval
| requirement | status | where |
|---|---|---|
| questions needing several documents and several retrievals | OK | `reasoning/decompose.py`, `reasoning/investigate.py`; 20 test questions with 2+ evidence items |
| decompose, retrieve intermediate evidence, combine | OK | chain / compare / timeline patterns, ledger with computed values |
| **demonstrate** the answer depends on the combined evidence | OK for 12B (2026-12-14) | `docs/D_combined_evidence_results.md`: take-one-evidence-away on 8 dev questions, 12B strict ALL 0.73 vs best single item 0.52 (+0.21, CI +0.06..+0.35), 5/8 depend; 4B does not combine reliably. Earlier:  shown by construction + unit test (remove one step's evidence -> inferred answer becomes "missing") and examples (CFO chain, GTA VI vs GTA V = 4.74x). On test, decomposition split only 6/20 questions and found all evidence for 1/6 (single search 0/6): **no measured answer-level demonstration** |

## 4E. Contradiction and evidence intelligence
| requirement | status | where |
|---|---|---|
| identify conflicting statements; tell apart period / entity / scope / terminology | OK with limits (2026-12-14) | 21 natural pairs, labels checked by Anuj (2 changed): 6-way accuracy 0.81, real contradictions found 4/5, false contradictions 0/16 (`e_contradiction_checked21.json`; pairs and rules both by Claude, so optimistic). Blind 60 (independent, other label convention, no real contradictions): 0.137, 6 false contradictions. Plan-update fix: a restated plan is a different period |
| supported / conflicting / inferred / missing / uncertainty shown separately | OK | app ledger sections; "accepted, unsure" and TriGate P(correct) for uncertainty (2026-12-14) |
| source references for factual claims | OK | [n] citations, every claim linked to its passage |

## 4F. Self-evaluating response generation
| requirement | status | where |
|---|---|---|
| check claims supported, missing info, retry or abstain | OK | TriGate (calibrated LR over rule checks, NLI, position clues, self-check logit, agreement) -> accept / retry / abstain |
| not only "ask the LLM if correct" | OK | self-check is one feature of several; compared alone as a baseline |
| evaluate the verifier independently | OK | `f_verifier_test.json` (253 claims, P/R/F1 vs NLI-only, numbers-only, LLM self-check); `docs/TriGate_results.md` |

## 4G. Resource-constrained optimisation
| requirement | status | where |
|---|---|---|
| model size | OK | G7 gemma3 1B/4B/12B (dev, file labelled DRAFT because it ran before the questions were checked) + end-to-end 4B vs 12B on test |
| chunk size, retrieval depth | OK | G1/G2 (test) |
| embedding model | OK | G6 bge-small / MiniLM / bge-base (test) |
| exact vs approximate indexing | OK | G3 flat vs IVF |
| context length, generation latency | OK (dev only) | G4 (dev, labelled DRAFT) |
| trade-offs + final configuration justified by measurements | OK | `docs/G_experiments.md`, `docs/Final_test_results.md` section G |
| appropriate for available hardware | **WEAK** | everything measured on the Mac mini only; MacBook (demo machine) not measured. First laptop look: 12B answers took 66-255 s |

## 5. Evaluation
| requirement | status | where |
|---|---|---|
| at least 50 distinct test queries | OK | 50 test (+19 dev) |
| independently verified reference answers + source evidence | OK | all 69 checked by Anuj against verbatim quotes (`eval/drafts/queries_check_anuj_2026-12-12.csv`) |
| separate from training and tuning | OK | dev for tuning, test frozen; bank/synthetic data for training; further looks at test disclosed |
| quantitative retrieval metrics | OK | Hit@k, MRR, nDCG, EvidenceCoverage with CIs |
| answer-quality metrics | OK (2026-12-14) | automatic proxies + blind manual grading by Anuj of 175 answers (`docs/Manual_grading_results.md`): pipeline 12B 0.60, agent 12B 0.56, 4B 0.43-0.46, basic RAG 4B 0.47 (7 wrong shown vs 3); 12B vs 4B +0.17 (CI excludes 0) |
| baseline comparisons | OK | LLM alone, basic RAG, BM25 alone, verifier baselines |
| runtime measurements | OK (mini) | median seconds per system; laptop missing |
| critical failure analysis | OK | `docs/Final_test_results.md` failure table + PoolRank/agent negative results |
| at least one ablation | OK | query expansion off; ScopeTwin arms; PeriodTwin negatives; recency off switch |
| explain unexpected results and limitations | OK | limitations sections in every results doc |

## 6. Deliverables (report and AI declaration excluded)
| requirement | status | where |
|---|---|---|
| app: upload new documents | OK (mini), laptop not yet tried | Intake screen |
| app: submit unseen queries | OK | Desk, tested on laptop |
| app: inspect evidence | OK | Case + Analyst, tested on laptop |
| app: compare retrieval strategies | OK (mini), laptop not yet tried | Compare screen |
| complete source code | OK | `src/`, `experiments/`, `tests/` |
| model configuration | OK | configs inside every result JSON, `experiments/frozen/`, `scripts/setup_mac.sh` pins model revisions and Ollama digests |
| dependency specification | OK | `requirements.txt`, `requirements-lock.txt`, `pyproject.toml` |
| **reproducible execution instructions** | **MISSING** | `README.md` is outdated: it still says "Phase 0 - nothing here is evaluated yet", starts with `pip install`, and has no command list for reproducing the results |
| dataset or lawful access instructions | **WEAK** | URL lists exist (`configs/sources/take_two_ir_links.csv`, `news_links.csv`); no single "how to rebuild the corpus" guide; what is handed to the examiner (data zip vs links) not decided |
| evaluation queries, verified ground truth, results | OK | `eval/drafts/queries_draft.jsonl` (status checked; the folder name "drafts" is misleading), `experiments/results/` |

## 6. AI use rules
| requirement | status |
|---|---|
| cite external resources, identify AI-assisted work | OK in the log; goes into report / declaration |
| understand and explain frameworks | oral-exam preparation (LangGraph, sklearn, transformers, Ollama) |
| no fabricated results or unverified references | OK: every number has a script, config and seed; corrections logged |

# Code tour – where every part of the architecture lives in the code

Open this file in VS Code with **Cmd+Shift+V** (preview). Every link opens the file at the right line
(Cmd+click in the editor, or a normal click in the preview). The order follows the architecture diagram
(`docs/architecture/architecture.pdf`) and the query flow (`docs/architecture/query_flow.pdf`).

All code is in `src/ttwo/` (one folder per part). Tests are in `tests/`, experiments in `experiments/`.

---

## 0. The 5 files to show first (if she says "show me the code")

| what | file | why it is impressive |
|---|---|---|
| BM25 written from scratch, with the formula | [bm25.py:8](../src/ttwo/retrieval/bm25.py#L8) · scoring [bm25.py:75](../src/ttwo/retrieval/bm25.py#L75) | requirement B: own algorithm + maths |
| router: question features → weights | [router.py:58](../src/ttwo/retrieval/router.py#L58) · RRF [router.py:145](../src/ttwo/retrieval/router.py#L145) | requirement B: automatic selection |
| TriGate: accept / search again / decline | [trigate.py:119](../src/ttwo/gate/trigate.py#L119) · decision [trigate.py:134](../src/ttwo/gate/trigate.py#L134) | requirement F: verification |
| the agent (LangGraph) | [agent.py:105](../src/ttwo/agent/agent.py#L105) · graph [agent.py:283](../src/ttwo/agent/agent.py#L283) | the investigator agent |
| contradiction typing | [contradiction.py:59](../src/ttwo/evidence/contradiction.py#L59) | requirement E |

---

## 1. Getting documents (`src/ttwo/collect/`)
| block in the diagram | code |
|---|---|
| provenance record on every document | [common.py:27](../src/ttwo/collect/common.py#L27) `ProvenanceDoc` (url, dates, licence, sha256) |
| SEC collector (submissions API, ≤ 10 req/s) | [sec_edgar.py:111](../src/ttwo/collect/sec_edgar.py#L111) `list_filings` · run: [sec_edgar.py:182](../src/ttwo/collect/sec_edgar.py#L182) |
| local PDFs / HTML / TXT, OCR check | [inbox.py:49](../src/ttwo/collect/inbox.py#L49) |

## 2. Document processing (`src/ttwo/ingest/`)
| block | code |
|---|---|
| extract + clean | [clean.py:224](../src/ttwo/ingest/clean.py#L224) `clean_doc` |
| classify (9 types, TF-IDF + logistic regression; keyword rules as baseline) | [classify.py:53](../src/ttwo/ingest/classify.py#L53) · rules [classify.py:58](../src/ttwo/ingest/classify.py#L58) |
| near-duplicates: shingles → MinHash → LSH | [dedup.py:54](../src/ttwo/ingest/dedup.py#L54) · [dedup.py:75](../src/ttwo/ingest/dedup.py#L75) · index [dedup.py:100](../src/ttwo/ingest/dedup.py#L100) |
| NER (gazetteer, alias linking, money/dates/periods) | [entities.py:116](../src/ttwo/ingest/entities.py#L116) · [entities.py:216](../src/ttwo/ingest/entities.py#L216) |
| relations (metric_value, release_date, has_role) | [relations.py:195](../src/ttwo/ingest/relations.py#L195) |
| chunks (200 words, 40 overlap) | [chunk.py:47](../src/ttwo/ingest/chunk.py#L47) |
| frozen snapshot (hash manifest) | [snapshot.py:121](../src/ttwo/snapshot.py#L121) |

## 3. Indexes and retrieval (`src/ttwo/retrieval/`)
| block | code |
|---|---|
| **BM25 from scratch**: formula in the docstring, IDF, scoring, incremental add | [bm25.py:8](../src/ttwo/retrieval/bm25.py#L8) · class [bm25.py:50](../src/ttwo/retrieval/bm25.py#L50) · add [bm25.py:66](../src/ttwo/retrieval/bm25.py#L66) · idf [bm25.py:75](../src/ttwo/retrieval/bm25.py#L75) · scores [bm25.py:79](../src/ttwo/retrieval/bm25.py#L79) |
| dense vectors (bge-small, cosine = matrix × query) | [dense.py:53](../src/ttwo/retrieval/dense.py#L53) · search [dense.py:97](../src/ttwo/retrieval/dense.py#L97) |
| LSA (TF-IDF → truncated SVD) | [lsa.py:27](../src/ttwo/retrieval/lsa.py#L27) · add (fold-in) [lsa.py:43](../src/ttwo/retrieval/lsa.py#L43) |
| structured index (entities, relations, XBRL facts) | [structured.py:24](../src/ttwo/retrieval/structured.py#L24) · search [structured.py:81](../src/ttwo/retrieval/structured.py#L81) |
| **router**: features → weights + reasons | [router.py:58](../src/ttwo/retrieval/router.py#L58) |
| **RRF fusion**: Σ w / (60 + rank) | [router.py:145](../src/ttwo/retrieval/router.py#L145) |
| time understanding (fiscal year ends 31 March) | [temporal.py:44](../src/ttwo/retrieval/temporal.py#L44) · filter [temporal.py:92](../src/ttwo/retrieval/temporal.py#L92) |
| recency fusion (questions without a period) | [search.py:39](../src/ttwo/retrieval/search.py#L39) |
| the search entry point (runs all four, fuses) | [search.py:48](../src/ttwo/retrieval/search.py#L48) · [search.py:130](../src/ttwo/retrieval/search.py#L130) |

## 4. Multi-step questions (`src/ttwo/reasoning/`)
| block | code |
|---|---|
| decomposition (9 patterns) | [decompose.py:49](../src/ttwo/reasoning/decompose.py#L49) |
| per-step search → combine → ledger | [investigate.py:84](../src/ttwo/reasoning/investigate.py#L84) · run [investigate.py:172](../src/ttwo/reasoning/investigate.py#L172) |

## 5. Writing the answer (`src/ttwo/generation/`)
| block | code |
|---|---|
| writer rules (only numbered passages, [n] citations, INSUFFICIENT EVIDENCE) | [answer.py:13](../src/ttwo/generation/answer.py#L13) `SYSTEM` |
| "newest source wins" note | [answer.py:34](../src/ttwo/generation/answer.py#L34) |
| call to the writer | [answer.py:80](../src/ttwo/generation/answer.py#L80) |
| Ollama client (temperature 0, seed 0, context 4096) | [llm.py:19](../src/ttwo/generation/llm.py#L19) · [llm.py:22](../src/ttwo/generation/llm.py#L22) |

## 6. Checking the answer: TriGate (`src/ttwo/gate/`, `src/ttwo/nlu/`)
| block | code |
|---|---|
| the clues per claim (rules, NLI, LLM yes/no, …) | [signals.py:25](../src/ttwo/gate/signals.py#L25) · [signals.py:91](../src/ttwo/gate/signals.py#L91) |
| table column + period clues | [signals.py:176](../src/ttwo/gate/signals.py#L176) · [signals.py:236](../src/ttwo/gate/signals.py#L236) |
| NLI model (entail / contradict) | [nli.py:29](../src/ttwo/nlu/nli.py#L29) · [nli.py:53](../src/ttwo/nlu/nli.py#L53) |
| logistic regression (fit, predict) | [trigate.py:38](../src/ttwo/gate/trigate.py#L38) · [trigate.py:46](../src/ttwo/gate/trigate.py#L46) |
| **decision: accept / retry / abstain** | [trigate.py:119](../src/ttwo/gate/trigate.py#L119) · [trigate.py:134](../src/ttwo/gate/trigate.py#L134) |
| second search of the pipeline | [run.py:10](../src/ttwo/gate/run.py#L10) · [run.py:22](../src/ttwo/gate/run.py#L22) |
| pipeline graph (LangGraph) | [graph.py:37](../src/ttwo/gate/graph.py#L37) · route [graph.py:57](../src/ttwo/gate/graph.py#L57) |

## 7. The agent (`src/ttwo/agent/`)
| block | code |
|---|---|
| agent class, tool list | [agent.py:49](../src/ttwo/agent/agent.py#L49) · [agent.py:105](../src/ttwo/agent/agent.py#L105) |
| warm start | [agent.py:132](../src/ttwo/agent/agent.py#L132) |
| planner (LLM picks one tool, JSON) | [agent.py:160](../src/ttwo/agent/agent.py#L160) |
| act (run the tool) | [agent.py:171](../src/ttwo/agent/agent.py#L171) |
| write and check (TriGate as stopping rule) | [agent.py:193](../src/ttwo/agent/agent.py#L193) |
| the LangGraph state graph | [agent.py:283](../src/ttwo/agent/agent.py#L283) |
| tools: search, investigate, calculate, compare | [tools.py:58](../src/ttwo/agent/tools.py#L58) · [tools.py:72](../src/ttwo/agent/tools.py#L72) · [tools.py:131](../src/ttwo/agent/tools.py#L131) · [tools.py:158](../src/ttwo/agent/tools.py#L158) |

## 8. Contradictions (`src/ttwo/evidence/`)
| block | code |
|---|---|
| 6 labels, fixed rule order | [contradiction.py:59](../src/ttwo/evidence/contradiction.py#L59) |
| plan update = different period | [contradiction.py:36](../src/ttwo/evidence/contradiction.py#L36) |

## 9. The app (`src/ttwo/app/`)
| block | code |
|---|---|
| server endpoints: ask, compare, contradict, upload | [server.py:235](../src/ttwo/app/server.py#L235) · [server.py:270](../src/ttwo/app/server.py#L270) · [server.py:283](../src/ttwo/app/server.py#L283) · [server.py:301](../src/ttwo/app/server.py#L301) |
| evidence ledger (separate sections) | [view.py:80](../src/ttwo/app/view.py#L80) |
| upload stations, incremental indexing | [live.py:91](../src/ttwo/app/live.py#L91) · [live.py:169](../src/ttwo/app/live.py#L169) |
| web page | [static/app.js](../src/ttwo/app/static/app.js) |

## 10. Training (fine-tuned transformers) and tests
| what | code |
|---|---|
| PeriodTwin: LoRA written from scratch + InfoNCE | [periodtwin_train.py:56](../src/ttwo/train/periodtwin_train.py#L56) |
| ScopeTwin (DeBERTa NLI → 7 labels) | [scopetwin_train.py](../src/ttwo/train/scopetwin_train.py) |
| offline tests (158) | `tests/` – run `.venv/bin/python -m pytest -q` |

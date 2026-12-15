# TTWO Investigator

**An evidence-first multi-document investigation system for financial intelligence on Take-Two Interactive
(NASDAQ: TTWO).** It reads SEC filings, Take-Two investor-relations documents and news articles, answers
questions with a citation for every fact, checks its own answers before showing them, separates supported facts
from inferences, conflicts and missing information, and declines when the documents do not support an answer.

Built for the NLP Examination WS2026 (SRH Hochschule Heidelberg, "Intelligent Multi-Document Investigation
System"). Everything runs locally on a 16 GB Apple-silicon Mac; no cloud service is used.

| | |
|---|---|
| **Technical report** | [`docs/TECHNICAL_REPORT.pdf`](docs/TECHNICAL_REPORT.pdf) (source: [`.md`](docs/TECHNICAL_REPORT.md)) |
| **AI usage declaration** | [`docs/AI_USAGE_DECLARATION.pdf`](docs/AI_USAGE_DECLARATION.pdf) (source: [`.md`](docs/AI_USAGE_DECLARATION.md)) |
| System architecture | [`docs/architecture/architecture.pdf`](docs/architecture/architecture.pdf) |
| What happens when a user asks a question | [`docs/architecture/query_flow.pdf`](docs/architecture/query_flow.pdf) |
| Code tour (every block → file and line) | [`docs/CODE_TOUR.md`](docs/CODE_TOUR.md) |
| Requirement-by-requirement check | [`docs/Requirements_check.md`](docs/Requirements_check.md) |
| AI usage log (tools, prompts, verification, corrections) | [`docs/AI_USAGE_LOG.md`](docs/AI_USAGE_LOG.md) |
| Dataset: sources, preprocessing, access | [`DATASET.md`](DATASET.md) |

---

## 1. What the system does

1. **Document processing** (`src/ttwo/collect`, `src/ttwo/ingest`): collectors with a provenance record per
   document → raw store (append-only, sha256) → cleaning (OCR for scanned PDF pages) → document-type
   classification (TF-IDF + logistic regression, 9 types) → near-duplicate detection (MinHash + LSH) → named
   entities (gazetteer from the 10-K subsidiary list) → relations (metric values, release dates, roles) →
   200-word chunks → frozen, hash-verified snapshot.
2. **Adaptive retrieval** (`src/ttwo/retrieval`): four retrievers – **BM25 implemented from scratch**, dense
   (bge-small-en-v1.5), LSA (TF-IDF + truncated SVD), structured entity/relation index – combined by a **router**
   that sets weights from query characteristics (exact terms, semantic, relationship, metric, time), fiscal-period
   understanding (fiscal year ends 31 March), weighted Reciprocal Rank Fusion and a recency term for questions
   without a period.
3. **Multi-step investigation** (`src/ttwo/reasoning`): decomposition into sub-questions (9 patterns), retrieval per
   step, combination into computed values (difference, % change, chain, timeline).
4. **Grounded generation** (`src/ttwo/generation`): gemma3 (4B or 12B, via Ollama) answers only from numbered
   passages, cites `[n]` after every fact, or says `INSUFFICIENT EVIDENCE`.
5. **Self-checking with TriGate** (`src/ttwo/gate`): every claim is checked against its cited passage (numbers,
   entities, periods, NLI entailment/contradiction, LLM yes/no logit, table-column position, agreement between
   searches); a calibrated logistic regression gives P(correct) → **accept / search again / decline**.
6. **Two controllers, both LangGraph state graphs**: a fixed *pipeline* (one targeted second search) and an
   *investigator agent* (ReAct: an LLM planner chooses search / investigate / read / calculate / compare / answer /
   decline; warm start from the pipeline's first draft; TriGate is the stopping rule) (`src/ttwo/agent`).
7. **Contradiction typing** (`src/ttwo/evidence`): contradiction vs different period / entity / scope /
   terminology / consistent.
8. **Web application** (`src/ttwo/app`): FastAPI + one web page with six views – Desk (ask), Case (answer, sources,
   evidence ledger, analyst trace), Compare (retrieval strategies side by side), Contradictions, Intake (upload
   PDF/HTML/TXT, indexed incrementally without rebuilding), Lab (measured results).

## 2. Requirements

| | |
|---|---|
| Hardware | Apple-silicon Mac, 16 GB RAM (developed on Mac mini M6, demonstrated on MacBook Air M4) |
| OS tools | Homebrew, [Ollama](https://ollama.com) (app), Tesseract (installed by the setup script) |
| Python | 3.12 (created by the setup script with `uv`) |
| Python packages | exact versions in [`requirements-lock.txt`](requirements-lock.txt); ranges in [`requirements.txt`](requirements.txt); package metadata in [`pyproject.toml`](pyproject.toml) |
| Models (downloaded by the setup script, pinned) | `BAAI/bge-small-en-v1.5` rev 5c38ec7c · `cross-encoder/nli-deberta-v3-xsmall` rev a1508764 · `sentence-transformers/all-MiniLM-L6-v2` · `BAAI/bge-base-en-v1.5` (experiments) · Ollama `gemma3:12b` (b92b218582c5), `gemma3:4b` (68ceab7e468a), `gemma3:1b` (97558784bdc9) |
| Disk | about 5 GB for the environment, models and indexes, + 11 GB for the Ollama models |

## 3. Installation

```bash
git clone <this repository> ttwo-investigator
cd ttwo-investigator
bash scripts/setup_mac.sh
```
`setup_mac.sh` installs `uv` and `tesseract` (Homebrew), creates `.venv` with Python 3.12 and the locked
packages, downloads the pinned Hugging Face models into `models/hf/`, pulls the three gemma3 models with Ollama and
runs the offline test suite (`158 passed`). It is safe to run again.

The document data is **not** in this repository (see [`DATASET.md`](DATASET.md)); build it as described there before
running the application on the original corpus.

## 4. Configuration

| variable / file | purpose | default |
|---|---|---|
| `.env` → `TTWO_USER_AGENT="Name email"` | SEC requires a real contact in every request (only for the SEC collector) | none (required for collection) |
| `TTWO_OLLAMA_URL` | Ollama server used for answers | `http://localhost:11434` |
| `TTWO_LIVE_DIR` | folder for uploaded documents and saved cases | `data/live` |
| `TTWO_NO_RECENCY=1` | switches off the recency fusion and the writer's newest-source rule (ablation) | off |
| `scripts/ollama_lowmem.sh` | private Ollama on port 11435 without the RAM prompt cache (needed for 12B on 16 GB) | – |
| `configs/` | source link lists, entity gazetteer, cleaning corrections | – |
| `models/trigate/gate_<llm>.json` | TriGate model per LLM (made by `experiments/trigate_eval.py`) | – |

## 5. Running the application

```bash
./scripts/ollama_lowmem.sh &                      # terminal 1 (or keep it in its own window)
export TTWO_OLLAMA_URL=http://127.0.0.1:11435
.venv/bin/python -m ttwo.app.server               # then open http://127.0.0.1:8000
```
Search, Compare, Contradictions, Intake and Lab work without Ollama; answering needs it.
API documentation: http://127.0.0.1:8000/docs.

Command line:
```bash
.venv/bin/python -m ttwo.gate.ask  "What was Take-Two's goodwill as of March 31, 2025?" --llm gemma3:12b   # pipeline
.venv/bin/python -m ttwo.agent.ask "Which company owns the studio that develops Borderlands, and who is its CEO?" --llm gemma3:12b   # agent
.venv/bin/python -m ttwo.retrieval.search "net bookings fiscal second quarter 2027"   # retrieval only
```

## 6. Reproducing the results

Every result file in `experiments/results/` stores its configuration, seed, snapshot id and code hash; code was
frozen by sha256 before dev/test runs (`experiments/frozen/`). Evaluation questions: `eval/drafts/queries_draft.jsonl`
(69 questions, all checked: 50 test / 19 dev; the folder name is historical).

| requirement | command | result file(s) | summary |
|---|---|---|---|
| A classification | `python experiments/a_doc_classification.py` | `a_doc_classification_*.json` | [AI log](docs/AI_USAGE_LOG.md) |
| B retrieval (+ ablation `--no-expand`, `--chunks w400`) | `python experiments/b_retrieval_eval.py --split test` | `b_retrieval_test_*.json` | [Final_test_results](docs/Final_test_results.md) |
| C intent classifier | `python experiments/c_intent.py` | `c_intent_classification.json` | |
| C ScopeTwin (contradiction NLI) | `bash experiments/scopetwin_runs.sh` then `python experiments/scopetwin_summary.py` | `scopetwin_*.json` | [ScopeTwin_results](docs/ScopeTwin_results.md) |
| C PeriodTwin (LoRA) | `python -m ttwo.train.periodtwin_train --tag twin_s1 --negatives twin --seed 1` (see `experiments/periodtwin_llm_runs.sh`) | `periodtwin_*.json` | [PeriodTwin_results](docs/PeriodTwin_results.md) |
| D multi-step retrieval | `python experiments/d_multistep_eval.py --split test` | `d_multistep_test.json` | [Final_test_results](docs/Final_test_results.md) |
| D combined evidence | `python experiments/d_combined_evidence.py --split dev --llm gemma3:12b --strict` | `d_combined_evidence_*.json` | [D_combined_evidence_results](docs/D_combined_evidence_results.md) |
| E contradictions | `python experiments/e_contradiction.py --checked` · `python experiments/e_contradiction_blind.py` | `e_contradiction_*.json` | [Requirements_check](docs/Requirements_check.md) |
| F verifier | `python experiments/f_verifier_eval.py --split test` | `f_verifier_test.json` | [Final_test_results](docs/Final_test_results.md) |
| F TriGate | `python experiments/trigate_collect.py --llm gemma3:12b` · `trigate_eval.py` · `trigate_test.py --split test` | `trigate_*.json` | [TriGate_results](docs/TriGate_results.md) |
| G resources | `python experiments/g2_depth_chunks.py`, `g3_exact_vs_ivf.py`, `g4_context_latency.py`, `g5_lsa_dims.py`, `g6_embeddings.py`, `g7_llm_size.py` | `g*.json` | [G_experiments](docs/G_experiments.md) |
| end to end + baselines | `python experiments/h_end_to_end_eval.py --split test --llm gemma3:12b` | `h_end_to_end_test_*.json` | [Final_test_results](docs/Final_test_results.md) |
| agent vs pipeline | `python experiments/agent_eval.py --llm gemma3:12b --split test --warm` (and `--system pipeline`) | `agent_test_*.json` | [Agent_results](docs/Agent_results.md) |
| manual grading (blind) | `python eval/build/score_grading.py` | `h_manual_grading_test.json` | [Manual_grading_results](docs/Manual_grading_results.md) |
| PoolRank (negative result) | `python experiments/poolrank_eval.py` | `poolrank_*.json` | [PoolRank_results](docs/PoolRank_results.md) |

Offline tests: `.venv/bin/python -m pytest -q` (158 tests, no network, no Ollama).

### Headline results (50 checked test questions)
- Manual blind grading (score over 45 answerable questions; y = 1, partly = 0.5): **pipeline 12B 0.60**, agent 12B 0.56,
  4B 0.43-0.46, basic RAG 4B 0.47 (but 7 wrong answers shown vs 3); 12B vs 4B **+0.17 (95% CI +0.07..+0.28)**;
  unanswerable questions declined 5/5 (12B).
- Retrieval: router MRR 0.35, BM25 alone 0.43 (router not better than BM25 on test, CI includes 0).
- Combined evidence (dev, 12B): all evidence 0.73 vs best single item 0.52 (+0.21, CI +0.06..+0.35).
- Contradiction typing: 0.81 on 21 natural checked pairs (4/5 contradictions found, 0 false); 0.14 on 60 blind pairs.
- Limitations and negative results (router vs BM25, fine-tuned models that did not transfer, PoolRank, laptop
  speed) are reported in the result documents.

## 7. Project layout

```
src/ttwo/collect/     collectors with provenance (SEC EDGAR, IR files, news, inbox)
src/ttwo/ingest/      cleaning, classification, near-duplicates, NER, relations, chunking
src/ttwo/retrieval/   BM25 (from scratch), dense, LSA, structured index, router, temporal, search
src/ttwo/reasoning/   query decomposition and multi-step investigation
src/ttwo/generation/  grounded writer and Ollama client
src/ttwo/gate/        TriGate signals, model, pipeline graph (LangGraph)
src/ttwo/agent/       investigator agent (LangGraph ReAct) and its tools
src/ttwo/evidence/    claims and contradiction typing
src/ttwo/nlu/         NLI model, intent data
src/ttwo/train/       PeriodTwin (LoRA from scratch) and ScopeTwin training
src/ttwo/app/         FastAPI server, evidence ledger view, live upload, Lab, web page
experiments/          one script per result; results/, logs/, frozen/ (code hashes)
eval/                 evaluation questions and ground truth, grading sheets, blind contradiction pairs
configs/              source link lists, gazetteer, cleaning corrections
docs/                 architecture, code tour, results, requirement check, AI usage log
tests/                offline tests
scripts/              setup and low-memory Ollama
```
There are no notebooks: training ran as Python scripts on the Mac's Apple GPU (MPS).

## 8. AI usage and honesty notes
This project was developed with substantial help from an AI coding assistant (Claude, Anthropic) and uses local
LLMs (gemma3 via Ollama). Every significant AI-generated component, the prompts behind it, how it was verified and
what was corrected is logged in [`docs/AI_USAGE_LOG.md`](docs/AI_USAGE_LOG.md). Evaluation questions were drafted
with AI help and **checked by the author against the source documents**; answer grades, relation checks and
contradiction labels were done by the author. No result in this repository was produced without a script.

## 9. Data rights
SEC EDGAR data is public. Take-Two investor-relations documents and news articles are copyrighted and are not
included as files; see [`DATASET.md`](DATASET.md) for how to obtain them. Excerpts that appear in evaluation files,
grading sheets and result logs are short quotations used for research and evaluation.

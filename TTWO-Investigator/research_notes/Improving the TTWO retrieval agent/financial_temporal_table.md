# Learned methods for temporal, tabular, relation-direction and metric errors in financial document QA (2020-2026)

Scope note: about 15 tool calls (searches and fetches) on 2026-12-13. Numbers marked "verified" were read from the paper's arXiv HTML. Numbers taken only from search-result summaries are marked "(summary)". Papers I know of but did not re-check this session are listed under Gaps with links and no numbers.

## Q1. Financial table+text QA: benchmarks, program generation, small models, agents

### Takeaway
For two-column financial tables, the strongest evidence for small models is supervised fine-tuning on Python-program (PoT) or extractor-reasoner-executor outputs, with arithmetic done by an external executor. At 4-14B this reaches or beats GPT-4 on FinQA/TAT-QA, and about 1,500 training examples get within roughly 3-8 points of full-data training. Most remaining errors are evidence-extraction errors (wrong cell or column), not arithmetic, so the selection step needs explicit training. This matches TTWO failure (2).

### Cited Findings
- **TAT-QA / TAGOP (ACL 2021):** a hybrid table+text QA benchmark built from financial reports. TAGOP (sequence tagging of table cells and text spans, followed by symbolic aggregation operators) scored 50.1 EM / 58.0 F1 on test, against 90.8 F1 for human experts. The best earlier baseline, NumNet+ V2, scored 37.0 EM / 46.9 F1 — [arXiv 2105.07624](https://arxiv.org/abs/2105.07624); EM figure (summary) from [benchmarklist](https://benchmarklist.com/benchmarks/tat_qa/)
- **Program of Thoughts (PoT):** the LLM writes a Python program and an interpreter executes it. It was evaluated on FinQA, ConvFinQA and TAT-QA (mainly with Codex) and averages about a 12% gain over chain-of-thought across datasets (summary) — [arXiv 2211.12588](https://arxiv.org/abs/2211.12588)
- **Fine-tuning smaller LMs for financial QA (2024), verified:**
  - Setup: GPT-4 teacher writes Python programs; students are fine-tuned on them.
  - Training splits: FinQA 6,251, ConvFinQA 2,737, TAT-QA 4,992 (arithmetic subset).
  - Student accuracy (FinQA / ConvFinQA / TAT-QA):
    - Phi-3-mini (3.8B): 73.49 / 76.00 / 90.52
    - Mistral-7B: 76.63 / 76.48 / 88.71
    - Orca-2-13B: 73.75 / 75.77 / 88.86
    - Phi-3-medium (14B): 77.59 / 81.94 / 93.73
    - GPT-4 few-shot PoT: 78.46 / 82.42 / 91.89
  - With 1,500 FinQA samples, students came within about 3-8 points of full-set training.
  - Adding 500 in-style ConvFinQA samples raised ConvFinQA accuracy by more than 25 points.
  - After 1 epoch, entity extraction reached about 90% and the share of executable code rose from 11-57% to 92-99.5%.
  - [arXiv 2408.12337](https://arxiv.org/html/2408.12337v1)
- **TAT-LLM (ICAIF'24), verified:**
  - Method: an Extractor → Reasoner → Executor pipeline. LLaMA-2 is fine-tuned on about 32.7k instances (FinQA 6,251 + TAT-QA 13,215 + TAT-DQA 13,251). Tables are given as markdown, the model outputs a step table, and an external executor computes the equation.
  - Results (FinQA EM / TAT-QA EM-F1 / TAT-DQA EM-F1):
    - TAT-LLM_All 7B: 65.13 / 76.49-85.13 / 71.38-80.24
    - TAT-LLM_All 13B: 71.93 / 77.51-85.95 / 72.22-80.56
    - TAT-LLM_All 70B: 76.81 / 81.42-88.49 / 76.55-83.90
    - GPT-4 zero-shot: 63.91 / 71.92-79.71 / 64.46-72.20
  - Error analysis of 100 TAT-LLM-7B FinQA errors: 71% were Extractor errors (wrong evidence 48%, missed 15%, redundant 8%) and 29% were Reasoner errors (wrong operator 19%, wrong values 10%).
  - Models are public on Hugging Face (next-tat; 7B/13B/70B, LoRA variants).
  - [arXiv 2401.13223](https://arxiv.org/html/2401.13223v3); [HF model card](https://huggingface.co/next-tat/tat-llm-13b-lora/raw/main/README.md)
- **Fin-R1 (2025):** Qwen2.5-7B-Instruct trained with SFT and then GRPO RL on about 60k reasoning traces distilled from DeepSeek-R1 and filtered by an LLM judge. v1 reports ConvFinQA 85.0 and FinQA 76.0 (summary; later versions not checked). Code: SUFE-AIFLM-Lab/Fin-R1 — [arXiv 2503.16252](https://arxiv.org/abs/2503.16252)
- **FinanceBench:** GPT-4-Turbo with a retrieval system answered incorrectly or refused on 81% of questions. Long context helped but is impractical because of latency and document size — [arXiv 2311.11944](https://arxiv.org/abs/2311.11944)
- **DocFinQA:** extends FinQA to full filings, taking average context from under 700 words to about 123k words, and is hard even for the strongest systems. A secondary survey says GPT-4's error rate roughly doubled from FinQA to DocFinQA (not checked in the primary source) — [arXiv 2401.06915](https://arxiv.org/abs/2401.06915); [survey arXiv 2506.12958](https://arxiv.org/pdf/2506.12958)
- **Finance Agent Benchmark (2025):** 537 expert questions (summary) on recent SEC filings, with agents given web search and EDGAR tools. Top models stay below about 50% accuracy, and returns diminish beyond about $1 per question — [arXiv 2508.00828](https://arxiv.org/abs/2508.00828)
- **FinAgentBench (2025), verified:**
  - Data: about 26K examples of two-stage agentic retrieval over S&P 500 filings. Stage 1 ranks document types (10-K, 10-Q, 8-K, earnings call, DEF 14A); stage 2 ranks chunks.
  - Zero-shot results: best document nDCG@5 was about 0.78; chunk nDCG@5 was only 0.35-0.42 (Claude-Sonnet-4: 0.419).
  - Reinforcement fine-tuning of o4-mini raised document nDCG from 0.758 to 0.808 and chunk MRR from 0.526 to 0.587.
  - The paper reports nothing on fiscal-period confusion, and its corpus description is internally inconsistent (35K vs 15K documents).
  - [arXiv 2508.14052](https://arxiv.org/html/2508.14052v4)

### Inferences
- **Fix for TTWO failure (2), column errors:** split the writer into a span/cell Extractor and a separate executor, following TAT-LLM and PoT. LoRA-fine-tune gemma3 4B/12B on auto-generated (table, question, gold cell coordinates, program) triples from the TTWO earnings tables.
  - Train the extractor to output the cell as (row label, column header), with the column header naming the fiscal period, before the value. A deterministic check can then reject any answer whose column header does not match the question's period.
  - The 1,500-sample result in 2408.12337 suggests a few hundred to about 1.5k synthetic examples is a realistic budget on Kaggle.
- **Which models to use:** TAT-LLM-7B LoRA or Fin-R1-7B could serve as drop-in extractors or teachers. Fin-R1 is Qwen-7B, so on a 16 GB Mac it would need Q4 quantization in Ollama. Generalization to TTWO-specific tables is untested.
- **Expected gain:** because 71% of TAT-LLM-7B errors were evidence errors, training effort should target column and cell selection rather than arithmetic.
- **Synthetic hard negatives for tables:** generate questions naming the current-year column, plus contrastive "prior-year" distractor answers, to build preference pairs (DPO) or classifier data for the checker.

### Gaps
- FinQA/FinQANet numbers (about 61% execution accuracy in the original paper) were not re-verified this session — [arXiv 2109.00122](https://arxiv.org/abs/2109.00122). ConvFinQA ([arXiv 2210.03849](https://arxiv.org/abs/2210.03849)) and MultiHiertt ([arXiv 2206.01347](https://arxiv.org/abs/2206.01347)) baselines were not fetched.
- FinAgent and FinRobot were not covered. They are trading and analysis agent frameworks, not cited QA methods, and I found nothing on them that relates to these failure types.
- I found no paper that measures "prior-year column taken instead of current-year" errors specifically. TAT-LLM's "wrong evidence 48%" is the closest proxy.
- No table-serialization ablation (markdown vs row-to-text vs HTML) for 4B models was found in this session.

## Q2. Temporal reasoning in RAG: time-aware retrieval and reranking, temporal-negative training

### Takeaway
Dense retrievers are measurably "period blind": they reward surface date matches and cannot tell before from after. The approaches with evidence behind them are:
- splitting the query into content plus a temporal constraint and scoring time symbolically (MRAG, training-free, helps Llama-3.1-8B by about 5 EM)
- contrastive training with timestamp-perturbed negatives (TimeR4, TempRetriever)
- time-indexed graphs (TG-RAG, +about 19 points correct on earnings-call QA)

The likely explanation for PeriodTwin's mixed results is that a fused or symbolic period signal works better than relying only on the embedding.

### Cited Findings
- **MRAG / TempRAGEval (2024/2025), verified:**
  - Benchmark: 1,000 questions built from TimeQA and SituatedQA, with perturbed temporal constraints (before/after/first/last/as-of) and gold evidence.
  - Failure evidence: Gemma-embedding top-1 answer recall fell from 85.8% to 54.7% under perturbation. Retrievers score highest when query and document share the same year, even a wrong-but-matching date. Contriever and MiniLM cannot separate "before" from "after", and undated passages are penalized.
  - Method: an LLM splits the question into main content and a temporal constraint. Retrieval and reranking run on the content; sentence timestamps are then scored with a symbolic spline function, and the semantic and temporal scores are multiplied.
  - Retrieval: TimeQA evidence recall@5 rose from 66.6 to 74.3; SituatedQA from 45.3 to 59.2.
  - QA: Llama-3.1-8B EM on TimeQA rose from 44.0 (RAG) to 49.2 (MRAG) to 54.2 (Self-MRAG); on SituatedQA from 60.0 to 65.8 to 66.4.
  - [arXiv 2412.15540](https://arxiv.org/html/2412.15540v2)
- **TimeR4 (EMNLP 2024):** a Retrieve-Rewrite-Retrieve-Rerank pipeline that rewrites implicit temporal questions with explicit timestamps. Its retriever is contrastively fine-tuned with timestamp-perturbed negatives. It reports relative gains of 47.8% and 22.5% on two TKGQA datasets (summary; the MultiTQ Hits@1 gain is over a ChatGPT baseline). Code: github.com/qianxinying/TimeR4 — [ACL Anthology 2024.emnlp-main.394](https://aclanthology.org/2024.emnlp-main.394)
- **TempRetriever (2025/26):**
  - Method: fuses a learned temporal embedding with the semantic DPR embedding using four fusion strategies.
  - Negative sampling compared: random, same-year, and different-year negatives.
  - Results: +9.62% over BiTimeBERT and +5.16% over TS-Retriever (summary).
  - A later paper criticizes its dependence on external temporal extractors and the added latency.
  - [arXiv 2502.21024](https://arxiv.org/abs/2502.21024); critique in [arXiv 2601.05549](https://arxiv.org/html/2601.05549v1)
- **TG-RAG "RAG Meets Temporal Graphs" (2025), verified:**
  - Dataset: ECT-QA, built from 480 earnings-call transcripts (24 companies, 2020-2024), with 1,005 specific questions (single-time / multi-time / relative-time; 261 unanswerable).
  - Method: a temporal KG that stores each fact at each time as a separate timestamped edge, plus a year > quarter > month > day time hierarchy. Retrieval combines time-node selection, Personalized PageRank (PPR) and time summaries, and updates are incremental.
  - Correct rate: 0.599, vs NaiveRAG 0.385, GraphRAG 0.405, LightRAG 0.406 and HippoRAG2 0.410. On new 2024 queries: 0.617.
  - Ablation: removing temporal retrieval drops correct rate to 0.382.
  - Indexing cost: 6.3M/7.1M prompt/completion tokens, vs GraphRAG 37.1M/17.7M.
  - Models used: Gemini-2.5-flash-lite for indexing, GPT-4o-mini for QA.
  - [arXiv 2510.13590](https://arxiv.org/html/2510.13590v1)
- **T-GRAG (2025):** a dynamic GraphRAG with time-stamped graphs and temporal query decomposition. It introduces Time-LongQA, built from corporate annual reports, and reports significant gains over RAG and GraphRAG (summary; the PDF could not be parsed, so no numbers) — [arXiv 2508.01680](https://arxiv.org/abs/2508.01680)
- **Other temporal-RAG benchmarks found:** ChronoQA ([arXiv 2508.12282](https://arxiv.org/pdf/2508.12282v1)), TEMPO ([arXiv 2601.09523](https://arxiv.org/pdf/2601.09523)), FRESCO reranker benchmark ([arXiv 2604.14227](https://arxiv.org/pdf/2604.14227)) and TimelyRAG temporal reranker ([arXiv 2609.11572](https://arxiv.org/pdf/2609.11572)). None were read in full.

### Inferences
- **Fix for TTWO failure (1), period confusion:** the strongest low-cost option is MRAG-style decomposition, with no training needed:
  - Parse "Q2 FY2027" into a structured period. TTWO's fiscal year ends March 31, so Q2 FY2027 = July-September 2026.
  - Attach each chunk's period from filing metadata (the 10-Q period of report, or the 8-K exhibit date mapped to fiscal quarter).
  - Multiply the dense or BM25 score by a period-match score.
  - MRAG's finding that dense models reward any matching year explains why FY2026 and FY2027 twins collide.
- **If PeriodTwin is retried:** follow TempRetriever and keep a separate period feature fused with the semantic embedding, rather than forcing bge-small alone to encode it. Train with same-document-type, different-period negatives; that is the "same-year vs different-year" negative choice TempRetriever ablates. Several hundred auto-generated period-specific questions per quarter twin are feasible.
- **Graph option:** TG-RAG is directly relevant, since it was evaluated on earnings calls. Its small-model behavior is unknown because indexing used Gemini-flash-lite. A light version (timestamped metric facts per fiscal quarter, extracted once) may suit gemma3 12B as the extractor.

### Gaps
- No time-aware dense retriever results were found for models as small as bge-small, or for fiscal-calendar (non-calendar-year) periods.
- TimeQA ([arXiv 2108.06314](https://arxiv.org/abs/2108.06314)), SituatedQA ([arXiv 2109.06157](https://arxiv.org/abs/2109.06157)) and TempLAMA / time-prefix training (Dhingra et al., [arXiv 2106.15110](https://arxiv.org/abs/2106.15110)) are relevant background but were not fetched this session, so no numbers are given.
- The T-GRAG and TempRALM numbers were not obtained.

## Q3. Relation direction and event-state (who owns what when)

### Takeaway
I found no benchmark aimed at "seller mistaken for current owner." The relevant learned tools are:
- document-level transaction role tagging, mainly BUSTER (acquired company, selling company, buyer roles from 8-K Exhibit 99.1)
- temporal knowledge graphs that invalidate old edges when ownership changes (Zep/Graphiti bi-temporal edges; TG-RAG timestamped edges)

Fine-tuning a small role tagger on BUSTER-like data and then writing ownership state transitions into a temporal KG is the most evidence-aligned path.

### Cited Findings
- **BUSTER:** a manually annotated, document-level business-transaction entity-recognition dataset. It has 3,779 documents, largely SEC 8-K filings and Exhibit 99.1 press releases, and labels roles such as buying company, acquired (target) company and selling company. The release may not include relation labels, only role tags (summary) — [arXiv 2402.09916](https://web3.arxiv.org/pdf/2402.09916)
- **M&A news dataset:** about 4,098 Zephyr deal-news instances (2007-2019) labeled with deal outcome (complete / rumour / pending / cancelled), not relation spans. Deal-status labels could help with "announced vs closed" state — [arXiv 2010.12512](https://arxiv.org/pdf/2010.12512)
- **Zep / Graphiti:** a temporal KG for agent memory. Each edge has valid_at / invalid_at / created_at fields, and contradictions invalidate old edges rather than overwrite them, which allows point-in-time queries. Extraction and edge resolution are LLM calls, so ingestion is expensive (benchmark numbers not verified) — [arXiv 2501.13956](https://arxiv.org/html/2501.13956); [github.com/getzep/graphiti](https://github.com/getzep/graphiti)
- **TG-RAG:** keeps identical facts at different times as distinct edges to avoid temporal ambiguity. It beats HippoRAG2 and GraphRAG on time-scoped questions (numbers in Q2) — [arXiv 2510.13590](https://arxiv.org/html/2510.13590v1)

### Inferences
- **Fix for TTWO failure (3), Gearbox:** extract typed transaction frames (buyer, seller, seller_parent, target, announcement date, close date, status) with a LoRA-tuned gemma3 4B/12B role tagger. Seed it from BUSTER's schema and a few hundred auto-labelled TTWO and news sentences, checked by a larger model.
- **Ownership state transition:** derive the change deterministically, closing the edge `owns(Embracer, Gearbox)` at the closing date and opening `owns(Take-Two, Gearbox)` (Graphiti-style invalidation). The writer then answers ownership questions from the KG state "as of" the question date.
- **Checker feature:** add a role-consistency check that flags an answer when the entity named as owner holds the role "seller" in the cited passage.

### Gaps
- No small-model (≤13B) results on acquirer/seller/target role extraction were found. DocEE and ACE-style financial event extraction (e.g., Doc2EDAG/ChFinAnn) were not checked this session.
- HippoRAG ([arXiv 2405.14831](https://arxiv.org/abs/2405.14831)) was not fetched. Only its HippoRAG2 baseline numbers inside TG-RAG are available.
- No study measures direction errors (subject/object swap) in RAG answers on transaction text.

## Q4. Claim-level numeric verification for checker features (and metric terminology)

### Takeaway
Financial claim verification over long table+text documents is hard even for GPT-4o (FinDVer). Real-world numeric claims reach only about 58 macro-F1 with NLI plus claim decomposition (QuanTemp). Small dedicated checkers, such as MiniCheck-FT5 at 770M, can match GPT-4 on general grounding, which makes them feasible checker components. Their numeric and financial accuracy is unproven, so decomposition plus a deterministic number/period/metric match is the safer feature set.

### Cited Findings
- **FinDVer (EMNLP 2024):** explainable claim verification over long, hybrid text+table financial reports, tested on 25 LLMs in long-context and RAG settings; the best (GPT-4o) still lags human experts. Sources disagree on size: 2,400 examples in 3 subsets (arXiv v1) vs 4,000 in 4 subsets (ACL version). Code and data: github.com/yilunzhao/FinDVer — [arXiv 2411.05764](https://arxiv.org/abs/2411.05764); [ACL 2024.emnlp-main.818](https://aclanthology.org/2024.emnlp-main.818)
- **QuanTemp (SIGIR 2024):**
  - Data: 15,514 real numerical claims from 45 fact-checkers.
  - Results: the best baseline (claim decomposition plus numerically aware NLI) reaches 58.32 macro-F1; weighted-F1 is 64.89 with unified evidence and 69.79 with gold evidence (summary).
  - Training on in-distribution numeric claims adds 7.14 macro-F1.
  - QuanTemp++ fixes temporal leakage in the evidence.
  - [arXiv 2403.17169](https://arxiv.org/abs/2403.17169); [arXiv 2510.22055](https://arxiv.org/abs/2510.22055)
- **MiniCheck (EMNLP 2024):** sentence-level grounding checkers trained on GPT-4-synthesized hard errors. MiniCheck-FT5 (770M) reaches GPT-4-level accuracy on LLM-AggreFact (10 datasets) at about 400x lower cost — [arXiv 2404.10774](https://arxiv.org/abs/2404.10774)

### Inferences
- **Checker features worth adding:** decompose each answer sentence into atomic (metric, period, value, unit) tuples, following QuanTemp's decomposition result. Then score each tuple with:
  1. exact value match against the cited cell
  2. period match between the question period and the cited column header or filing period
  3. metric-term match ("net bookings" vs "GAAP net revenue") against a small learned or curated synonym/antonym list
  4. a MiniCheck-style entailment score

  MiniCheck's synthetic-error recipe can be copied with gemma3 12B to create TTWO-specific hard negatives, for example swapping periods, columns and metrics in correct answers.
- **TTWO failure (4), metric terminology:** no dedicated learned method was found. The practical route is training the checker or extractor with synthetic metric-swap negatives (bookings ↔ revenue, GAAP ↔ non-GAAP).

### Gaps
- No paper was found that evaluates "net bookings vs GAAP revenue" or GAAP/non-GAAP metric confusion specifically.
- FinFact was not checked.
- MiniCheck numbers on numeric or financial claims, and any 7B MiniCheck variant, were not verified.
- No evidence was found on how well numeric NLI transfers to 4B generative checkers.

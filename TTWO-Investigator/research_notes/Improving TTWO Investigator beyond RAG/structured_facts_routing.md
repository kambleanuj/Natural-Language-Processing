# Structured-fact / KG augmentation, multi-hop decomposition, and learned query routing (2020-2026)

Context: TTWO Investigator has 131 Take-Two Interactive financial documents, about 70 evaluation questions (about 19 dev questions usable for tuning) and runs on a 16 GB Mac. Today it uses a rule-based router (BM25 + bge-small dense + LSA + entity/relation retriever, fused with RRF and hand-set weights), rule-based decomposition (guidance check, two periods, owner chain, timeline), and extracted facts (metric, value, period, subject).

Verification legend. **[V]** means I checked the number this session against the arXiv abstract or the primary blog. **[K]** means it comes from prior knowledge of the paper; the URL is real but I did not re-check the figure this session, so the report writer should treat it as lower confidence.

---

## Q1. GraphRAG, HippoRAG, LightRAG, KG-augmented QA, and fact tables / text-to-SQL: which fit a small corpus and a small local LLM?

### Takeaway
Full GraphRAG targets corpus-wide "sensemaking" questions, needs a lot of LLM calls to build its index, and does worse than plain RAG on single-hop factual questions. That makes it a poor fit for a 131-document financial corpus answered on a laptop. The best-fitting ideas are cheap: HippoRAG-style Personalized PageRank (PPR) over an entity/fact graph (single-step and fast), LazyGraphRAG-style non-LLM indexing, and above all a typed fact table keyed on (subject, metric, period). For a fact table, lookups or SQL replace generation for numeric questions.

### Cited Findings
- **GraphRAG (Edge et al. 2024).** An LLM extracts an entity knowledge graph, writes summaries for communities of related entities, and answers by map-reducing over those summaries. It was evaluated on "global sensemaking" questions over corpora of about 1M tokens and reports "substantial improvements" over vector RAG in comprehensiveness and diversity [V]. — [arXiv 2404.16130](https://arxiv.org/abs/2404.16130)
  - I did not verify the exact win rates this session. From memory, roughly 72-83% comprehensiveness and 62-82% diversity win rates against naive RAG [K]; check in [the full paper](https://arxiv.org/html/2404.16130v2).
- **LazyGraphRAG (Microsoft Research blog).** Indexing cost is the same as vector RAG and 0.1% of full GraphRAG, because it builds the index with NLP rather than an LLM and pre-summarises nothing. Answer quality on global queries is comparable to GraphRAG Global Search at more than 700x lower query cost [V]. — [MSR blog: LazyGraphRAG](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/)
  - A secondary, unverified figure: original GraphRAG indexing at about $1,544 per million tokens versus about $1.45 for vector RAG on AP News. — [DEV Community](https://dev.to/saurabh_naik_b213f3bbeafe/graphrag-vs-vector-rag-when-the-knowledge-graph-pays-for-itself-3386) (blog post; low confidence)
- **RAG vs. GraphRAG: A Systematic Evaluation (Han et al. 2025).** The two approaches are complementary. RAG is better on single-hop, detail-oriented factual queries and GraphRAG on multi-hop reasoning; the choice between local and global search matters. Datasets: NQ, HotpotQA, MultiHop-RAG. — [arXiv 2502.11371](https://arxiv.org/abs/2502.11371)
  - As reported second-hand by GraphRAG-Bench: GraphRAG is 13.4% less accurate than vanilla RAG on NQ, and graph retrieval adds about 4.5% reasoning depth on HotpotQA at about 2.3x the latency (attributed to Zhou et al. 2025). — [When to use Graphs in RAG, arXiv 2506.05690 (ICLR 2026)](https://arxiv.org/html/2506.05690v3) (secondary citation, not checked against the original)
- **HippoRAG (Gutiérrez et al., NeurIPS 2024).** Combines an LLM-extracted open KG with Personalized PageRank seeded by entities in the query. It beats the state of the art on multi-hop QA by up to 20%. Single-step HippoRAG retrieval matches or beats iterative IRCoT at 10-30x lower cost and 6-13x faster, and combining it with IRCoT adds further gains [V]. — [arXiv 2405.14831](https://arxiv.org/abs/2405.14831)
- **HippoRAG 2 (2025).** Adds passage nodes and deeper integration. It beats standard RAG on factual, sense-making and associative tasks, with +7% on associative-memory tasks over the best embedding model [V]. — [arXiv 2502.14802](https://arxiv.org/abs/2502.14802)
- **LightRAG (2024).** Graph-based indexing with dual-level (low/high) retrieval and incremental updates, intended as a cheaper alternative to GraphRAG [K]. — [arXiv 2410.05779](https://arxiv.org/abs/2410.05779)
- **MiniRAG (2025).** RAG designed for small language models. It reports performance "comparable to LLM-based methods even when using SLMs" with only 25% of the storage [V]. — [arXiv 2501.06713](https://arxiv.org/abs/2501.06713)
- **StructRAG (2024).** A router picks the structure that best suits the task, the documents are rebuilt in that format, and the answer is inferred from it. It reports state-of-the-art results on knowledge-intensive tasks with scattered information [V]. The abstract does not name the structure types; from memory they are table, graph, algorithm, catalogue and chunk [K]. — [arXiv 2410.08815](https://arxiv.org/abs/2410.08815)
- **G-Retriever (He et al. 2024).** Retrieves a subgraph using a Prize-Collecting Steiner Tree and feeds it to an LLM through a GNN plus soft prompts. It needs training, so it does not suit this setting [K]. — [arXiv 2402.07630](https://arxiv.org/abs/2402.07630)
- **Think-on-Graph (Sun et al., ICLR 2024).** An LLM agent runs beam search over a KG. It needs many LLM calls per question, which is costly with a local model [K]. — [arXiv 2307.07697](https://arxiv.org/abs/2307.07697)
- **Financial table + text QA.**
  - FinQA [K] — [arXiv 2109.00122](https://arxiv.org/abs/2109.00122)
  - TAT-QA [K] — [arXiv 2105.07624](https://arxiv.org/abs/2105.07624)
  - Both show that numeric financial QA needs explicit program/arithmetic steps over table cells.
  - FinanceBench shows that LLM + vector-store RAG gets many 10-K questions wrong [K]. — [arXiv 2311.11944](https://arxiv.org/abs/2311.11944)
  - One later paper argues FinanceBench is mostly text-based and under-tests table reasoning. — [arXiv 2604.01733](https://arxiv.org/html/2604.01733)
- **T2-RAGBench (EACL 2026).** 23,088 question-context-answer triples from 7,318 financial reports. Hybrid BM25 (sparse + dense) was the most effective retrieval on text+table data, and the benchmark stays hard for state-of-the-art LLMs. — [arXiv 2506.12071](https://arxiv.org/abs/2506.12071)
- **FINCH.** A finance text-to-SQL benchmark. Its authors note that finance-specific text-to-SQL benchmarks are scarce. — [arXiv 2510.01887](https://arxiv.org/html/2510.01887v1)

### Inferences
- **Fit for 16 GB Mac and 131 documents.**
  - Full GraphRAG is low value. The questions are specific and factual, and community summaries built by a small local LLM would be slow and noisy.
  - HippoRAG-style PPR is high value at very low query cost. The existing entity/relation extractor and fact table can supply the graph (nodes: company, title, executive, metric, period, document chunk), and PPR runs in milliseconds with networkx/scipy. This is a direct upgrade of the current entity/relation retriever: personalise the PageRank on query entities and periods, then score chunks by node mass.
  - A fact table as a SQL/DataFrame "retriever" is the highest value for metric/period questions. FinQA, TAT-QA and T2-RAGBench all point to numeric reasoning over structured cells as the bottleneck.
- **Strong combination: one period-indexed fact graph with two roles.**
  - (i) Retriever: PPR seeds, plus direct lookup of (subject, metric, period). Every fact carries provenance (doc, chunk), so its chunks get boosted.
  - (ii) Verifier: after generation, parse the numbers and periods in the answer and check them against the fact table. Flag or repair mismatches, such as guidance versus actual, or FY versus quarter confusion.
  - No paper I found evaluates exactly this dual use. It sits between StructRAG (choose a structure) and HippoRAG (graph as retrieval index).

### Gaps
- No found study runs GraphRAG/LightRAG with only a small local LLM (for example 3-8B on Apple Silicon) on a corpus of about 100 documents. MiniRAG is the closest, but I did not verify its numbers.
- Exact GraphRAG win rates and StructRAG scores were not checked this session.

---

## Q2. Learned query routing and adaptive retrieval: what works with very little data?

### Takeaway
Most learned routers (Adaptive-RAG, RouterRetriever) train on thousands of labelled queries, which this project does not have. The directly applicable evidence is Bruch et al.: a convex combination of normalised scores beats RRF, RRF is sensitive to its parameters, and the convex combination needs only a small training set to tune. With 19 dev questions, keep the parameter count tiny (1-4 weights per query class), tune with leave-one-out or bootstrap, and prefer a coarse grid or Bayesian optimisation over a smoothed objective.

### Cited Findings
- **An Analysis of Fusion Functions for Hybrid Retrieval (Bruch, Gai, Ingber, TOIS 2023).** Convex combination of lexical and semantic scores outperforms RRF in-domain and out-of-domain. RRF is sensitive to its parameters, contrary to earlier claims. The convex combination is sample-efficient: "only a small set of training examples" tunes its single parameter for a target domain [V]. — [arXiv 2210.11934](https://arxiv.org/abs/2210.11934)
- **Adaptive-RAG (Jeong et al., NAACL 2024).** A smaller LM classifier predicts query complexity and routes to no retrieval, single-step retrieval, or iterative retrieval. Labels are collected automatically from which strategy actually answered correctly, plus dataset inductive biases. It reports better efficiency and accuracy than adaptive baselines [V]. From memory the classifier is T5-Large [K]. — [arXiv 2403.14403](https://arxiv.org/abs/2403.14403)
- **RouterRetriever (2024).** Routes each query to one domain-expert embedding model (LoRA experts). On BEIR nDCG@10 it gains +2.1 over MSMARCO-trained models, +3.2 over multi-task models, and +1.8 over other routing techniques [V]. — [arXiv 2409.02685](https://arxiv.org/abs/2409.02685)
- **T2-RAGBench follow-up (2026).** Benchmarks ten retrieval strategies, including hybrid fusion, reranking, query expansion and adaptive retrieval, on financial text+table data. Hybrid BM25 remains strong. — [arXiv 2604.01733](https://arxiv.org/html/2604.01733) (search snippet only)

### Inferences
- **Recommended routing upgrade at 19-question scale.**
  1. Swap RRF for min-max (or z-score) normalised convex combination per retriever, following Bruch et al.
  2. Group queries into 3-5 rule-detected classes (numeric-metric, guidance, people/owner, timeline, narrative).
  3. For each class, either learn 1-2 free weights or share a global weight vector plus a single class offset.
  4. Tune with leave-one-out cross-validation on the dev set and report the LOO estimate, not the in-sample fit.
  5. Pick a weight setting from a flat region of the objective (high average performance across neighbouring weights) rather than the single argmax. This guards against overfitting to 19 points.
  6. Bayesian optimisation (for example Optuna TPE) adds little over a coarse grid at 2-4 dimensions.
- Use retrieval-level labels (gold docs or facts for each dev question) rather than answer correctness. They give denser signal per question, roughly recall@k for each of the 19 questions.
- **Adaptive-RAG-style automatic labelling is feasible locally.** Run every strategy on the dev questions, record which one succeeds, and learn a rule or a logistic regression over cheap features: presence of period tokens, number of entities, "change"/"trend" words, guidance words. A classifier with that few features will not overfit as easily as a neural router.
- Query performance prediction (QPP) signals, such as score gaps or agreement between retrievers, could gate fusion. I did not collect specific QPP-for-routing evidence (see Gaps).

### Gaps
- I found no paper that specifically studies tuning hybrid weights with fewer than 50 queries. The Bruch et al. abstract gives no exact sample count.
- Query performance prediction literature for retriever selection (2020-2026) was not searched in depth; no citations collected.
- Adaptive-RAG's numeric gains were not verified this session.

---

## Q3. Multi-hop retrieval with decomposition: which methods help small models, and how is evidence combination evaluated?

### Takeaway
IRCoT (interleaving retrieval with chain-of-thought) is the best-documented approach for small models: up to +21 retrieval and +15 QA points, with similar gains on Flan-T5-large. HippoRAG shows that a graph can match iterative retrieval in a single step at 10-30x lower cost. For evaluation, MuSiQue's "connected reasoning" construction and supporting-fact metrics give a template: show that single-document or single-hop baselines fail where the decomposed system succeeds.

### Cited Findings
- **IRCoT (Trivedi et al., ACL 2023).** Interleaves retrieval with chain-of-thought steps. Gains are up to +21 points in retrieval and +15 in QA on HotpotQA, 2WikiMultihopQA, MuSiQue and IIRC. Similar gains appear with the much smaller Flan-T5-large without extra training, and also out of distribution [V]. — [arXiv 2212.10509](https://arxiv.org/abs/2212.10509)
- **Self-Ask (Press et al. 2022).** Defines the "compositionality gap": models can answer each sub-question but fail the composed one. Explicit follow-up questions, optionally with search, narrow the gap [K]. — [arXiv 2210.03350](https://arxiv.org/abs/2210.03350)
- **Decomposed Prompting / DecomP (Khot et al., ICLR 2023).** Modular sub-task handlers, which can be symbolic or retrieval tools [K]. — [arXiv 2210.02406](https://arxiv.org/abs/2210.02406)
  - This matches the project's rule-based decomposers: each template (guidance check, two periods, owner chain, timeline) is a DecomP "handler".
- **Least-to-Most prompting (Zhou et al., ICLR 2023)** [K]. — [arXiv 2205.10625](https://arxiv.org/abs/2205.10625)
- **Multi-hop Dense Retrieval / MDR (Xiong et al., ICLR 2021).** Iterative dense retrieval in which the second hop's query includes the first hop's passage. Requires a trained encoder [K]. — [arXiv 2009.12756](https://arxiv.org/abs/2009.12756)
- **Baleen (Khattab et al., NeurIPS 2021).** Condensed retrieval over hops plus focused late interaction. Also requires training [K]. — [arXiv 2101.00436](https://arxiv.org/abs/2101.00436)
- **HippoRAG.** Single-step PPR retrieval is competitive with IRCoT at 10-30x lower cost [V]. — [arXiv 2405.14831](https://arxiv.org/abs/2405.14831)
- **MuSiQue (Trivedi et al., TACL 2022).** Built by composing single-hop questions where one hop depends on the other ("connected reasoning"). A single-hop model drops 30 F1 points, the human-machine gap is about 3x that of earlier datasets, and contrastive unanswerable questions give a stricter MuSiQue-Full. About 25K questions with 2-4 hops [V]. — [arXiv 2108.00573](https://arxiv.org/abs/2108.00573)
- **"Is Multihop QA in DiRe Condition?" (Trivedi et al., EMNLP 2020).** A probe that measures how much of a multi-hop score comes from disconnected reasoning (answering from a single fact) [K]. — [arXiv 2005.00789](https://arxiv.org/abs/2005.00789)

### Inferences
- **For a small local LLM, prefer deterministic decomposition plus a cheap graph hop over LLM-driven iterative loops.** Keep the rule decomposers. Run each sub-query through the fused retriever and the fact table, then pass the sub-answers to the LLM. Use an IRCoT-style second retrieval round only when the first hop returns an entity or period that the rules did not foresee.
- **Showing that "the answer depends on combined evidence".**
  1. Run a DiRe-style ablation: give the system only one of the two gold evidence items and show that accuracy drops.
  2. Build MuSiQue-style contrast questions: change one hop (for example the period) so the answer must change.
  3. Report supporting-fact recall at the level of sub-question, meaning each hop's evidence was retrieved, alongside final-answer accuracy.

### Gaps
- No found study of IRCoT or Self-Ask with 3-8B local models on financial filings specifically. The Flan-T5-large result is the closest small-model evidence.

---

## Q4. Temporal knowledge graphs and fact timelines for "how did X change over time"

### Takeaway
Bi-temporal knowledge graphs (Zep/Graphiti) show large gains on memory benchmarks. The transferable idea is to give every fact a validity interval (or fiscal period) plus a source date. "How did X change" then becomes an ordered query over the fact table rather than a retrieval problem.

### Cited Findings
- **Zep: A Temporal Knowledge Graph Architecture for Agent Memory (2025).** Built on the Graphiti temporal KG engine [K]. Scores 94.8% on DMR versus 93.4% for MemGPT, with up to 18.5% accuracy gains and 90% lower latency on LongMemEval versus baselines [V]. — [arXiv 2501.13956](https://arxiv.org/abs/2501.13956)
- **T2-RAGBench / FinQA lineage.** Numeric answers about periods require exact cell or period alignment (see Q1 sources).

### Inferences
- **Timeline decomposer upgrade.** For each (subject, metric), take the rows across periods ordered by fiscal period. Mark each row as guidance or actual, keep the reporting date (to capture revisions), and give the LLM the ordered series plus the source chunks.
  - Record both the period the fact is about and the date it was reported. Take-Two guidance is revised across quarterly releases, and keeping both dates separates revisions from actuals. This is a direct analogue of Zep's bi-temporal edges.

### Gaps
- No financial-domain temporal-KG RAG paper was verified this session. Candidates for the report writer to check: TimeQA, TempLAMA and other temporal RAG benchmarks.

---

## Q5. Evaluating multi-hop answers when several documents state the same fact

### Takeaway
Document-ID metrics (recall@k against one gold document) penalise valid alternative sources. Nugget-based evaluation (TREC 2024 RAG AutoNuggetizer) scores whether the required facts appear, not which document supplied them. Combined with fact-level gold, where any chunk containing the (subject, metric, period, value) fact counts, it removes most of that penalty.

### Cited Findings
- **TREC 2024 RAG nugget evaluation (AutoNuggetizer, Pradeep et al.).** Extends the TREC QA nugget method from 2003, using an LLM to create and assign nuggets. Across 21 topics and 45 runs, automatic scores correlate strongly with mostly manual NIST assessment. — [arXiv 2411.09607](https://arxiv.org/abs/2411.09607)
- **The Great Nugget Recall (2025).** Strong run-level agreement between automatic and human nugget evaluation. — [arXiv 2504.15068](https://arxiv.org/abs/2504.15068)
- **HotpotQA and MuSiQue.** Both score supporting facts and paragraphs against a single annotated set, so they do not natively credit equivalent alternative evidence [K]. — [MuSiQue](https://arxiv.org/abs/2108.00573)

### Inferences
- **Evaluation protocol for the TTWO evaluation set.**
  1. Annotate each question with required fact nuggets, for example (FY2024, net bookings, $5.35B, guidance or actual).
  2. Count a retrieved chunk as supporting if it contains the nugget, matched by the fact extractor or string normalisation, regardless of document ID.
  3. Report nugget recall@k (retrieval), nugget coverage in the answer, and "all-hops-supported" (every required nugget retrieved), which is the multi-hop analogue of HotpotQA joint supporting-fact exact match.
- The fact table makes this cheap: gold nuggets become fact-table rows, and any chunk linked to those rows by provenance counts as acceptable evidence.

### Gaps
- No paper found that formally defines "equivalence-class" evidence metrics for multi-hop retrieval. The nugget approach is the closest established practice. The example nugget value above is only illustrative and should not be treated as a verified Take-Two figure.

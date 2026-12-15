# Evidence selection, pooling and context construction for small-LLM grounded writers (2022-2026)

Scope: how to build the writer's context (about 4k tokens, about 8 passages) so that gemma3 4B/12B answers correctly with citations, in the TTWO Investigator setup (planner agent, then a separate grounded writer, then a calibrated checker).

Verification note: numbers marked "verified" were read from the arXiv abstract or HTML page during this session. Papers listed under "also relevant (not fetched)" are real and well known, but their numbers were not re-checked here. Those numbers are not quoted and are listed under Gaps.

---

## Q1. Pooled evidence vs planner-selected evidence vs fixed top-k, and agent evidence aggregation

### Takeaway
Agentic search beats one-shot RAG only when the evidence the agent collects is condensed or filtered before the writer sees it (Search-o1's Reason-in-Documents, ReSP's summarizer). No paper I found directly compares "pool everything the agent found, then rerank" against "the agent hand-picks passages". The closest evidence (hard-negative harm, and the small model's tendency to abstain even when context is sufficient) points the same way for TTWO. A large pooled candidate set, reranked by a learned scorer and cut to the model's sweet spot, is safer than small agent-picked sets. Your observation (a) fits this pattern.

### Cited Findings
- Search-o1 (QwQ-32B-Preview backbone, Bing top-10) adds a "Reason-in-Documents" module. The module analyzes retrieved documents before they enter the reasoning chain, because the verbose raw documents add noise. Verified: [arXiv 2501.05366](https://arxiv.org/abs/2501.05366)
- The Search-o1 ablation compares Standard RAG, RAgent (agentic search without Reason-in-Documents) and Search-o1, as EM/F1 (verified): [HTML](https://arxiv.org/html/2501.05366v1)
  - HotpotQA: 34.2/46.4, then 43.0/55.2, then 45.2/57.3.
  - MuSiQue: 10.6/20.2, then 13.6/25.5, then 16.6/28.2.
  - Bamboogle: 55.2/67.4, then 52.0/64.7, then 56.0/67.8. Here the raw agentic version is *worse* than standard RAG, and condensing the documents recovers the loss.
  - GPQA overall: 58.6, then 61.6, then 63.6.
  - Search-o1 with 1 retrieved document already beats standard RAG with 10.
- ReSP (Retrieve, Summarize, Plan) uses a "dual-function summarizer". It compresses retrieved documents against both the overall question and the current sub-question, and it keeps a retrieval trajectory to avoid repetitive or over-planning. The authors report state-of-the-art results on HotpotQA and 2WikiMultihopQA and robustness to context length. Accepted at the WWW 2025 Agent4IR workshop. No numbers on the abstract page. [arXiv 2407.13101](https://arxiv.org/abs/2407.13101)
- The "Sufficient Context" study (Google) found that small models such as Gemma 2 and Mistral 3 "often hallucinate or abstain, even when the context is sufficient". Large models tend to answer wrongly instead of abstaining. A sufficient-context-guided selective generation method raised the share of correct answers among responses by 2-10% for Gemini, GPT and Gemma. [arXiv 2411.06037](https://arxiv.org/abs/2411.06037)
- Jin et al. found that answer accuracy stays below retrieval recall: having the relevant passage in context does not guarantee a correct answer. [arXiv 2410.05983 (HTML)](https://arxiv.org/html/2410.05983v1)
- Also relevant (not fetched):
  - IRCoT, which interleaves retrieval with CoT steps and accumulates all retrieved paragraphs for the reader: [arXiv 2212.10509](https://arxiv.org/abs/2212.10509)
  - ReAct: [arXiv 2210.03629](https://arxiv.org/abs/2210.03629)
  - Search-R1, RL-trained search agents: [arXiv 2503.09516](https://arxiv.org/abs/2503.09516)

### Inferences
- For TTWO: pool every passage the planner touched (router top-6, decomposition hits and tool hits), de-duplicate, rerank with a reader-aware scorer against the *original question plus sub-questions*, then fill the 8 slots. Do not trust the planner's small hand-picked set. This is the "global evidence memory plus selection" pattern from ReSP and Search-o1, minus the LLM summarizer, which costs too much at 4B.
- A sufficient-context classifier (an autorater or a small trained head) belongs before the writer. Abstaining should be the checker's call, not the 4B writer's. Small writers under-answer on sufficient context, which is exactly symptom (a).
- An optional cheap version of Reason-in-Documents: have gemma3-12B extract the 1-3 relevant sentences or facts per pooled passage (query-focused extraction), then give the 4B writer only those extracts plus their citation IDs.

### Gaps
- I found no controlled study of "pooled-then-reranked" against "agent-selected" evidence for the final writer at the 1-13B scale. TTWO's own A/B would be a novel data point.
- ReSP's exact numbers and base model size were not visible on the abstract page.

---

## Q2. Distractors, passage order, and how many passages a 4B/12B model handles

### Takeaway
Hard negatives hurt the most. These are passages ranked highly by a strong retriever that do not contain the answer, and they are the analogue of TTWO's near-identical quarterly releases. Random noise hurts little and can even help. With a strong retriever, accuracy follows an inverted U as passages are added, at 9B-12B scale as well. Put the best evidence first or last, never in the middle.

### Cited Findings
- Lost in the Middle (TACL): performance is highest when the relevant information is at the beginning or end of the context, and it "significantly degrades" when the information sits in the middle. This holds even for explicitly long-context models. [arXiv 2307.03172](https://arxiv.org/abs/2307.03172)
- The Power of Noise: highly scored retrieved documents that do not contain the answer hurt LLM accuracy, while adding *random* documents improved accuracy "by up to 35%". [arXiv 2401.14887](https://arxiv.org/abs/2401.14887)
- Long-Context LLMs Meet RAG (Jin, Yoon, Han, Arik) tested Gemma-7B-Chat, Gemma-2-9B-Chat, Mistral-Nemo-12B-Instruct and Gemini-1.5-Pro. Verified from the HTML: [arXiv 2410.05983](https://arxiv.org/html/2410.05983v1)
  - With a strong retriever (e5) on NQ, accuracy first rises and then falls as passages are added (an inverted U). With BM25 it keeps rising or falls only slightly.
  - Hard negatives from the stronger retriever hurt more than BM25 or random negatives.
  - "Retrieval reordering" puts the highest-scored passages at the start and end. It gave consistent gains with large retrieval sets and negligible gains with small ones.
  - Implicit RAG fine-tuning on 50k mixed examples, and fine-tuning with intermediate reasoning, flattened the decline. Training at maximum context (40 passages, 8,192 tokens for Gemma-2-9B-Base) worked best.
- RetRobust (Yoran et al.):
  - An NLI filter that drops passages not entailing the question-answer pair prevents drops from irrelevant context, but it also discards relevant passages.
  - Fine-tuning on auto-generated mixes of relevant and irrelevant contexts makes the model robust, and "even 1,000 examples suffice".
  - [arXiv 2310.01558](https://arxiv.org/abs/2310.01558)
- RAAT (adaptive adversarial training against several retrieval-noise types, ACL 2024): [arXiv 2405.20978](https://arxiv.org/abs/2405.20978). Not fetched; numbers not verified.

### Inferences
- In TTWO, the near-duplicate quarterly releases (Q2 FY2026 vs Q2 FY2027) are textbook hard negatives. They are worse than off-topic noise, so the context builder should either (i) exclude passages whose period metadata conflicts with the question's resolved period, or (ii) keep them but label them explicitly (see Q5). Option (ii) needs a writer trained on such cases (Q4).
- With about 8 slots and a 4B writer, the inverted U suggests fewer, higher-precision passages (roughly 4-6) may beat 8. Tune k on the dev set per model size. A 12B model likely tolerates more passages than a 4B one. That last point is an inference; I found no direct 4B-vs-12B curve.
- Cheap, training-free step: order by reranker score with the best passage first and the second-best last. Group passages from the same document and period together.

### Gaps
- The exact peak passage count for Gemma-2-9B and Mistral-Nemo-12B was not stated in the text I read (it is in figures).
- I found no published curve for gemma3-4B or gemma3-12B specifically.

---

## Q3. Rerankers and context selectors trained for the reader

### Takeaway
The strongest results come from selectors trained on a *reader-utility* signal, meaning whether the passage helps the reader produce the gold answer, rather than on topical relevance. Examples are FILCO, RECOMP and sufficient-context raters. A cross-encoder reranker fine-tuned on TTWO's own labelled (question, passage, useful?) pairs is the practical, learned option on a 16 GB Mac.

### Cited Findings
- FILCO ("Learning to Filter Context", Wang, Araki, Jiang, Parvez, Neubig) identifies useful context with lexical and information-theoretic measures and trains context-filtering models. It beat prior approaches on six tasks (extractive QA, multi-hop QA, long-form QA, fact verification, dialog) with FLAN-T5 and LLaMA-2 readers. [arXiv 2311.08377](https://arxiv.org/abs/2311.08377)
- RECOMP uses extractive (sentence selection) and abstractive compressors trained for the reader. It reaches a compression rate "as low as 6% with minimal loss in performance" and can return an empty summary when the documents do not help ("selective augmentation"). [arXiv 2310.04408](https://arxiv.org/abs/2310.04408)
- Sufficient-context autorater with selective generation: 2-10% more correct answers among those given. [arXiv 2411.06037](https://arxiv.org/abs/2411.06037)
- Also relevant (not fetched; real papers, numbers not verified):
  - RankGPT, listwise LLM reranking: [arXiv 2304.09542](https://arxiv.org/abs/2304.09542)
  - LongLLMLingua, question-aware prompt compression and reordering: [arXiv 2310.06839](https://arxiv.org/abs/2310.06839)
  - RankRAG, one Llama-3-8B/70B instruction-tuned for both ranking and generation: [arXiv 2407.02485](https://arxiv.org/abs/2407.02485)
  - Provence, a trained sentence-level context pruner on a reranker backbone: [arXiv 2501.16214](https://arxiv.org/abs/2501.16214)
  - Corrective RAG, a lightweight retrieval evaluator: [arXiv 2401.15884](https://arxiv.org/abs/2401.15884)
  - Chain-of-Note: [arXiv 2311.09210](https://arxiv.org/abs/2311.09210)

### Inferences
- What fits TTWO:
  - Fine-tune a small cross-encoder (bge-reranker-base or -v2-m3 class, 0.3-0.6B) on Kaggle. Labels can come from the calibrated checker and gold answers. A passage counts as positive if the writer, given that passage plus the question, produces an answer the checker accepts (a FILCO/RECOMP-style utility label).
  - A few thousand pairs is a realistic training size. It runs on CPU or MPS at inference.
  - Hard negatives should come from the same company, same metric and adjacent periods.
- A RECOMP-style extractive sentence selector is the most compute-friendly way to fit more distinct evidence into 4k tokens.
- LLM listwise reranking (RankGPT) with gemma3-12B on each query is likely too slow locally. A distilled cross-encoder is the better fit.

### Gaps
- FILCO's exact gains and model sizes were not on the abstract page.
- I found no published results of utility-trained rerankers specifically on SEC filings or financial QA.

---

## Q4. Training the reader to be robust and to cite (RAFT, InstructRAG, Self-RAG, ChatQA, FRONT, LongCite)

### Takeaway
Fine-tuning a 7-8B reader on question + (gold + distractor) passages + a CoT answer that quotes its evidence gives large gains over prompting, and robustness training needs as few as about 1k examples. This is the most direct remedy for the period, column and relation-direction errors, with LoRA on gemma3-4B (or 12B with QLoRA) on Kaggle. A caveat: the cited gains are on 7-8B models and public benchmarks.

### Cited Findings
- RAFT on LLaMA2-7B. Each training example has 1 golden and 4 distractor documents. A share P of the examples keeps the golden document (example value 80%; best P varies by dataset across 40/60/100%). Answers are CoT that quote the relevant document. Verified from the HTML: [arXiv 2403.10131](https://arxiv.org/html/2403.10131v2)
  - Accuracy, LLaMA2-7B+RAG vs RAFT:
    - PubMed 58.8 vs 73.30.
    - HotpotQA 0.03 vs 35.28 (GPT-3.5+RAG: 41.5).
    - HuggingFace 26.43 vs 74.00.
    - Torch Hub 8.60 vs 84.95.
    - TensorFlow 43.06 vs 86.86.
  - Removing CoT dropped HotpotQA from 35.28 to 25.62 and HuggingFace from 74.00 to 59.07.
  - Training with distractors made the model robust to the number of test-time documents, while training on golden documents only did poorly.
- RetRobust: about 1,000 mixed relevant/irrelevant training examples are enough for robustness. [arXiv 2310.01558](https://arxiv.org/abs/2310.01558)
- InstructRAG (ICLR 2025) uses Llama-3-8B-Instruct as both the rationale generator and the learner. The model writes denoising rationales that explain how the gold answer follows from the retrieved documents. It reports an average 8.3% relative improvement over the best baseline across five benchmarks, in both training-free and trainable settings, and robustness as the number of documents grows. [arXiv 2406.13629](https://arxiv.org/abs/2406.13629)
- FRONT (ACL 2024 Findings) trains LLaMA-2-7B to first extract fine-grained supporting quotes and then answer grounded in them. It reports an average 14.21% improvement in citation quality on ALCE across all datasets, surpassing ChatGPT. [arXiv 2408.04568](https://arxiv.org/abs/2408.04568)
- LongCite-8B and LongCite-9B were trained on LongCite-45k, built with the CoF (coarse-to-fine) pipeline using off-the-shelf LLMs. They produce sentence-level citations in one pass and report state-of-the-art citation quality on LongBench-Cite, surpassing GPT-4o. [arXiv 2409.02897](https://arxiv.org/abs/2409.02897)
- Jin et al.: RAG-specific fine-tuning of Gemma-2-9B and Mistral-Nemo-12B (50k examples) flattens the accuracy drop as more passages are added. Adding intermediate reasoning helps further. [arXiv 2410.05983](https://arxiv.org/html/2410.05983v1)
- Also relevant (not fetched):
  - Self-RAG, 7B/13B with reflection tokens for retrieve/relevance/support: [arXiv 2310.11511](https://arxiv.org/abs/2310.11511)
  - ChatQA, a two-stage instruction-tuning recipe for RAG and conversational QA, including tables: [arXiv 2401.10225](https://arxiv.org/abs/2401.10225)
  - ALCE, the citation benchmark and its metrics: [arXiv 2305.14627](https://arxiv.org/abs/2305.14627)

### Inferences
- Recipe that fits TTWO:
  - Data: 1-3k synthetic examples generated from the 131 documents with a larger teacher. Each example has a question, 1-2 gold passages and 3-5 *hard* distractors (same metric in an adjacent period, the prior-year table column, the counterparty passage of the same agreement).
  - Target: a FRONT/RAFT-style output. First the quoted span(s) with [id], then explicit slots ("period: Q2 FY2027; column: three months ended Sep 30, 2026"), then the answer with citations.
  - Keep about 10-20% of examples with no gold passage, labelled "insufficient". This trains calibrated abstention instead of the current over-abstention.
  - LoRA on gemma3-4B fits a Kaggle T4/P100. Run 12B with QLoRA.
- The RetRobust and RAFT results suggest gains appear at about 1k examples. The headline magnitudes (+15-70 points) come from domain shifts where the base model was very weak, so expect smaller gains when the baseline is already reasonable.
- The calibrated checker can also produce preference pairs (accepted vs rejected drafts) for DPO after SFT. That is an inference; no paper above was checked for this exact use.

### Gaps
- No verified published numbers for LoRA on Gemma-3-4B/12B in grounded financial QA.
- I did not verify per-dataset numbers for InstructRAG, Self-RAG or ChatQA, or LongCite's citation-F1 margins.

---

## Q5. Structured evidence: tables as markdown/JSON, or extracted facts vs raw text

### Takeaway
Table format matters, but no single format is best: it depends on the model family. Structured (tabular or fact-style) representations clearly beat flattened natural text. Explicit metadata (period, column header, entity role) attached to every value is the principled fix for TTWO's column, period and direction errors. Pre-extracting (entity, metric, period, value, source) facts at index time moves the hard step out of the 4B writer.

### Cited Findings
- Table Meets LLM (WSDM 2024; GPT-3.5/4) found performance varied with table input format (NL+separators, Markdown, JSON, XML, HTML), content order, role prompting and partition marks. HTML with few-shot examples gave consistent gains. Self-augmented prompting (the model first identifies the key values and ranges) plus a good format gave TabFact +2.31%, HybridQA +2.13%, SQA +2.72%, FEVEROUS +0.84% and ToTTo +5.68%. [arXiv 2305.13062](https://arxiv.org/abs/2305.13062)
- Contradicting a single-best format: a 2023 study found HTML was not best for fact-finding or transformation, and a dataframe-style format scored highest overall. [arXiv 2310.10358](https://arxiv.org/html/2310.10358v1)
- FlexTaF: Llama3 performs significantly better with Markdown, while DeepSeek-Coder prefers Dict/Database formats. The paper trains a classifier to choose the format per instance and per model. [arXiv 2408.08841](https://arxiv.org/html/2408.08841v2)
- "Talking with Tables": tabular structures gave a 40.29% average relative improvement over natural text for factual data interactions. [arXiv 2412.17189](https://arxiv.org/abs/2412.17189)
- Finance-specific signals:
  - FinRetrieval (2026, 500 questions) attributes cross-company accuracy gaps to fiscal-year naming and fiscal-period mismatches. Seen only in search excerpts; verify. [arXiv 2603.04403](https://arxiv.org/pdf/2603.04403)
  - A vendor blog (Daloopa, which sells the tool it evaluates, so possible bias) reports period-alignment errors at about 11% of chatbot financial-retrieval errors, including fiscal vs calendar mix-ups. [Daloopa](https://daloopa.com/blog/ai/open-source-benchmark-to-measure-llm-accuracy-in-financial-retrieval)
  - A 2026 FinanceBench retrieval-failure decomposition: [arXiv 2602.17981](https://arxiv.org/html/2602.17981)

### Inferences
- For TTWO tables, render each table chunk with its full column headers repeated on every row, or as one record per cell: `{metric, period_label, period_end, fiscal_quarter, column_role: current|prior, value, unit, doc_id}`. The writer then never has to infer which column is current; the prior-year column is labelled "prior". Measure Markdown vs records for gemma3, since FlexTaF shows format preference is model-specific.
- Prefix every passage with a metadata header (doc type, fiscal period, release date, and for agreements, party roles: buyer=..., seller=...). This addresses period confusion (b) and relation direction (d) without hand-coded answer rules: the information is made explicit and the model still learns from it. Combine with RAFT-style training whose distractors differ only in those fields.
- Extracting facts at index time (with gemma3-12B or a stronger offline model, checked once) and serving facts plus the source sentence fits 4k tokens better than raw table blobs and gives exact citation targets.

### Gaps
- None of the table-format studies tests Gemma-3 4B/12B, and the format results mostly come from large models.
- No paper found measures "extracted facts vs raw text" specifically for small-model numeric financial QA. The 40.29% figure is a general factual-data result.
- Fin-RATE and FinRetrieval were seen only in search snippets and need verification.

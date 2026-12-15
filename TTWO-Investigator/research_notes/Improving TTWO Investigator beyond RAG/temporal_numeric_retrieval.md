# Temporal- and numeric-aware dense retrieval, and contrastive fine-tuning of small embedding models (2020-2026)

Context: bge-small-en-v1.5 (33M, 384-d) is "period blind" on a 4,579-chunk TTWO corpus. Near-identical quarterly releases (Q2 FY2026 vs Q2 FY2027) share 85-99% of their wording. Relevant chunks rank 68-307 on numeric/period questions. A router plus BM25 plus a time filter partly compensates.

Source-confidence legend: items marked **[fetched]** were read in full text or an abstract page during this research. Items marked **[search]** come from search-result summaries. Items marked **[known, verify]** are well-known papers cited from background knowledge. Their URLs are standard arXiv IDs, but I did not re-check their numbers in this session.

## Q1. Temporal awareness in dense retrieval / time-sensitive QA

### Takeaway
Every source agrees that off-the-shelf dense retrievers handle explicit time constraints poorly. The methods that fix this fall into three families:
- adding time signals to the embedding: TempRetriever fusion, or TMRL's reserved temporal Matryoshka subspace;
- splitting the query into content and time constraint, then filtering or scoring time symbolically: MRAG, TempRALM;
- fine-tuning on temporal queries while guarding against forgetting: TSM model merging, TMRL with LoRA.

Reported gains are moderate, about +4 to +7 points of Recall@1 for TempRetriever. Almost all of this work uses Wikipedia- or news-style "event in year X" data. None of it targets near-duplicate periodic documents such as quarterly releases.

### Cited Findings
- **TempRetriever** (Abdallah, Piryani, Wallat, Anand, Jatowt; arXiv Feb 2025, listed as WSDM 2026 / conference paper 2026).
  - Method: adds query timestamps and document dates into the dense representation space on top of a standard DPR. Four fusion strategies combine semantic and temporal embeddings.
  - Results: +6.86% Recall@1 on ArchivalQA and +4.40% R@1 on ChroniclingAmericaQA over DPR. The same fusion applied to existing temporal methods improves BiTimeBERT by 5.12% and TS-Retriever by 6.17%.
  - One arXiv version's abstract states +6.63% Top-1 instead, so the headline figure varies by version.
  - Source: [arXiv 2502.21024](https://arxiv.org/abs/2502.21024) **[search]**
- A 2026 paper criticises TempRetriever for depending on external temporal extractors, which raises complexity and inference latency — [TMRL, arXiv 2601.05549](https://arxiv.org/html/2601.05549v1) **[fetched]**
- **TMRL: Efficient Temporal-aware Matryoshka Adaptation** (Huynh, Wang, Le, Vu, Gašević, Li, Do; Monash; arXiv Jan 2026) — [arXiv 2601.05549](https://arxiv.org/html/2601.05549v1) **[fetched]**
  - Method:
    - The first *t* dimensions (t = 64 or 128) of a Matryoshka embedding are reserved as a "temporal subspace"; the rest stay semantic.
    - A 2-layer temporal projector over the temporal tokens is used in training only, then discarded.
    - Losses: Matryoshka contrastive loss, plus a temporal-subspace contrastive loss, plus top-k similarity distillation, plus a linear-CKA structural loss (β = γ = 0.1).
    - LoRA rank 4 on all linear layers, merged after training, so there is no inference overhead and no query routing.
  - Motivation: fine-tuning for temporal retrieval causes catastrophic forgetting of semantic retrieval. Prior fixes needed separate retrievers plus routing.
  - Base models, all under 600M: contriever, gte-base, nomic-embed-v1.5, gte-base-en-v1.5, bge-base-en-v1.5, bge-m3. bge-small was not tested.
  - Data: Temporal Nobel Prize (TNP) and TimeQA adapted for retrieval. NQ is used as a forgetting check.
  - Augmentation:
    - Passages are split so each contains one temporal expression, using SUTime.
    - **Qwen3-4B-Instruct** generates positive and negative queries, guided by Allen interval relations. This shows a 4B local LLM is good enough for temporal synthetic queries.
  - Results:
    - On TNP, nDCG@10 gains over the LoRA-Matryoshka baseline, especially at low dimensions. NQ stays roughly stable.
    - On TimeQA, gains appear from 256 dimensions upward, and TMRL gets the best RAG F1 from 256-d with up to 3x storage reduction.
    - The paper's text gives no single headline number; values are in its Table 1 and Figures 4/7.
    - The augmented data helped LoRA on 4 of 6 models.
  - Cost: 1x A100 80GB, batch 256, 4 hard negatives, lr 1e-4, 5 epochs. No wall-clock time reported.
- **Time-Specifier Model Merging (TSM)** (Han et al.; KnowLLM workshop at ACL 2025) — [arXiv 2507.06782](https://arxiv.org/abs/2507.06782), [ACL Anthology](https://aclanthology.org/2025.knowllm-1.1) **[search]**
  - Method: fine-tunes one retriever per time-specifier type (7 categories derived from TimeQA), then averages the parameters into a single model.
  - Claim: gains on temporal queries while keeping non-temporal accuracy, beating other fine-tuning strategies. Code: github.com/seungyoonee/TSM. Exact numbers were not retrieved.
- **MRAG / TempRAGEval** (Zhang et al.; arXiv Dec 2024)
  - Method: a training-free modular framework that splits a question into main content and a temporal constraint before retrieval.
  - Benchmark: TempRAGEval adds temporal perturbations to existing datasets and shows "remarkable degradation" of existing retrievers.
  - Source: [arXiv 2412.15540](https://arxiv.org/abs/2412.15540) **[search]**
- **TempRALM: "It's About Time: Incorporating Temporality in Retrieval Augmented Language Models"** (Gade & Jetcheva, 2024). It adds a temporal relevance term alongside semantic similarity in the retriever score. Exact gains were not re-checked — [arXiv 2401.13222](https://arxiv.org/abs/2401.13222) **[search; details known, verify]**
- **Re3 / Re2Bench** (arXiv Sep 2025)
  - Method: a modular add-on to dense retrievers that balances relevance and recency.
  - Benchmark scenarios: pure relevance, pure recency, and hybrid. Built partly from TSQA-Human and HoH.
  - Source: [arXiv 2509.01306](https://arxiv.org/abs/2509.01306) **[search]**
- **TEMPO** benchmark (EMNLP 2026). It tests temporal, reasoning-intensive retrieval, including step-wise retrieval over decomposed queries. The authors argue that earlier temporal QA benchmarks test generation, not whether retrieved evidence covers the required periods — [arXiv 2601.09523](https://arxiv.org/abs/2601.09523), [ACL 2026.emnlp-main.291](https://aclanthology.org/2026.emnlp-main.291.pdf) **[search]**
- Other temporal works cited in the TMRL reference list ([arXiv 2601.05549](https://arxiv.org/html/2601.05549v1) **[fetched]**):
  - Wu et al. 2024, "Time-Sensitive Retrieval-Augmented Generation for Question Answering" (TsContriever, TNP data)
  - BiTimeBERT (Wang et al. 2023)
  - "It's High Time: A Survey of Temporal IR and QA" (Piryani et al. 2025)
  - TimeR4 (Qian et al. 2024)
  - TRAM (2024)
  - Test of Time (Fatemi et al. 2025)
- Classic temporal QA datasets **[known, verify]**:
  - TimeQA (Chen, Wang, Wang, NeurIPS Datasets 2021) — [arXiv 2108.06314](https://arxiv.org/abs/2108.06314)
  - SituatedQA (Zhang & Choi, EMNLP 2021): answers depend on temporal or geographic context — [arXiv 2109.06157](https://arxiv.org/abs/2109.06157)
  - ArchivalQA (Wang, Jatowt, Yoshikawa, SIGIR 2022) — [arXiv 2109.03438](https://arxiv.org/abs/2109.03438)

### Inferences
- The TTWO problem differs from these benchmarks. Their temporal signal is a date mention inside an otherwise distinct passage. In TTWO, two passages are near-identical and only the period tokens and numbers differ. That favours explicit structured signals: a metadata prefix, a temporal subspace, or a symbolic filter. Generic semantic fine-tuning is less likely to help.
- TMRL is the closest template. It uses a LoRA rank-4 adapter, a reserved temporal sub-dimension, a forgetting guard, and a 4B LLM for synthetic queries. Its compute (batch 256 on an A100) is above Kaggle T4 scale, but LoRA on a 33M model with a smaller batch should fit (an inference, not tested).
- MRAG and TempRALM support keeping the rule-based "decompose plus time filter" path as a strong, training-free baseline that any learned method must beat.

### Gaps
- None of the papers evaluates fiscal-period disambiguation (FY vs calendar year, "Q2 FY2027") or near-duplicate templated documents.
- I could not retrieve TMRL's Table 1 numbers or TSM's exact gains.
- No temporal-retrieval paper reports results on bge-small specifically.

## Q2. Numeracy in embeddings / retrievers and financial retrieval

### Takeaway
Text embedding models are close to chance at telling apart texts that differ only in numbers. One benchmark measured about 51-54% accuracy on a binary choice, including finance-tuned Fin-E5 and 7B LLM-based embedders. Scaling or domain-tuning does not fix this. Quantity-aware fine-tuning and late-interaction numeracy injection are the main proposed remedies.

### Cited Findings
- **"Revealing the Numeracy Gap: An Empirical Investigation of Text Embedding Models"** (Deng, Duan, Tang, Yang; HKUST; EACL 2026 Findings) — [arXiv 2509.05691](https://arxiv.org/abs/2509.05691), [ACL 2026.findings-eacl.289](https://aclanthology.org/2026.findings-eacl.289) **[fetched]**
  - Setup: 13 models on synthetic financial text. The task is to pick, by cosine similarity, which of 2 candidate answers that differ only in numbers matches the question.
  - Overall results:
    - About 54% average across 18 variants; 51.9% on the original set.
    - Encoder models average about 51%; LLM-based models about 56%.
    - Fin-E5 scored 51.7, text-embedding-3-small 52.7, Qwen3-Embedding-8B 53.7, MiniLM-L6 50.6.
  - By number type:
    - Accuracy falls with digit count: 1-digit 55.9, 4-digit 50.0.
    - Decimals: about 51.
    - Comma-formatted numbers like "3,035": 50.5, which the authors link to tokenization splits.
    - "%"/"percentage" formats: about 60.
  - Dates and years were explicitly excluded.
  - Conclusion: scaling and number-heavy pretraining are not enough; numbers need special handling.
- **"Numbers Matter! Bringing Quantity-awareness to Retrieval Systems"** (Almasian, Bruseva, Gertz; Findings of EMNLP 2024) — [arXiv 2407.10283](https://arxiv.org/abs/2407.10283), [ACL 2024.findings-emnlp.707](https://aclanthology.org/2024.findings-emnlp.707) **[search]**
  - Two methods: (a) an unsupervised index that ranks quantities separately from text; (b) fine-tuning neural IR models with quantity-aware query/document representations, without architecture changes.
  - Introduces the FinQuant and MedQuant benchmarks, with queries like "iPhone XS with price under $1500". Reports significant improvements on quantity-centric queries. Exact numbers not retrieved.
  - Code: github.com/satya77/QuantityAwareRankers.
- **NumColBERT: "Non-Intrusive Numeracy Injection for Late-Interaction Retrieval Models"** (2026). It reuses FinQuant/MedQuant. Only the title and a mention were seen; content not verified — [arXiv 2605.10109](https://arxiv.org/abs/2605.10109) **[search]**
- **FinMTEB** (Tang & Yang; EMNLP 2025)
  - Benchmark: 64 datasets, 7 task types, English and Chinese.
  - Fin-E5: an e5-Mistral-7B-Instruct fine-tune trained on persona-based synthetic finance data; ranks first on FinMTEB.
  - Domain models significantly beat general models, and MTEB scores do not correlate with FinMTEB scores.
  - Sources: [arXiv 2502.10990](https://arxiv.org/abs/2502.10990), [ACL 2025.emnlp-main.179](https://aclanthology.org/2025.emnlp-main.179/), earlier version [arXiv 2409.18511](https://arxiv.org/abs/2409.18511) **[search]**
- **"Utilizing Metadata for Better RAG"** (Yousuf, Xu, Sharma, Neeser, Latimer, Ramakrishnan; ECIR 2026; RAGMATE-10K benchmark on SEC filings) — [arXiv 2601.11863](https://arxiv.org/abs/2601.11863) **[fetched]**
  - Setup: frozen embedders (bge-m3 and OpenAI text-embedding-3-small).
  - Metadata prefix: a "company:...;form:...;section:...;year:..." header prepended to each chunk. With bge-m3 on general queries it raised Context@5 from 26.67 to 61.67, cut average matched rank from 16.45 to 6.97, and cut retrieval failure from 30% to 3.3%. OpenAI deeper queries: Context@5 from 31.67 to 65.00.
  - Late fusion (a separate metadata index) was much weaker: bge-m3 general Context@5 was 30.00. A unified weighted-sum dual encoder (α≈0.3-0.6) roughly matched prefix.
  - Company and year fields were the strongest disambiguators; there was no separate year ablation.
- **Metadata-Driven RAG for Financial QA** uses LLM-generated metadata for filtering, query rewriting and metadata-enriched chunk embeddings, and beats baseline RAG — [arXiv 2510.24402](https://arxiv.org/abs/2510.24402) **[search]**
- **FinSage** combines metadata-aware semantic search, hybrid sparse-dense retrieval and a domain-tuned reranker for filings — [arXiv 2504.14493](https://arxiv.org/abs/2504.14493) **[search]**
- **"Adaptation of Embedding Models to Financial Filings via LLM Distillation"** is directly relevant, but only its title and URL were seen — [arXiv 2512.08088](https://arxiv.org/abs/2512.08088) **[search, not read]**
- Financial QA datasets often used for retrieval evaluation **[known, verify]**:
  - FinQA (Chen et al., EMNLP 2021) — [arXiv 2109.00122](https://arxiv.org/abs/2109.00122)
  - TAT-QA (Zhu et al., ACL 2021) — [arXiv 2105.07624](https://arxiv.org/abs/2105.07624)
  - FinanceBench (Islam et al., 2023), with 10,231 questions over public filings — [arXiv 2311.11944](https://arxiv.org/abs/2311.11944)
- Practitioner example: Phil Schmid fine-tunes bge-base-en-v1.5 on about 7k synthetic Q/context pairs from NVIDIA's 10-K, using MatryoshkaLoss(MNRL) at 768/512/256/128/64 dimensions. The model card lists NDCG@10 ≈ 0.790 and Recall@10 ≈ 0.901 at 768-d. Before/after numbers were not retrieved — [blog](https://www.philschmid.de/fine-tune-embedding-model-for-rag), [model card](https://huggingface.co/philschmid/bge-base-financial-matryoshka) **[search]**

### Inferences
- The measured TTWO symptom, where numeric and period questions rank the relevant chunk at 68-307, matches the numeracy-gap finding. Fine-tuning alone may not create real numeracy in a 33M model. Exact-match channels are cheap, proven fixes: BM25 on number and period tokens, a metadata prefix, and symbolic filters.
- The metadata-prefix result (Context@5 more than doubled with frozen bge-m3) is the cheapest high-evidence intervention. It needs no training, only re-embedding 4,579 chunks, which takes seconds to minutes on MPS.
- FinMTEB's "MTEB score does not predict finance score" result argues for building a small in-domain evaluation set rather than trusting leaderboard choices.

### Gaps
- There is no published numeracy evaluation of bge-small, and none on period or date tokens: the numeracy-gap paper excluded dates.
- Numbers Matter's finance scores and NumColBERT's method details were not retrieved.

## Q3. Hard-negative mining and contrastive losses for small data

### Takeaway
Hard negatives help a lot, but naive top-k mining picks up false negatives. Positive-aware filtering, such as NV-Retriever's "keep negatives scoring at most 95% of the positive", or cross-encoder denoising (RocketQA) fixes this. In TTWO, the wrong-period twin of a passage is a *true* hard negative only if the query names the period. That makes period-swapped negatives unusually clean.

### Cited Findings
- **NV-Retriever** (Moreira et al., 2024) — [arXiv 2407.15831](https://arxiv.org/abs/2407.15831) **[search; primary paper, numbers from search summary]**
  - TopK-PercPos keeps candidate negatives whose teacher score is at most 95% of the positive's score.
  - Ablation on e5-large-unsupervised (avg NDCG@10): Naive Top-K 0.5407, TopK-MarginPos (δ=0.05) 0.5835, TopK-PercPos (95%) 0.5856.
  - NV-Retriever-v1 scored 60.9 on MTEB Retrieval, ranking first in July 2024.
  - sentence-transformers' `mine_hard_negatives` utility exposes similar relative-margin options (from background knowledge, not verified here).
- Background papers **[known, verify]**:
  - **ANCE** (Xiong et al., ICLR 2021) mines negatives globally from an asynchronously refreshed ANN index of the model being trained — [arXiv 2007.00808](https://arxiv.org/abs/2007.00808)
  - **RocketQA** (Qu et al., NAACL 2021) uses cross-batch negatives, denoised hard negatives (a cross-encoder filters likely false negatives) and data augmentation — [arXiv 2010.08191](https://arxiv.org/abs/2010.08191)
  - **DPR** (Karpukhin et al., EMNLP 2020) uses in-batch negatives plus one BM25 hard negative — [arXiv 2004.04906](https://arxiv.org/abs/2004.04906)
  - **BGE / C-Pack** (Xiao et al., 2023) describes the bge training recipe: contrastive pretraining, then fine-tuning with mined hard negatives and instructions — [arXiv 2309.07597](https://arxiv.org/abs/2309.07597)
- TMRL used 4 hard negatives per query together with LoRA — [arXiv 2601.05549](https://arxiv.org/html/2601.05549v1) **[fetched]**
- The standard loss is MultipleNegativesRankingLoss (InfoNCE with in-batch negatives plus optional explicit hard negatives), wrapped in MatryoshkaLoss in Schmid's financial fine-tune — [model card](https://huggingface.co/philschmid/bge-base-financial-matryoshka) **[search]**

### Inferences
- **Candidate novelty: "period-swapped template negatives".**
  - For each chunk from Q2 FY2027, its aligned twin chunk from Q2 FY2026 (or another quarter) is a guaranteed true negative for a query naming FY2027. It is also maximally hard, since it shares 85-99% of the wording.
  - The twin needs no teacher filtering, unlike mined negatives in ANCE, RocketQA or NV-Retriever. Number-perturbed synthetic copies of a chunk (same text, numbers altered) are a second source.
  - None of the papers found builds negatives from aligned cross-period versions of the same templated document. The closest are TMRL's Allen-relation negative *queries* and the numeracy-gap paper's number-perturbed candidates, which were used for evaluation only.
- With small data (about 5-50k pairs), use MNRL with 1-4 explicit hard negatives. Watch for duplicate positives within a batch: two chunks from twin quarters in the same batch become false in-batch negatives unless the query is period-specific. The sentence-transformers NoDuplicates batch sampler helps (background knowledge).

### Gaps
- No paper found quantifies hard-negative benefits for a model as small as about 33M on a corpus of about 5k chunks.
- NV-Retriever's exact Mistral-based numbers were not confirmed from the paper.

## Q4. Synthetic query generation for domain adaptation

### Takeaway
LLM-generated queries reliably adapt retrievers and rerankers to new domains. GPL gives up to +9.3 nDCG@10. Promptagator beats ColBERTv2 with 8 examples, and its reranker adds +5.0. Open 6B models (InPars-v2) and a 4B model (TMRL's Qwen3-4B) have been used successfully, so a local 4-12B model is adequate. Round-trip consistency filtering matters.

### Cited Findings
- **GPL: Generative Pseudo Labeling** (Wang, Thakur, Reimers, Gurevych; NAACL 2022) — [arXiv 2112.07577](https://arxiv.org/abs/2112.07577) **[fetched abstract]**
  - Pipeline: a T5 generator creates queries, a dense retriever mines negatives, and a cross-encoder assigns pseudo-label margins (MarginMSE).
  - Results: up to 9.3 nDCG@10 over an out-of-box state-of-the-art dense retriever on 6 domain datasets. Adding TSDAE pretraining gives +1.4 average.
  - GPL's cross-encoder pseudo-labelling naturally handles false negatives (background inference).
- **Promptagator** (Dai et al., ICLR 2023) — [arXiv 2209.11755](https://arxiv.org/abs/2209.11755) **[search]**
  - Setup: 8 labelled examples per task, with FLAN 137B as the generator and round-trip consistency filtering.
  - Results: dual encoders beat ColBERTv2 (trained on MS MARCO) by more than 1.2 nDCG@10 on average across 11 retrieval sets. Rerankers trained on the same data add another 5.0.
- **InPars-v2** (Jeronymo et al., 2023) — [arXiv 2301.01820](https://arxiv.org/abs/2301.01820) **[search]**
  - Uses open-source GPT-J-6B instead of OpenAI curie.
  - A BM25 + monoT5 reranker fine-tuned on InPars-v2 data reached state of the art on BEIR at the time. Code, data and models are released. Weak on Touché and ArguAna.
- InPars Toolkit (reproducible pipeline; notes Promptagator code was not released) — [arXiv 2307.04601](https://arxiv.org/abs/2307.04601) **[search]**
- Original InPars (Bonifacio et al., 2022) — [arXiv 2202.05144](https://arxiv.org/abs/2202.05144) **[known, verify]**
- doc2query (Nogueira et al., 2019) predates the 2020 window, as does docTTTTTquery — [arXiv 1904.08375](https://arxiv.org/abs/1904.08375) **[known, verify]**
- TMRL generated temporal positive and negative queries with **Qwen3-4B-Instruct** — [arXiv 2601.05549](https://arxiv.org/html/2601.05549v1) **[fetched]**
- Fin-E5 was trained on persona-based synthetic finance data — [arXiv 2502.10990](https://arxiv.org/abs/2502.10990) **[search]**

### Inferences
- For 4,579 chunks, generate 3-10 queries per chunk with a local 4-12B LLM (Qwen3-4B/8B, Gemma-class) to get about 15-45k pairs. Force each query to state the period (fiscal quarter and year) and, for numeric chunks, to ask for a specific metric. Filter round-trip with BM25 or the current retriever: keep a query only if its source chunk is in the top k.
- Generating "period-ambiguous" queries (no period named) as a separate class could teach the router when to ask for clarification or default to the latest period. That is a design idea, not evidence-backed.

### Gaps
- No paper found reports synthetic-query adaptation on a corpus as small as about 131 documents. GPL's and BEIR's smallest corpora are larger.
- No measured throughput for 4-12B generation on a 16 GB Mac.

## Q5. Matryoshka, instruction, LoRA/adapters, metadata-conditioned embeddings

### Takeaway
Two approaches have direct evidence. Metadata-as-text prefixing works with frozen models (Context@5 roughly doubled). LoRA-based temporal Matryoshka adaptation (TMRL) adds time awareness without forgetting. A learned temporal subspace combined with a metadata prefix has not been tried on templated financial documents.

### Cited Findings
- Matryoshka Representation Learning (Kusupati et al., NeurIPS 2022) — [arXiv 2205.13147](https://arxiv.org/abs/2205.13147) **[known, verify]**
- Follow-ups cited in TMRL: Matryoshka-Adaptor (Yoon et al. 2024) and SMEC (Zhang et al. 2025) — [arXiv 2601.05549](https://arxiv.org/html/2601.05549v1) **[fetched]**
- TMRL's design: temporal subspace in the first t dimensions, LoRA r=4, merged weights, no routing; aimed at avoiding the forgetting seen with full fine-tuning — [arXiv 2601.05549](https://arxiv.org/html/2601.05549v1) **[fetched]**
- Metadata conditioning on SEC filings — [arXiv 2601.11863](https://arxiv.org/abs/2601.11863) **[fetched]**
  - Prefix headers and a unified weighted-sum dual encoder (α≈0.3-0.6) both work well with frozen models; late fusion is weak.
  - Downside: prefixing requires re-embedding when metadata changes.
  - The 8-field schema includes fiscal_year_end, period_of_report and filed_date.
- Schmid's financial fine-tune uses MatryoshkaLoss over 768→64 dimensions on bge-base — [blog](https://www.philschmid.de/fine-tune-embedding-model-for-rag) **[search]**
- TempRetriever fuses separate date embeddings with semantic embeddings — [arXiv 2502.21024](https://arxiv.org/abs/2502.21024) **[search]**

### Inferences
- For bge-small (384-d), one possible design reserves the first 32-64 dimensions as a "period subspace" trained with period-swapped negatives, TMRL-style. At query time, a parsed period could also feed a symbolic period vector into that slice. This is a hybrid of TMRL and TempRetriever and is untested.
- bge-v1.5 models use a query instruction prefix ("Represent this sentence for searching relevant passages:"). Keep it consistent between fine-tuning and inference (background knowledge, verify on the model card).

### Gaps
- No study found combines a metadata prefix with contrastive fine-tuning on near-duplicate periodic documents.
- No LoRA-vs-full fine-tuning comparison exists for models under 100M parameters.

## Q6. Cross-encoder rerankers for domain and period confusion

### Takeaway
Rerankers trained on synthetic in-domain queries give large gains: Promptagator +5.0 nDCG@10, InPars-v2 SOTA on BEIR. No source shows that a reranker fixes period confusion between near-identical documents, though fine-tuning on period-swapped pairs is a natural extension. A reranker can only fix what reaches its candidate pool, and dense recall places the right chunk at rank 68-307, so hybrid or BM25 candidate generation stays necessary.

### Cited Findings
- Promptagator: rerankers trained on the generated data add another 5.0 nDCG@10 — [arXiv 2209.11755](https://arxiv.org/abs/2209.11755) **[search]**
- InPars-v2: BM25 + monoT5 fine-tuned on synthetic data reached BEIR SOTA — [arXiv 2301.01820](https://arxiv.org/abs/2301.01820) **[search]**
- monoT5 ("Document Ranking with a Pretrained Sequence-to-Sequence Model", Nogueira et al., Findings of EMNLP 2020) — [arXiv 2003.06713](https://arxiv.org/abs/2003.06713) **[known, verify]**
- FinSage uses a domain-tuned reranker for filings QA — [arXiv 2504.14493](https://arxiv.org/abs/2504.14493) **[search]**
- GPL uses a cross-encoder as teacher for pseudo-labels, so a domain reranker can also distil into bge-small — [arXiv 2112.07577](https://arxiv.org/abs/2112.07577) **[fetched abstract]**

### Inferences
- A cross-encoder reads the query and passage jointly, so it can in principle match the query token "FY2027" to the passage's period. Whether off-the-shelf bge-reranker or MiniLM rerankers do this reliably is untested. Measure it on the TTWO eval set before training anything.
- Cost: a MiniLM-L6 cross-encoder reranking the top 50-100 candidates on CPU or MPS is typically tens to hundreds of ms per query (background estimate, not sourced).

### Gaps
- No paper found evaluates rerankers on period or number discrimination among near-duplicates.
- No sourced latency or cost figures for bge-reranker-base or v2-m3 on Apple MPS.

## Q7. Practical costs, forgetting, evaluation

### Takeaway
Published configurations (TMRL: A100, batch 256, 5 epochs, LoRA r=4) are heavier than needed for a 33M model. Catastrophic forgetting of general semantic retrieval is a documented risk of temporal fine-tuning, and LoRA, merging (TSM) or distillation losses (TMRL) are the published mitigations. Evaluation should use a held-out set of period and numeric queries plus a semantic or general set (TMRL used NQ) to detect forgetting.

### Cited Findings
- Fine-tuning for temporal retrieval degrades semantic retrieval through catastrophic forgetting; TMRL keeps NQ roughly stable with LoRA and distillation and CKA losses — [arXiv 2601.05549](https://arxiv.org/html/2601.05549v1) **[fetched]**
- TSM's motivation is that prior temporal methods degrade ordinary-query accuracy; merging preserves it — [arXiv 2507.06782](https://arxiv.org/abs/2507.06782) **[search]**
- TMRL hyperparameters: AdamW, lr 1e-4, batch 256, 4 hard negatives, 5 epochs, 1x A100-80GB; no wall-clock time given — [arXiv 2601.05549](https://arxiv.org/html/2601.05549v1) **[fetched]**
- The RAGMATE-10K metrics (Context@K, Title@K, average matched rank, failure rate) are a template for measuring "did we get the right filing/period" — [arXiv 2601.11863](https://arxiv.org/abs/2601.11863) **[fetched]**

### Inferences
- Rough estimate, not sourced: bge-small at sequence length 256, batch 32-64 with 1 hard negative, and 20k pairs is about 300-600 steps per epoch. That should take minutes per epoch on a T4 or P100 and roughly 2-4x longer on an M-series Mac's MPS. Measure before committing.
- Recommended evaluation:
  - Stratified test queries (period-specific numeric; period-specific semantic; period-agnostic semantic), reporting Recall@k, MRR and "wrong-period@1 rate".
  - A frozen general benchmark slice (a few BEIR/MTEB retrieval sets) to check forgetting.
  - The training-free baselines to beat: metadata prefix plus BM25 hybrid plus the existing router.
- Candidate novel combinations found in no source:
  - (a) period-swapped aligned-twin hard negatives from templated quarterly releases;
  - (b) number-perturbed synthetic negatives used for *training*, not only evaluation;
  - (c) a TMRL-style period subspace combined with a metadata prefix on a sub-100M model;
  - (d) a reranker fine-tuned specifically on period-swapped pairs;
  - (e) a fiscal-calendar-aware period parser feeding both the filter and the embedding.

### Gaps
- No measured T4, P100 or MPS training times for bge-small at this data scale were found in this session.
- The paper "Adaptation of Embedding Models to Financial Filings via LLM Distillation" ([arXiv 2512.08088](https://arxiv.org/abs/2512.08088)) was found but not read, and may contain relevant cost and gain figures.

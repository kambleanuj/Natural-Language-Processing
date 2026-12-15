# Self-verification, adaptive retrieval, abstention and calibrated selective prediction in RAG (2020-2026)

Scope: evidence for designing the "verify -> retrieve again or abstain" component of an evidence-first QA system running gemma3 4B/12B via Ollama on a 16 GB Mac (Kaggle as the secondary compute). Our measured problems: (a) the LLM does not decline unanswerable questions on its own; (b) the rule+NLI claim verifier catches 96% of perturbed claims but raises false alarms; (c) the LLM YES/NO self-check is precise but misses about 18% of errors; (d) there is one fixed retry round.

Verification legend: **[V]** means the number or claim was checked against the primary source (arXiv abstract, paper HTML, or official leaderboard) during this research session. **[M]** means it comes from my prior knowledge of the paper and was NOT re-fetched this session. The URL is real, but the report writer should treat the number as "verify before quoting".

---

## 1. Adaptive / self-reflective RAG methods: what each does, gains, requirements, small-model feasibility

### Takeaway
The training-free, inference-time methods (CRAG-style retrieval grading with thresholds, IRCoT/Self-Ask decomposition, CoVe-style factored verification, FLARE-style confidence triggers) can be built on gemma3 via Ollama. Self-RAG and RA-ISF need fine-tuned models, and DRAGIN needs attention internals that Ollama does not expose. CRAG is the strongest template for a three-way gate (confident / ambiguous / wrong) with tuned upper and lower thresholds, driven by a small (0.77B) evaluator that beat ChatGPT at judging retrieval quality.

### Cited Findings
**Corrective RAG (CRAG), Yan, Gu, Zhu, Ling, arXiv 2401.15884 (2024)**
- [V] A "lightweight retrieval evaluator" scores the retrieved documents. Its confidence triggers one of three actions: **Correct** (at least one doc above the upper threshold, so the docs are refined into "knowledge strips"), **Incorrect** (all docs below the lower threshold, so they are discarded and web search is used), or **Ambiguous** (both are combined). A decompose-then-recompose step filters irrelevant text. — [CRAG HTML](https://arxiv.org/html/2401.15884v3)
- [V] The evaluator is a fine-tuned T5-large (about 0.77B parameters), compared with the 7B LLaMA-2 critic in Self-RAG. — [CRAG HTML](https://arxiv.org/html/2401.15884v3)
- [V] The thresholds are tuned per dataset (upper, lower): PopQA (0.59, -0.99), Biography (0.95, -0.91), PubHealth/ARC (0.5, -0.91). — [CRAG HTML](https://arxiv.org/html/2401.15884v3)
- [V] Evaluator accuracy on PopQA retrieval quality: T5 evaluator 84.3%, ChatGPT 58.0%, ChatGPT-CoT 62.4%, ChatGPT few-shot 64.7%. — [CRAG HTML](https://arxiv.org/html/2401.15884v3)
- [V] Gains with a plain LLaMA2-7B generator: RAG to CRAG goes from 50.5 to 54.9 on PopQA, 48.9 to 59.5 on PubHealth, and 43.4 to 53.7 on ARC-Challenge. With the SelfRAG-LLaMA2-7b generator, Self-CRAG reaches 61.8 on PopQA and 86.2 FActScore on Biography. — [CRAG HTML](https://arxiv.org/html/2401.15884v3)
- [V] Self-RAG reflection tokens are brittle on an un-tuned model. Self-RAG run on plain LLaMA2-7B scored 29.0 on PopQA and 0.7 on PubHealth (authors' reproduction). — [CRAG HTML](https://arxiv.org/html/2401.15884v3)

**Self-RAG, Asai, Wu, Wang, Sil, Hajishirzi, arXiv 2310.11511 (2023)**
- [V] Trains a single LM (7B/13B) to retrieve on demand and to critique its own output with special "reflection tokens". Reported to outperform ChatGPT and retrieval-augmented Llama2-chat on open-domain QA, reasoning, fact verification and long-form citation accuracy. — [arXiv](https://arxiv.org/abs/2310.11511)
- [M] Training pipeline: GPT-4 labels reflection tokens (Retrieve, IsRel, IsSup, IsUse) on samples, a critic LM is trained on those labels, and the critic then annotates a corpus used to train the generator offline. It was published at ICLR 2024 (oral). — [arXiv](https://arxiv.org/abs/2310.11511)

**FLARE (Active RAG), Jiang et al., arXiv 2305.06983, EMNLP 2023**
- [M] Generates a tentative next sentence. If any token falls below a probability threshold, it uses that sentence (with low-confidence tokens masked, or turned into questions) as a retrieval query and regenerates. It needs token log-probabilities and no training. — [arXiv](https://arxiv.org/abs/2305.06983)

**Adaptive-RAG, Jeong et al., NAACL 2024**
- [V] A small classifier predicts query complexity and routes each query to no retrieval, single-step retrieval or iterative multi-step retrieval. The classifier labels are collected automatically from the system's own outcomes plus dataset bias. The official repo trains **t5-large**. The paper reports gains in both accuracy and efficiency over adaptive baselines. — [ACL Anthology](https://aclanthology.org/2024.naacl-long.389); [GitHub](https://github.com/starsuzi/Adaptive-RAG)

**DRAGIN, Su et al., arXiv 2403.10081 (2024)**
- [V] Decides "when and what to retrieve" from the LLM's real-time information needs during generation, and reports superior performance on 4 knowledge-intensive datasets. — [arXiv](https://arxiv.org/abs/2403.10081)
- [M] Its components are RIND (a retrieval trigger that combines token uncertainty, attention-based token importance and semantic filtering) and QFS (query formulation from self-attention over the context). It is training-free but needs access to attention weights. Published at ACL 2024. — [arXiv](https://arxiv.org/abs/2403.10081)

**Self-Ask (Press et al., arXiv 2210.03350), IRCoT (Trivedi et al., ACL 2023, arXiv 2212.10509), ReAct (Yao et al., ICLR 2023, arXiv 2210.03629)**
- [M] Self-Ask: the model asks itself explicit follow-up sub-questions, each answerable by search, which narrows the "compositionality gap". — [arXiv](https://arxiv.org/abs/2210.03350)
- [M] IRCoT interleaves retrieval with each chain-of-thought step. It reports up to about 21 points better retrieval and about 15 points better QA on HotpotQA, 2WikiMultihopQA, MuSiQue and IIRC, and also helps small models (Flan-T5). — [arXiv](https://arxiv.org/abs/2212.10509)
- [M] ReAct interleaves "Thought / Action (search) / Observation" steps. It is prompt-only. — [arXiv](https://arxiv.org/abs/2210.03629)

**RA-ISF, Liu et al., arXiv 2403.06840 (ACL Findings 2024)**
- [M] Iterative self-feedback with three modules: self-knowledge ("can I answer without retrieval?"), passage relevance, and question decomposition when passages are irrelevant. The modules are small models fine-tuned on distilled labels. — [arXiv](https://arxiv.org/abs/2403.06840)

**Chain-of-Verification (CoVe), Dhuliawala et al., arXiv 2309.11495 (2023)**
- [V] Four steps: draft an answer, plan verification questions, answer those questions independently (so they are not biased by the draft), and produce the final verified answer. It reduces hallucination on Wikidata list questions, closed-book MultiSpanQA and long-form biographies. — [arXiv](https://arxiv.org/abs/2309.11495)
- [M] The "factored" variant, where each verification question is answered in a separate prompt without the draft in context, works best. Precision on Wikidata list questions with Llama-65B rose from about 0.17 to about 0.36. — [arXiv](https://arxiv.org/abs/2309.11495)

### Inferences
- **Most transferable: CRAG's three-zone gate.** Our system already has verifier scores. Replace "one fixed retry" with **accept** (score at or above the upper threshold), **retry with a reformulated or decomposed query** (between thresholds), and **abstain or say no evidence** (below the lower threshold). Our corpus is closed, so CRAG's web-search fallback would become "broaden retrieval": a larger k, BM25+dense, or the query-decomposition path from Self-Ask/IRCoT.
- The CRAG result that a 0.77B fine-tuned evaluator beats prompted ChatGPT (84.3% vs 58-65%) suggests that a small trained cross-encoder or NLI evaluator will judge evidence sufficiency better than prompting gemma3. This supports keeping the independent NLI verifier as the main signal rather than relying on LLM self-assessment.
- **Self-RAG is not feasible as-is.** It needs a fine-tuned generator, and reflection tokens fail on un-tuned models (PopQA 29.0 and PubHealth 0.7 on plain LLaMA2-7B). Fine-tuning gemma3 to emit reflection tokens is possible with QLoRA on Kaggle but is out of proportion for a course project. Borrow the *idea* (separate IsRel / IsSup / IsUse judgements) as prompted or NLI checks instead.
- **DRAGIN needs attention weights**, which Ollama does not expose. It would require running gemma3 through HF transformers or MLX, which is feasible for 4B on a 16 GB Mac but adds a second runtime.
- **FLARE needs token logprobs.** Whether the installed Ollama version returns logprobs is unverified (see Gaps). If it does, a cheap FLARE-style signal (minimum token probability inside the answer span) can serve as a further uncertainty feature.
- **Adaptive-RAG's router idea is cheap.** A small classifier (or a few rules) on question type (numeric, multi-hop, comparison) could decide when to start with decomposition rather than retrying after a failure.
- **Use factored CoVe for the LLM self-check.** It addresses the 18% miss rate, because the verification question is answered without the draft in context, which reduces confirmation bias. The cost is one extra gemma3 call per claim.

### Gaps
- Exact headline numbers for Self-RAG, FLARE, DRAGIN and RA-ISF were not re-fetched; the abstract pages give no numbers.
- No paper found evaluating CRAG, Self-RAG or DRAGIN specifically with Gemma-3 4B/12B. Behaviour at 4B is extrapolated.
- Whether the user's Ollama version exposes per-token logprobs was not verified. This should be checked locally.

---

## 2. Abstention and selective prediction (risk-coverage, AURC, selective QA, calibration, unanswerability, conformal methods)

### Takeaway
Treat "answer or abstain" as selective prediction. Train or fit a separate **calibrator** on top of the QA system's signals and pick a threshold on the risk-coverage curve. Kamath et al. showed that a learned calibrator beats raw model confidence (56% vs 48% coverage at 80% accuracy). Sufficient-context work shows that combining a "does the context suffice?" signal with model confidence raises the share of correct answers among answered questions by 2-10%. Conformal methods (conformal factuality, C-RAG) add finite-sample guarantees from a small labelled calibration set.

### Cited Findings
- [V] **Selective QA under domain shift (Kamath, Jia, Liang, ACL 2020):** a calibrator is trained to predict when the QA model is wrong, and the system abstains when it is. It answers 56% of questions at 80% accuracy, versus 48% using softmax probability. Training the calibrator on even different out-of-domain data helps. — [arXiv 2006.09462](https://arxiv.org/abs/2006.09462)
- [M] Their calibrator was a random forest over features such as top softmax probabilities and passage, question and answer lengths. — [arXiv 2006.09462](https://arxiv.org/abs/2006.09462)
- [V] **Kadavath et al. 2022, "Language Models (Mostly) Know What They Know":** larger models are well calibrated on multiple-choice and true/false formats. **P(True)** (propose an answer, then judge it) works for open-ended tasks and improves when the model sees several of its own samples before judging. **P(IK)** can be trained but generalises worse to new tasks, and it rises appropriately when relevant source material is in context. — [arXiv 2207.05221](https://arxiv.org/abs/2207.05221)
- [V] **Sufficient Context (Joren et al., Google, arXiv 2411.06037, v3 April 2025):** introduces a "sufficient context" autorater and a selective generation method that combines it with model confidence. This improves the fraction of correct answers among responses by 2-10% for Gemini, GPT and **Gemma**. — [arXiv](https://arxiv.org/abs/2411.06037)
  - [M] The paper also reports that models often answer instead of abstaining even when the context is insufficient, and that RAG can *reduce* abstention compared with closed-book. The venue is believed to be ICLR 2025; the arXiv page lists no venue. — [arXiv](https://arxiv.org/abs/2411.06037)
- [V] **"Don't Hallucinate, Abstain" (Feng et al., ACL 2024):** compares calibration-, training- and prompting-based abstention baselines and proposes multi-LLM cooperative or competitive probing. Up to 19.3% better abstain accuracy than the strongest baseline (3 LLMs, 4 QA tasks). — [arXiv 2402.00367](https://arxiv.org/abs/2402.00367)
- [V] **UAEval4RAG (arXiv 2412.12300):** synthesises unanswerable queries grounded in a given knowledge base using a six-category taxonomy. It scores "unanswered ratio" and "acceptable ratio" and finds that retriever and prompt choices shift the trade-off between answering correctly and rejecting. A later paper (arXiv 2510.11956) criticises it for low complexity and overlap with parametric knowledge. — [UAEval4RAG](https://arxiv.org/html/2412.12300v3); [2510.11956](https://arxiv.org/html/2510.11956v2)
- [V] **AbstentionBench (Meta FAIR, arXiv 2506.09038, 2025):** 20 datasets covering unknown answers, underspecification, false premises, subjective questions and stale information. Reasoning fine-tuning degrades abstention by about 24% on average, and scale helps little. — [arXiv](https://arxiv.org/abs/2506.09038v1)
- [V] **RefusalBench (arXiv 2510.10390):** generates diagnostic selective-refusal tests for RAG by perturbing standard QA datasets. — [arXiv](https://www.arxiv.org/pdf/2510.10390)
- [V-snippet only] **DeclineCraft (arXiv 2610.28340):** a RAG abstention benchmark. In the search snippet, premise denials on unanswerable questions fall from 32.4% (no retrieval) to 13.8% (single-shot RAG). Only the snippet was seen, so this is unverified. — [arXiv PDF](https://arxiv.org/pdf/2610.28340)
- [M] **RGB benchmark (Chen et al., AAAI 2024)** tests "negative rejection" (declining when no retrieved document contains the answer) and found it a major weakness of LLMs. — [arXiv 2309.01431](https://arxiv.org/abs/2309.01431)
- [M] **Trust-Align / Trust-Score (Song et al., ICLR 2025)** aligns LLMs to refuse when the documents do not support an answer and to cite grounded attributions. It is evaluated on ASQA, QAMPARI and ELI5. — [arXiv 2409.11242](https://arxiv.org/abs/2409.11242)
- **Conformal methods:**
  - [V] **Conformal factuality (Mohri & Hashimoto, arXiv 2402.10978):** splits the output into claims, scores each claim, and removes low-scoring claims (making the output less specific) until a conformal threshold gives the target correctness. Gives 80-90% correctness guarantees while keeping most of the output, using "very few" human-annotated calibration samples (FActScore, NQ, MATH). — [arXiv](https://arxiv.org/abs/2402.10978)
  - [V] **C-RAG (Kang et al., ICML 2024):** conformal risk analysis certifying an upper bound ("conformal generation risk") on RAG generation risk, including under distribution shift. RAG gives lower certified risk than a bare LLM when retrieval quality is non-trivial. — [arXiv 2402.03181](https://arxiv.org/abs/2402.03181)
  - [M] **Conformal Language Modeling (Quach et al., ICLR 2024):** samples candidates until a calibrated stopping rule guarantees, with high probability, that at least one acceptable answer is in the set, and also rejects low-quality samples. — [arXiv 2306.10193](https://arxiv.org/abs/2306.10193)
  - [M] **Cherian, Gibbs & Candès (NeurIPS 2024):** conditional and level-adaptive conformal methods that keep more claims than Mohri & Hashimoto while giving guarantees conditional on question features. — [arXiv 2406.09714](https://arxiv.org/abs/2406.09714)
  - [M] **Learn-then-Test (Angelopoulos et al. 2021)** and **Conformal Risk Control (Angelopoulos et al. 2022)** provide general machinery to pick a threshold that controls any bounded risk, such as "wrong answer rate among answered questions". — [LTT 2110.01052](https://arxiv.org/abs/2110.01052); [CRC 2208.02814](https://arxiv.org/abs/2208.02814)
- [M] **Risk-coverage and AURC:** selective risk is the error rate on answered items, coverage is the fraction answered, and AURC is the area under the risk-coverage curve (lower is better). These come from Geifman & El-Yaniv (NeurIPS 2017) and Geifman et al. (ICLR 2019, which introduced AURC/E-AURC). Both predate 2020 but are the standard definitions. — [Geifman & El-Yaniv 2017](https://arxiv.org/abs/1705.08500); [Geifman et al. 2019](https://arxiv.org/abs/1805.08206)

### Inferences
- Our finding that gemma3 does not decline on its own matches Sufficient Context, RGB and AbstentionBench. **Abstention should be a pipeline decision, not a prompt instruction.**
- Recommended decision rule: abstain if *(evidence insufficient)* OR *(combined verifier score < tau)*. The evidence-sufficiency check can be NLI between the question+answer and the evidence, or a prompted "does the context contain the answer?" autorater, as in Sufficient Context.
- Report **risk-coverage curves, AURC, and selective accuracy at fixed coverage** (e.g. accuracy at 80% coverage, coverage at 90% accuracy), plus an **unanswerable-question split** (abstain recall on unanswerables, false-abstain rate on answerables). UAEval4RAG's taxonomy can generate unanswerable questions from our own corpus.
- **Conformal fit for a course project:** split conformal on 100-300 labelled (question, answer, correct?) items is cheap (a sort and a quantile) and gives a defensible statement of the form "with probability at least 1-delta, the error rate among answered questions is at most alpha". Mohri & Hashimoto's claim-level back-off maps directly onto our claim verifier: drop unsupported claims rather than the whole answer.

### Gaps
- No published RAG-abstention numbers for Gemma-3 4B/12B specifically. Sufficient Context covers Gemma (version not confirmed from the abstract).
- The exact calibration-set sizes used in Mohri & Hashimoto were not retrieved ("very few" per the abstract).
- DeclineCraft (2610.28340) was seen only as a search snippet; its contents are unverified.

---

## 3. Claim-level verification of generated answers: which small verifiers work and how they are trained

### Takeaway
Small, purpose-trained grounding checkers are close to frontier LLMs. MiniCheck-Flan-T5-L (0.8B) scores 75.0 and FactCG-DeBERTa-L (0.4B) 75.6 on LLM-AggreFact, against 75.9 for GPT-4o, and Bespoke-MiniCheck-7B scores 77.4. These are trained on *synthetic, deliberately hard* errors, and should replace or augment generic NLI in our verifier to cut false alarms. FActScore/SAFE give the decomposition-into-atomic-claims protocol, and RARR gives the revise-instead-of-reject idea.

### Cited Findings
- [V] **MiniCheck (Tang, Laban, Durrett, EMNLP 2024):** MiniCheck-FT5 (770M) reaches GPT-4 accuracy at about 400x lower cost. It is trained on GPT-4-synthesised data whose structured generation creates realistic but hard errors, teaching the model to check every fact in a claim and to combine information across sentences. The paper introduces the LLM-AggreFact benchmark. — [arXiv 2404.10774](https://arxiv.org/abs/2404.10774)
- [V] **LLM-AggreFact leaderboard** (11 datasets: CNN, XSum, MediaS, MeetB, WiCE, REVEAL, ClaimVerify, FactCheck, ExpertQA, LFQA, RAGTruth):
  - Bespoke-MiniCheck-7B: 77.4
  - Granite Guardian 3.3 (8B): 76.5
  - gpt-4o-2024-05-13: 75.9
  - FactCG-DeBERTa-L (0.4B): 75.6
  - MiniCheck-Flan-T5-L (0.8B): 75.0
  - Llama-3.3-70B-Instruct: 74.5
  - Top entries: about 79.5 (27B-class or undisclosed models)

  The leaderboard page does not name its metric; the MiniCheck paper uses balanced accuracy [M]. — [LLM-AggreFact](https://llm-aggrefact.github.io/)
- [V] **RAGTruth (Niu et al., 2024):** about 18,000 naturally generated RAG responses from several LLMs, with human annotations at case and word level, including hallucination intensity. A relatively small LLM fine-tuned on RAGTruth is competitive with prompted GPT-4 at detection. — [arXiv 2401.00396](https://arxiv.org/abs/2401.00396)
- [M] **FActScore (Min et al., EMNLP 2023):** splits long-form text into atomic facts and checks each against a knowledge source. ChatGPT scored about 58% on biographies. The automated estimator approximates human FActScore with under 2% error. — [arXiv 2305.14251](https://arxiv.org/abs/2305.14251)
- [M] **SAFE (Wei et al., "Long-form factuality in large language models", NeurIPS 2024):** an LLM agent splits a response into facts and checks each with Google Search. It agrees with crowdworkers about 72% of the time, wins 76% of sampled disagreements, and is about 20x cheaper. — [arXiv 2403.18802](https://arxiv.org/abs/2403.18802)
- [M] **RARR (Gao et al., ACL 2023):** post-hoc "research and revise". It generates verification queries, retrieves evidence, and makes minimal edits to unsupported content while preserving the original text. — [arXiv 2210.08726](https://arxiv.org/abs/2210.08726)
- [M] **AlignScore (Zha et al., ACL 2023):** a RoBERTa-based (125M/355M) unified alignment function trained on about 4.7M examples from 7 task types (NLI, QA, paraphrase, fact verification, etc.). It splits the context into chunks and the claim into sentences, then aggregates. It matched or beat much larger ChatGPT/GPT-4-based metrics on SummaC/TRUE at the time. — [arXiv 2305.16739](https://arxiv.org/abs/2305.16739)
- [M] **SummaC (Laban et al., TACL 2022):** sentence-level NLI between every document sentence and every summary sentence, aggregated zero-shot (SummaC-ZS) or with a learned convolution (SummaC-Conv). This fixes the granularity mismatch that makes document-level NLI fail. — [arXiv 2111.09525](https://arxiv.org/abs/2111.09525)
- [M] **AttrScore (Yue et al., EMNLP Findings 2023):** classifies citation support as *attributable / extrapolatory / contradictory*, using fine-tuned small models or prompted LLMs. The "extrapolatory" class (claim goes beyond the evidence) is exactly the RAG over-claiming case. — [arXiv 2305.06311](https://arxiv.org/abs/2305.06311)
- [M] **TRUE (Honovich et al., NAACL 2022):** standardises 11 consistency datasets into binary labels scored by ROC AUC. Large NLI (T5-11B on ANLI) and QA/QG-based metrics were strongest, and ensembles helped. — [arXiv 2204.04991](https://arxiv.org/abs/2204.04991)
- [M] **Lynx (Patronus AI, 2024):** an open 8B/70B hallucination judge for RAG with the HaluBench benchmark. — [arXiv 2407.08488](https://arxiv.org/abs/2407.08488)
- [M] **SelfCheckGPT (Manakul et al., EMNLP 2023):** zero-resource sampling consistency. Several responses are sampled and each sentence is checked against the samples (via NLI, QA or a prompt). It needs about 5-20 samples per answer. — [arXiv 2303.08896](https://arxiv.org/abs/2303.08896)
- [M] **Semantic entropy (Farquhar et al., Nature 2024):** clusters sampled answers by bidirectional entailment, and high entropy over meaning clusters flags confabulation. — [Nature](https://www.nature.com/articles/s41586-024-07421-0)

### Inferences
- **Fixing false alarms:** generic NLI checkers (MNLI/ANLI-trained) are known to misfire on paraphrase, multi-sentence evidence and numbers. That is the motivation for SummaC's sentence-level aggregation, AlignScore's chunking and MiniCheck's hard synthetic training. Swapping our NLI model for **MiniCheck-Flan-T5-L / MiniCheck-DeBERTa** or **FactCG-DeBERTa-L** (all at or below 0.8B, CPU/MPS-friendly) is the most direct way to cut false alarms while keeping high recall.
- **Bespoke-MiniCheck-7B** is believed to be available in the Ollama library as `bespoke-minicheck` [M, verify]. At about 4-5 GB quantised it fits alongside gemma3 4B on 16 GB, but not alongside 12B. Granite Guardian 3.x is likewise believed to be on Ollama [M, verify].
- **Revise instead of reject:** RARR and Mohri-style claim back-off suggest a middle action between "retry" and "abstain": drop or rewrite only the unsupported claims and return a hedged partial answer.
- **Sampling-based signals** (SelfCheckGPT, semantic entropy) cost about 5-10 extra gemma3 generations per question. They are affordable on Kaggle GPUs for offline evaluation, but expensive interactively on a Mac with 12B.

### Gaps
- FactCG paper details (venue, training recipe) were not fetched; only its leaderboard row was verified.
- No head-to-head of MiniCheck vs AlignScore vs generic NLI specifically on *numeric* claims (e.g. financial figures) was found. The rule-based numeric checker probably remains necessary.
- The leaderboard metric name was not shown on the page (balanced accuracy per the MiniCheck paper [M]).

---

## 4. Combining multiple verification signals (NLI, numeric, LLM self-check) into one calibrated score

### Takeaway
Evidence favours a **simple learned meta-classifier** (logistic regression, LinearSVC or a small tree ensemble) over heterogeneous signals, followed by explicit calibration (Platt/isotonic) and a threshold chosen on the risk-coverage curve or by conformal risk control. HALT-RAG (NLI ensemble + lexical features + meta-classifier + calibrated abstention) is the closest published analogue to our design. Kamath et al. is the classic proof that a feature-based calibrator beats raw confidence. A paper fusing *numeric + NLI + LLM self-check* specifically was not found, so that combination is a credible novelty claim.

### Cited Findings
- [V] **HALT-RAG (Goswami & Kurra, arXiv 2509.07475, Sept 2025):** features from an ensemble of two frozen off-the-shelf NLI models plus lightweight lexical signals feed a simple task-adapted meta-classifier. It produces calibrated probabilities with a precision-constrained abstention policy. HaluEval 5-fold out-of-fold F1: QA 0.9786, summarisation 0.7756, dialogue 0.7391. — [arXiv](https://arxiv.org/abs/2509.07475)
- [V] HALT-RAG reports that the best meta-classifier is task-specific (LinearSVC best for QA). — [search summary of HALT-RAG HTML](https://arxiv.org/html/2509.07475v1)
- [V] A combined uncertainty + semantic-drift score reportedly improves calibration on RAGTruth QA. A related argument: uncertainty tracks RAG hallucination risk only when the evidence actually constrains the answer. — [arXiv 2510.21538](https://arxiv.org/html/2510.21538v1) (seen via search summary only)
- [V] A caution: embedding-based graph-consistency features did not transfer across model families as a hallucination signal. — [ACL 2026 long.73](https://aclanthology.org/2026.acl-long.73/) (search summary only)
- [V] Kamath et al.: a learned calibrator beats softmax confidence for selective QA (56% vs 48% coverage at 80% accuracy). — [arXiv 2006.09462](https://arxiv.org/abs/2006.09462)
- [V] Sufficient Context: combining a context-sufficiency signal with self-rated confidence gives a 2-10% gain in correct-among-answered. — [arXiv 2411.06037](https://arxiv.org/abs/2411.06037)
- [V] Feng et al.: multi-model probing (one model checking another) beats single-model calibration and prompting baselines by up to 19.3% abstain accuracy. — [arXiv 2402.00367](https://arxiv.org/abs/2402.00367)
- [M] **TRUE** found that ensembling an NLI metric with a QA-based metric improved consistency detection over either alone. — [arXiv 2204.04991](https://arxiv.org/abs/2204.04991)
- [M] **LM-Polygraph** (Fadeeva et al., EMNLP 2023 demo; benchmark by Vashurin et al., TACL 2025) is an open library and benchmark of many uncertainty estimators (logprob-, sampling-, verbalised- and density-based) with *prediction-rejection ratio* (PRR) as the selective-generation metric. It is useful for computing many features cheaply and comparing them. — [arXiv 2311.07383](https://arxiv.org/abs/2311.07383); [arXiv 2406.15627](https://arxiv.org/abs/2406.15627)

### Inferences (design and candidate novel combinations)
- **Proposed combined verifier ("abstention head"):** per answer, compute a feature vector:
  - x1 = minimum MiniCheck/NLI support probability over claims
  - x2 = mean support probability
  - x3 = fraction of claims flagged
  - x4 = numeric-rule mismatch flag or count
  - x5 = factored-CoVe LLM self-check (YES = 1)
  - x6 = retrieval score (top-1 / margin)
  - x7 = evidence-sufficiency judgement
  - x8 (optional) = answer token logprob or self-consistency agreement across 3 samples

  Fit **L2-regularised logistic regression** (interpretable weights, well calibrated by construction; add Platt or isotonic scaling if needed) on a few hundred labelled items. This needs no GPU.
- **Why combining should help, given our measured problems:** the rule+NLI verifier has high recall and lower precision, while the LLM self-check has high precision and lower recall. These are *complementary error profiles*. An OR-rule maximises recall and an AND-rule maximises precision; a learned weighting can sit at a better operating point than either. This is the core argument, and it should be checked empirically on our own labels.
- **Candidate novel combination 1: conformal three-zone controller.** Use the calibrated combined score s with two conformally chosen thresholds:
  - accept if s ≥ τ_hi, where τ_hi is chosen with Learn-then-Test / conformal risk control so that the error rate among accepted answers is at most α with probability at least 1-δ
  - abstain if s < τ_lo
  - between the two, **retrieve again** (decomposed or reformulated query, larger k), with a retry budget of up to N rounds instead of one

  This merges CRAG's three-action gate with conformal risk control. We found no paper doing exactly this with a heterogeneous numeric+NLI+self-check verifier for RAG (absence of evidence, not proof).
- **Candidate novel combination 2: claim-level conformal back-off plus retry.** Apply Mohri & Hashimoto per claim, using our combined claim score as the conformity score. Claims below threshold trigger a *targeted* re-retrieval for that claim only (RARR-style). Claims still unsupported after the retry are removed, and the answer is hedged or abstains if the core claim is removed.
- **Candidate novel combination 3: retry-aware calibration.** Calibrate separately for first-pass and post-retry answers, because the score distribution shifts after re-retrieval. Conformal guarantees need exchangeability within each stage.
- **Practical cost on a 16 GB Mac:** gemma3 4B (Q4, about 3 GB) + MiniCheck-FT5/DeBERTa (under 1 GB) + logistic regression is comfortable. gemma3 12B (Q4, about 8 GB) + a 0.4-0.8B checker also fits. Bespoke-MiniCheck-7B with 12B is tight. Calibration fitting is trivial in scikit-learn. The sampling-based features (x8) are best computed on Kaggle for the evaluation set.

### Gaps
- HALT-RAG's exact NLI models, calibration method and ECE were not in the abstract.
- No published ablation found that quantifies the gain of adding an LLM self-check on top of NLI in RAG verification. This is an open, testable question for our project.
- No source found for the optimal number of retry rounds in iterative RAG under a fixed latency budget.

---

## 5. Evaluating the verifier independently of the generator

### Takeaway
Evaluate the verifier as a **binary classifier on (claim, evidence) pairs with fixed gold labels**, separate from end-to-end QA accuracy. Use human-annotated natural errors (RAGTruth, LLM-AggreFact datasets, or our own labels) in addition to synthetic perturbations, because synthetic perturbations overstate recall: they are easier and differently distributed than natural errors, which is the reason MiniCheck had to design "realistic but challenging" errors. Report balanced accuracy / ROC-AUC / PR-AUC per error type, then calibration (ECE, reliability diagrams), then the selective-QA metrics of the whole system.

### Cited Findings
- [V] LLM-AggreFact evaluates checkers on fixed human-labelled (document, claim) pairs from 11 datasets, *independent of any generator in the loop*. This is a ready-made external test set for our verifier. — [LLM-AggreFact](https://llm-aggrefact.github.io/); [MiniCheck](https://arxiv.org/abs/2404.10774)
- [V] RAGTruth provides about 18k naturally generated RAG responses with human word-level hallucination labels. It is the natural held-out set for RAG-specific detection, and it is included in LLM-AggreFact. — [arXiv 2401.00396](https://arxiv.org/abs/2401.00396)
- [V] MiniCheck's training data emphasises "realistic but challenging" synthetic errors. This implies naive perturbations are an easier target than natural errors. — [arXiv 2404.10774](https://arxiv.org/abs/2404.10774)
- [M] TRUE standardised factual-consistency evaluation as binary labels and recommended **ROC AUC**, threshold-free and comparable across metrics, rather than correlation with human scores. — [arXiv 2204.04991](https://arxiv.org/abs/2204.04991)
- [M] FActScore validated its automatic estimator against human atomic-fact labels (error under 2%). SAFE validated against crowdworkers (72% agreement, 76% win rate on disagreements). Both are examples of verifier-vs-human agreement protocols. — [FActScore](https://arxiv.org/abs/2305.14251); [SAFE](https://arxiv.org/abs/2403.18802)
- [V] UAEval4RAG and RefusalBench show how to build unanswerable or perturbed test cases *from your own corpus* for abstention evaluation. — [UAEval4RAG](https://arxiv.org/html/2412.12300v3); [RefusalBench](https://www.arxiv.org/pdf/2510.10390)
- [M] LM-Polygraph's Prediction-Rejection Ratio and AURC-style metrics measure how well a score ranks errors for rejection, independent of the score's scale. — [arXiv 2406.15627](https://arxiv.org/abs/2406.15627)

### Inferences (suggested protocol for the exam)
1. **Frozen verifier test set, three strata:**
   - (a) synthetic perturbations of gold claims, by type: numeric change, entity swap, negation, unsupported addition, temporal shift
   - (b) *natural* errors: real gemma3 outputs on our corpus, hand-labelled supported/unsupported (target about 150-300 claims; two annotators on a subset for Cohen's kappa)
   - (c) an external slice: a RAGTruth / LLM-AggreFact subset for comparability with published checkers

   The verifier never sees which generator produced the claim.
2. **Metrics per stratum and per error type:** recall (error catch rate), false-alarm rate on supported claims, balanced accuracy, ROC-AUC, PR-AUC, ECE. The current "96% catch" number is stratum (a) only. Stratum (b) will likely be lower and must be reported.
3. **Calibration fit and threshold selection on a separate split** from the test split. Report conformal coverage achieved on the test split against the target.
4. **System-level selective QA:**
   - risk-coverage curve and AURC
   - selective accuracy at fixed coverage
   - abstain recall on unanswerable questions and false-abstain rate on answerable questions
   - comparison of "no verifier", "NLI only", "self-check only", "combined", "combined + retry"
5. **Generator-independence check:** run the same verifier on outputs from two generators (gemma3 4B and 12B). If verifier metrics hold across both, the verifier is not tuned to one generator's error style.

### Gaps
- No standard protocol found specifically for "verifier evaluated independently of generator" in RAG beyond the benchmark practice above. The protocol is a synthesis.
- No published estimate found of the gap between synthetic-perturbation recall and natural-error recall for NLI checkers. Our stratum (a) vs (b) comparison would itself be a contribution.

# Adaptive retrieval, learned stopping, and learned routing between a fixed RAG pipeline and an agent (2022-2026)

Context: TTWO Investigator (about 131 Take-Two documents; local gemma3 4B/12B; TriGate logistic-regression checker with accept / search again / abstain). The open decision is, for each question TriGate sends back, whether to run the fixed second search or the LangGraph agent, or to abstain. There are hundreds of auto-labelled "bank" questions. The 69 human-checked evaluation questions must never be used for training.

Verification note: numbers marked "verified" were read from the arXiv HTML/abstract pages in this session. Mechanism-only descriptions of well-known papers (Self-RAG, FLARE, DRAGIN, SKR, RetrievalQA, FrugalGPT) come from the arXiv IDs given, but their headline numbers were NOT re-read in this session and appear under Gaps instead.

## 1. Adaptive-RAG (Jeong et al., NAACL 2024): query-complexity routing

### Takeaway
Adaptive-RAG trains a small T5 classifier, using labels derived from which strategy succeeded (preferring the simplest), to route between no-retrieval, single-step and multi-step RAG. It lands between single-step and multi-step on accuracy at much lower cost than multi-step, but never beats always-multi-step on accuracy. The classifier is only about 55% accurate, and it sits far below an oracle router. That gap is the main lesson: the oracle headroom is large, and a learned router captures only a little of it.

### Cited Findings
- Classifier: T5-Large (about 770M). T5-Small (60M) and T5-Base (223M) were also tested, with "no significant performance difference". Three labels: A = no retrieval, B = single-step, C = multi-step. Trained with cross-entropy, AdamW, lr 3e-5, best validation epoch. — [Adaptive-RAG, arXiv 2403.14403](https://arxiv.org/html/2403.14403v2)
- Labels come from outcomes. A if the no-retrieval model is correct. B if no-retrieval fails but single-step succeeds (the simpler strategy wins ties). Unsolved queries fall back to a dataset-bias label: B for single-hop datasets, C for multi-hop datasets. 400 queries were sampled and annotated per dataset over 6 datasets (about 2,400 total; the total is inferred, not stated). — [arXiv 2403.14403](https://arxiv.org/html/2403.14403v2)
- Setup: SQuAD, NQ, TriviaQA (single-hop) and MuSiQue, HotpotQA, 2Wiki (multi-hop). BM25 retriever. Generators FLAN-T5-XL (3B), FLAN-T5-XXL (11B) and GPT-3.5-Turbo. — [arXiv 2403.14403](https://arxiv.org/html/2403.14403v2)
- Results, averaged over 6 datasets (verified). Time is relative to single-step.

  | Generator | Method | F1 | Acc | Steps | Time |
  |---|---|---|---|---|---|
  | FLAN-T5-XL | Single-step | 44.31 | 38.87 | 1.00 | 1.00 |
  | FLAN-T5-XL | Multi-step | 48.85 | 43.70 | 4.69 | 8.81 |
  | FLAN-T5-XL | Adaptive-RAG | 46.94 | 42.10 | 2.17 | 3.60 |
  | FLAN-T5-XL | Oracle router | 56.28 | 49.90 | 1.28 | 2.11 |
  | GPT-3.5 | Multi-step | 50.87 | 49.70 | 2.81 | 3.33 |
  | GPT-3.5 | Adaptive-RAG | 50.91 | 48.97 | 1.03 | 1.46 |
  | GPT-3.5 | Oracle router | 62.80 | 58.57 | 0.50 | 1.03 |

  — [arXiv 2403.14403](https://arxiv.org/html/2403.14403v2)
- Classifier accuracy (FLAN-T5-XL labels): 54.52% overall. Per class: 30.52% no-retrieval, 66.28% single-step, 65.45% multi-step. — [arXiv 2403.14403](https://arxiv.org/html/2403.14403v2)
- The authors' own limitations: automatic labels may be wrong, a "noticeable" gap remains to the oracle, there are only 3 levels, and each experiment was run once. — [arXiv 2403.14403](https://arxiv.org/html/2403.14403v2)
- Critique and replacement, MBA-RAG (bandit). A DistilBERT (66M) policy over the same 3 arms, trained epsilon-greedy with reward = EM minus lambda × step cost. Averages with FLAN-T5-XL: MBA-RAG 38.80 EM / 48.61 F1 / 1.80 steps. Adaptive-RAG re-implemented with DistilBERT: 34.37 / 43.80 / 1.69. Adaptive-RAG as reported: 37.17 / 46.94 / 2.17. It is worse than Adaptive-RAG on HotpotQA EM (40.6 vs 42.0) and better on 2Wiki (49.4 vs 40.6). The training-set size was not stated. — [MBA-RAG, arXiv 2412.01572](https://arxiv.org/html/2412.01572v4)
- Critique, Probing-RAG. On Gemma-2B, a re-run of Adaptive-RAG averaged 26.8% accuracy, below no-retrieval (29.2%) and single-step (27.4%). Probing-RAG reached 35.8%. — [Probing-RAG, arXiv 2410.13339](https://arxiv.org/html/2410.13339v2)
- Critique, the large-scale comparison. In a comparison of 35 methods on LLaMA-3.1-8B with 6 QA datasets (500 questions each), simple uncertainty-estimation (UE) methods matched complex adaptive pipelines on QA, beat them on single-hop, and were much cheaper. Adaptive-RAG's self-knowledge ROC-AUC was 0.71 (2Wiki) and 0.64 (MuSiQue). — [Moskvoretskii et al., arXiv 2501.12835](https://arxiv.org/html/2501.12835v2)

### Inferences
- The labelling recipe transfers directly to TTWO: for each bank question, run both the fixed second search and the agent, then label by which succeeded, preferring the cheaper one on ties. Questions where neither succeeds are natural "abstain" labels, rather than being forced into a dataset-bias class as Adaptive-RAG does.
- With about 2,400 labels, a 770M classifier reached only about 55% three-way accuracy. A few hundred TTWO labels will not support fine-tuning a transformer router. A logistic regression on a handful of features is the realistic ceiling.
- Adaptive-RAG's gains come mostly from cost (fewer steps), not accuracy. For TTWO, the realistic win from routing is "agent only when needed", plus abstention, not a large accuracy jump.

### Gaps
- Adaptive-RAG does not report seed variance or the size of its test split per dataset in the parts read. Router stability across seeds is unknown.

## 2. When-to-retrieve methods: Self-RAG, CRAG, FLARE, DRAGIN, SeaKR, Probing-RAG, UAR, SKR, RetrievalQA

### Takeaway
Two families exist. One trains a small external evaluator or classifier: CRAG's T5-large evaluator, Adaptive-RAG, UAR's value heads, and Probing-RAG's 5 MB probe. The other uses untrained internal-uncertainty triggers: FLARE, DRAGIN, SeaKR. Independent re-evaluations show that cheap logit-based uncertainty features plus a simple classifier are as good as complex pipelines and far cheaper. CRAG is the clearest case of a small trained evaluator triggering corrective actions with large gains.

### Cited Findings
- **CRAG** (Yan et al. 2024): a T5-large (about 0.77B) retrieval evaluator. It was trained on PopQA (about 14k samples minus 1,399 held out). Positives are passages tied to the gold Wikipedia subject; negatives are similar-looking but irrelevant retrieved passages. It scores each document in [-1, 1]. Two thresholds give Correct (refine), Incorrect (web search) or Ambiguous (both), e.g. PopQA (0.59, -0.99). Evaluator accuracy on PopQA: 84.3%, vs ChatGPT 58.0%, ChatGPT with CoT 62.4% and few-shot 64.7%. — [CRAG, arXiv 2401.15884](https://arxiv.org/html/2401.15884)
- CRAG gains with a LLaMA2-7B generator: PopQA 50.5 to 54.9, PubHealth 48.9 to 59.5, ARC 43.4 to 53.7, Biography FactScore 44.9 to 47.7. With the SelfRAG-LLaMA2-7B generator: PubHealth 39.0 to 75.6, ARC 53.2 to 68.6. — [arXiv 2401.15884](https://arxiv.org/html/2401.15884)
- **Probing-RAG** (Baek et al., Findings NAACL 2025): a fully connected probe (about 5 MB) on intermediate hidden states (layers 6-14 summed) of Gemma-2B. It was trained on 26,060 examples from HotpotQA, NQ and TriviaQA, label-balanced. Label 1 if the CoT answer is correct (no retrieval needed). Average accuracy over 5 datasets: 35.8, vs no-retrieval 29.2, single-step 27.4, Adaptive-RAG 26.8, DRAGIN 25.1, FLARE 21.3. Total retrieval calls: 1,988, vs Adaptive-RAG 3,068, FLARE 5,317 and DRAGIN 13,570. — [arXiv 2410.13339](https://arxiv.org/html/2410.13339v2)
- **SeaKR** (Yao et al., ACL 2025): estimates uncertainty from FFN internal states. It triggers retrieval when uncertainty is high, and re-ranks snippets by how much they reduce uncertainty. It is untrained (no classifier). — [SeaKR, arXiv 2406.19215](https://arxiv.org/abs/2406.19215). An independent study found its self-knowledge ROC-AUC strong on single-hop (0.77 SQuAD, 0.78 TriviaQA) but weaker on multi-hop. — [arXiv 2501.12835](https://arxiv.org/html/2501.12835v2)
- **UAR** (Cheng et al., Findings EMNLP 2024): four binary criteria (intent-aware, knowledge-aware, time-aware, self-aware), each a lightweight classifier head on the LLM's shared encoding, combined by a decision procedure (UAR-Criteria). The authors note that the self-aware classifier can be a bottleneck on AR-Bench. — [UAR, arXiv 2406.12534](https://arxiv.org/abs/2406.12534); code at xiami2019/UAR.
- **Large-scale comparison** (Moskvoretskii et al. 2025): the 8 adaptive methods were IRCoT, Adaptive-RAG, FLARE, DRAGIN, Rowen (3 variants) and SeaKR, compared against 27 UE methods on LLaMA-3.1-8B-Instruct with BM25.
  - UE methods use fewer than 1 retrieval call and at most about 2 LM calls per question. Rowen uses about 29-80 LM calls, IRCoT about 2.7-4.4, and DRAGIN and SeaKR about 2-3 retrieval calls.
  - Classifiers on UE features were a threshold, LogReg, a depth-3 tree, kNN (k=15) and a 64x64 MLP.
  - Internal-state features "are harder to generalize" and the most sensitive to classifier choice.
  - Out-of-domain QA loss is typically under 4%, but self-knowledge degrades more.
  - All UE estimates together took under 1 hour, vs 6-36 hours for the end-to-end methods.

  — [arXiv 2501.12835](https://arxiv.org/html/2501.12835v2)
- **Self-RAG** (Asai et al., ICLR 2024): an LM trained to emit reflection tokens (Retrieve, IsRel, IsSup, IsUse), using a critic model distilled from GPT-4 judgements. It requires fine-tuning the generator (7B/13B). — [arXiv 2310.11511](https://arxiv.org/abs/2310.11511). In MBA-RAG's re-run with FLAN-T5-XL-scale settings, Self-RAG averaged 9.90 EM / 31.57 Acc, far below Adaptive-RAG. — [arXiv 2412.01572](https://arxiv.org/html/2412.01572v4)
- **FLARE** (Jiang et al., EMNLP 2023): forward-looking active retrieval, triggered when the tentative next sentence contains low-probability tokens. Untrained. — [arXiv 2305.06983](https://arxiv.org/abs/2305.06983)
- **DRAGIN** (Su et al., ACL 2024): triggers retrieval from token-level uncertainty, attention and semantic importance. Untrained. — [arXiv 2403.10081](https://arxiv.org/abs/2403.10081)
- **SKR** (Wang et al., Findings EMNLP 2023): elicits self-knowledge (whether the model knows the answer) from questions it has seen before, and retrieves only when the model is judged not to know. Variants include prompting, a small trained classifier, and kNN over training questions. — [arXiv 2310.05002](https://arxiv.org/abs/2310.05002)
- **RetrievalQA** (Zhang et al., Findings ACL 2024): a benchmark of short-form questions split into those needing external knowledge and those that do not, used to test whether LLMs or adaptive methods decide well when to retrieve. It proposes TA-ARE, a training-free, time-aware retrieval decision. — [arXiv 2402.16457](https://arxiv.org/abs/2402.16457)

### Inferences
- For TTWO the question is not "retrieve or not". TTWO always retrieves first, so these methods map to the signals used for the second decision. TriGate already plays the role of CRAG's evaluator: a calibrated accept / search-again / abstain gate.
- The cheapest high-value transfer is the large-scale comparison's recipe: compute logit-based uncertainty features from gemma3 (mean token entropy, max entropy, possibly sampled-answer agreement), add them to TriGate's features, and train a LogReg or a shallow tree. This is CPU-trainable on a few hundred examples.
- Ollama exposes token logprobs only in recent versions and does not expose hidden states. Probing-RAG and SeaKR-style internal probes would therefore need running gemma3 via transformers (Kaggle GPU). Probing-RAG also used 26k labels, which is far more than the bank provides.
- CRAG's evaluator needed about 12.6k labelled passages. A TTWO-specific relevance evaluator is plausible only if the bank's auto-labels give passage-level positives and negatives, which may be feasible because the bank comes from the corpus.

### Gaps
- Headline numbers for Self-RAG, FLARE, DRAGIN, SKR and RetrievalQA were not re-read in this session. Use their papers directly before quoting figures.
- No when-to-retrieve paper found evaluates on financial or SEC-style corpora.

## 3. Learned stopping, sufficiency, and abstention

### Takeaway
Google's "Sufficient Context" work defines sufficiency without needing gold answers. It shows an LLM autorater reaching about 0.93 F1, and it shows that a logistic regression combining a binary sufficiency label with the model's self-rated confidence improves selective-generation accuracy by 2-10%. This maps closely onto TriGate, and suggests adding a sufficiency feature to it.

### Cited Findings
- Definition: (Q, C) has sufficient context if there exists a plausible answer A' given C. No gold answer is needed, and the context may even contain a wrong answer. — [Joren et al., arXiv 2411.06037](https://arxiv.org/html/2411.06037)
- Autorater on 115 human-labelled instances:

  | Autorater | F1 | Accuracy | Needs gold answer? |
  |---|---|---|---|
  | Gemini 1.5 Pro, 1-shot | 0.935 | 0.930 | No |
  | Gemini 1.5 Pro, 0-shot | 0.878 | 0.870 | No |
  | FLAMe (24B) | 0.892 | 0.878 | No |
  | TRUE-NLI (T5-11B) | 0.818 | 0.826 | Yes |
  | "Contains GT" | 0.810 | 0.809 | Yes |

  — [arXiv 2411.06037](https://arxiv.org/html/2411.06037)
- Datasets: FreshQA (452), MuSiQue-Ans (500) and HotpotQA (500). About 55% of MuSiQue instances and about 56% of HotpotQA instances had insufficient context. — [arXiv 2411.06037](https://arxiv.org/html/2411.06037)
- Models answer correctly 35-62% of the time even with insufficient context, through parametric knowledge, yes/no questions, and gap-filling. Larger models (Gemini 1.5 Pro, GPT-4o, Claude 3.5) tend to answer wrongly rather than abstain when context is insufficient. Smaller models (Mistral 3, Gemma 2) hallucinate or abstain even when context is sufficient. — [arXiv 2411.06037](https://arxiv.org/html/2411.06037)
- Selective generation: a logistic regression on two signals, the sufficient-context bit and self-rated confidence (P(True) for open models), thresholded to abstain. It gave a 2-10% gain in accuracy-among-answered across Gemini, GPT and Gemma. Examples: Gemma 27B on HotpotQA gained over 10% in high-accuracy regions, and Gemini 1.5 Pro on HotpotQA over 5% near 70% coverage. There was no benefit for Gemma 27B on MuSiQue (base accuracy 18.4%). The training-set size for the LogReg is not stated. — [arXiv 2411.06037](https://arxiv.org/html/2411.06037)

### Inferences
- This is almost exactly TriGate's architecture (a LogReg over signals, thresholded). The concrete upgrade is to add (a) a sufficiency judgement from gemma3-12B, prompted with the paper's 1-shot autorater prompt (available on the authors' GitHub per the abstract page), and (b) P(True) self-confidence. A 2-feature LogReg is trainable on a few hundred bank questions on a CPU.
- "Insufficient context AND low confidence" is a natural trigger for search-again or the agent. "Insufficient after the second search" is a natural abstain trigger. That gives a learned stopping rule.
- Caveat: the sufficiency signal helped little when base accuracy was low (Gemma 27B on MuSiQue). Gemma3-4B may be in that regime on hard multi-hop TTWO questions, and its own sufficiency ratings will be noisier than Gemini's.

### Gaps
- No verified number was found for how well a 4B-12B open model performs as a sufficiency autorater. The paper's best autorater is Gemini 1.5 Pro. Measure this on held-out bank data, not on the 69 evaluation questions.

## 4. Model and strategy routers (RouteLLM, cascades, RAG vs agent, RAG vs long-context)

### Takeaway
Learned routers work when they have tens of thousands of labels or in-domain augmentation. With little in-domain data they fall to near random (RouteLLM on MMLU and GSM8K with Arena-only data). Recent large-scale studies show that tuned kNN routers match or beat complex learned routers, and that every router sits 10-30 points below the oracle. Direct "pipeline vs agent" studies find neither paradigm is universally better, and the agent costs about 1.5-3.6x more.

### Cited Findings
- **RouteLLM** (Ong et al. 2024): four router types (similarity-weighted ranking, matrix factorization, BERT-base classifier, Llama-3-8B classifier). They were trained on about 65k Chatbot Arena pairwise comparisons, routing between GPT-4 and Mixtral-8x7B. — [arXiv 2406.18665](https://arxiv.org/html/2406.18665)
  - On MT Bench, Arena-only training gave a BERT router 21.8% below random.
  - Adding about 120k GPT-4-judge labels (about $700) lifted all routers. Matrix factorization reached +60.4% APGR (average performance gap recovered).
  - On MMLU, Arena-only routers were near random. Adding about 1,500 in-domain gold-labelled MMLU questions (under 2% of the data) raised them to +14-20% APGR.
  - Cost saving at 95% GPT-4 quality on MT Bench was about 3.66x.

  — [arXiv 2406.18665](https://arxiv.org/html/2406.18665)
- **kNN vs learned routers** (Li 2025): a tuned kNN router "not only matches but often outperforms" state-of-the-art learned routers, and degrades less under distribution shift (about 2.6 vs 6.7 points). The author attributes this to strong locality in embedding space. — [arXiv 2505.12601](https://arxiv.org/abs/2505.12601v1)
- **The Routing Plateau** (Lu et al. 2026): 21 routing methods on 5 benchmarks. — [arXiv 2606.07587](https://arxiv.org/html/2606.07587)
  - The best router is 10.6-29.4 pp below the oracle.
  - The top-5 methods differ by only 0.22 pp on average.
  - kNN is top-2 on all 5 benchmarks.
  - Going from about 23k to about 302k training queries adds only 1.24 pp on average.
  - Hard queries (solvable by few models) cause 5.3-12.1x more wrong selections and account for 53-81% of the oracle gap.
  - Routers favour globally strong models.
  - Top routers disagree on up to 70% of queries yet differ by only 0.3-0.6 pp in accuracy ("error exchange").
- **Lightweight Query Routing for Adaptive RAG** (Bansal & Agarwal 2026): classifiers (LogReg, SVM, RF, kNN, MLP) on TF-IDF, MiniLM or 23 structural features predict query type on RAGRouter-Bench (about 7.7k queries). TF-IDF + SVM reached 93.2% accuracy and 0.928 macro-F1. Simulated token savings vs always-iterative RAG: 28.1%.
  - Caveats: labels are benchmark query types, not "which strategy succeeded"; the type-to-strategy mapping is simulated; there are no seeds or confidence intervals.
  - Optimising cost alone collapses the router to the cheapest paradigm.

  — [arXiv 2604.03455](https://arxiv.org/html/2604.03455v1)
- **"Is Agentic RAG worth it?"** (2026): compares Enhanced RAG (semantic router, HyDE rewriting, ELECTRA reranker) with an agentic RAG using gpt-4o and one RAG tool, on FIQA (finance), NQ, FEVER and CQADupStack. — [arXiv 2601.07711](https://arxiv.org/html/2601.07711v1)
  - Query rewriting NDCG@10 average: agentic 55.6 vs enhanced 52.8. Enhanced was slightly better on FIQA.
  - Document refinement NDCG@10: enhanced 49.5 vs agentic 43.9.
  - Intent handling on FEVER: enhanced 87.9 vs agentic 64.6.
  - The agent used about 2.7-3.9x the input tokens, about 1.5x the latency, and up to about 3.6x the cost.
  - Conclusion: "neither approach is universally better".
- **Self-Route** (Li et al. 2024): routes each query to RAG or a long-context LLM based on the model's self-reflection (it first asks whether the retrieved chunks are enough to answer). The abstract claims performance comparable to long-context at much lower compute. — [arXiv 2407.16833](https://arxiv.org/abs/2407.16833)
- Related pipeline-vs-agent routing work found but not read in full: RouteDRAG (learns when to invoke an agent in multimodal document RAG, from execution outcomes) — [arXiv 2610.36444](https://arxiv.org/pdf/2610.36444); BoundaryRouter (routes between a single LLM call and full agent execution using a small "early experience" memory without ground-truth labels) — [OpenReview](https://openreview.net/pdf/9d6af4ee2dda2b1f005464ffa1c3782554ec36e7.pdf); RAGRouter — [arXiv 2505.23052](https://arxiv.org/pdf/2505.23052).
- **FrugalGPT** (Chen et al. 2023): an LLM cascade with a learned scorer that decides whether to accept the current model's answer or escalate. — [arXiv 2305.05176](https://arxiv.org/abs/2305.05176)

### Inferences
- TTWO's situation (pipeline vs agent flips between dev and test, on about 21-26 questions) matches the "error exchange" and oracle-gap findings. Two strategies of similar average quality can win on different questions. An oracle router would gain, but a learned router on a few hundred labels will likely recover only a small part of that, with high variance.
- The best-supported design for small data is a kNN router (bge-small embeddings of the question, plus perhaps TriGate features), or a 2-5 feature LogReg. Train both on bank labels of the form "fixed-second-search correct?" and "agent correct?". Evaluate with repeated cross-validation on the bank, and only once on the 69 held-out questions.
- A cascade framing (FrugalGPT / Self-Route) fits TTWO naturally: always run the cheap fixed second search, re-score with TriGate, and escalate to the agent only if it still fails. This needs no router training at all and avoids predicting in advance.
- The RouteLLM finding that a small in-domain labelled set (about 1.5k) rescues a router suggests the auto-labelled bank is the correct training source. The size (hundreds, not thousands) is the binding constraint.

### Gaps
- Not found: a paper that trains a pipeline-vs-agent router on a few hundred examples and reports variance. RouteDRAG and BoundaryRouter were not read in full, so their data sizes and numbers are unverified.
- Self-Route's exact numbers (models, cost saving) were not extracted; only the abstract was read.

## 5. Contextual bandits and learning-to-defer for choosing retrieval strategies or retrievers

### Takeaway
Bandit formulations exist for both retrieval-strategy selection (MBA-RAG) and retriever selection (KG-RAG bandit, LTRR), but all are trained or evaluated on thousands of queries. None reports results with only a few hundred examples. The reward-with-cost-penalty design from MBA-RAG is the reusable idea.

### Cited Findings
- **MBA-RAG**: a DistilBERT policy over {0, 1, multi-step}, epsilon-greedy, reward = EM - lambda × C(steps). Hand-set rewards: single-hop 1 / 0.9 / 1 - step/10; multi-hop 4.3 / 2.3 / 1.15; -1 if none correct. Reported cost reduction is about 20% in retrieval steps. — [arXiv 2412.01572](https://arxiv.org/html/2412.01572v4)
- **Tang et al. (AAAI 2025)**: a lightweight LM used as a contextual multi-armed bandit to score retrieval methods per query on knowledge-graph RAG, updated online from feedback, targeting non-stationary settings. — [arXiv 2412.07618](https://arxiv.org/html/2412.07618v2)
- **LTRR** (SIGIR 2025): learning-to-rank over retrievers per query; routing can beat the best single retriever on synthetic QA. — [arXiv 2506.13743](https://arxiv.org/html/2506.13743v1)
- Later work found but not read in full: "Retriever Portfolios" (an offline-learned complementary retriever set plus a lightweight per-query router) — [arXiv 2605.31176](https://arxiv.org/html/2605.31176); NeuralUCB online LLM routing — [arXiv 2603.30035](https://arxiv.org/html/2603.30035v1); SLO-conditioned action routing for RAG — [arXiv 2601.00841](https://arxiv.org/html/2601.00841v1).

### Inferences
- With a fixed offline bank where both arms can be run on every question, full-information supervised labels are strictly better than bandit feedback. A bandit only helps when you can observe just the chosen arm's outcome (online use). For TTWO, run both arms offline and train a cost-sensitive classifier with an MBA-RAG-style reward (correct minus lambda × agent cost) instead of a bandit.
- Learning-to-defer maps onto "abstain or hand to a stronger path". No retrieval-specific learning-to-defer paper with small-data results was found.

### Gaps
- No verified learning-to-defer paper for RAG strategy choice was found in this session.
- No bandit paper reports performance at a few hundred training queries.

## 6. Does routing beat any single strategy? Failure modes with small training sets

### Takeaway
Oracle routing always beats any single strategy by a lot: in Adaptive-RAG, +6 to +9 accuracy points over always-multi-step at a third of the cost. Realised learned routers usually land between the best single strategy and the cheaper one, winning mainly on cost. On accuracy they sometimes fall below simple baselines: Adaptive-RAG on Gemma-2B was below no-retrieval, and RouteLLM was below random without in-domain data. With small or shifted data, routers default toward the globally strongest arm.

### Cited Findings
- Adaptive-RAG with FLAN-T5-XL: router 42.10 Acc vs always-multi-step 43.70 vs oracle 49.90. With GPT-3.5: 48.97 vs 49.70 vs 58.57. The learned router does not beat the best single strategy on accuracy, only on cost. — [arXiv 2403.14403](https://arxiv.org/html/2403.14403v2)
- MBA-RAG with DistilBERT (43.57 Acc) slightly exceeds Adaptive-RAG's reported multi-step result (43.70 is multi-step Acc in Adaptive-RAG; MBA-RAG's comparison table does not list multi-step). It is not a clear accuracy win over always-multi-step. — [arXiv 2412.01572](https://arxiv.org/html/2412.01572v4); [arXiv 2403.14403](https://arxiv.org/html/2403.14403v2)
- Probing-RAG (35.8) does beat every single strategy (no-retrieval 29.2, single-step 27.4) on Gemma-2B, with 26k training labels. — [arXiv 2410.13339](https://arxiv.org/html/2410.13339v2)
- The same router class can be below random without in-domain data (RouteLLM BERT, -21.8% APGR on MT Bench with Arena-only data). — [arXiv 2406.18665](https://arxiv.org/html/2406.18665)
- Routers concentrate on globally strong models. Hard queries dominate the oracle gap (53-81%). Top routers disagree on up to 70% of queries while differing by 0.3-0.6 pp, which means per-question decisions are unstable even when averages look stable. — [arXiv 2606.07587](https://arxiv.org/html/2606.07587)
- Internal-state features give "sharpest loss landscapes", are harder to generalize, and are most sensitive to classifier choice. Self-knowledge degrades out of domain. — [arXiv 2501.12835](https://arxiv.org/html/2501.12835v2)
- Cost-only objectives collapse routing to the cheapest strategy (60% savings at 0.231 macro-F1 for the majority baseline). — [arXiv 2604.03455](https://arxiv.org/html/2604.03455v1)

### Inferences (applied to TTWO)
- The dev/test flip on about 21-26 TriGate-returned questions is expected noise at that size: one question is about 4 pp. Evaluating a router on the 69 human questions will show the same instability. Report bootstrap CIs and use repeated k-fold on the bank for model selection.
- **Recommended, CPU-feasible plan in order of evidence strength:**
  1. **Cascade, no learning.** Fixed second search, then TriGate re-check, then agent only if it still fails, then abstain.
  2. **Add sufficiency and confidence features to TriGate.** Use gemma3-12B as sufficiency autorater plus P(True), following Sufficient Context. This needs a LogReg with about 2-6 features on a few hundred bank items.
  3. **Learned pipeline-vs-agent router.** Label each bank question by running both arms, then train a kNN (bge-small embeddings) or LogReg on TriGate features, failed-claim count, question type and fiscal-period flags. Use an MBA-RAG-style cost penalty. Compare against "always agent" and "always fixed", with CIs.
  4. **Probes on gemma hidden states** (Probing-RAG style), only on a Kaggle GPU via transformers. This is likely data-starved at a few hundred labels; Probing-RAG used 26k.
- **Risk: auto-label noise.** Adaptive-RAG explicitly flags its automatic labels as possibly wrong. Bank labels from automatic correctness checks will carry the same bias, so spot-check a sample by hand. Never use the 69 human-checked questions for this.

### Gaps
- No study found that measures learned-router variance as a function of training size in the 100-500 range for RAG strategy choice. This is the key unknown for TTWO and should be measured directly with learning curves on the bank.

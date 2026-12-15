# Contradiction / Knowledge-Conflict Detection and Conflict-Aware RAG (2020-2026)

Context for the writer: our system labels document pairs as contradiction / different_period / different_entity / different_scope / terminology / consistent, using structured fact slots (metric, basis, subject/scope, period, time window, source type, normalised values), a fixed rule order and an NLI fallback (19/21 on 21 dev pairs, hand-built). Hardware target: 16 GB Mac, local 4B-12B LLM.

Verification note: items marked [verified] were confirmed this session from arXiv/ACL/NeurIPS pages or search snippets of them. Items marked [not verified this session] are from prior knowledge and need a link check before citing.

## 1. Knowledge-conflict taxonomies and benchmarks: what labels and methods do they use?

### Takeaway
The literature splits conflicts by *where* they sit (context-memory, inter-context, intra-memory) and, more usefully for us, by *why* sources disagree (freshness/temporal, misinformation, complementary/underspecified, contested opinion, semantic divergence). The closest analogue to our 6-label scheme is the CONFLICTS benchmark from "DRAGged into Conflicts" (Google, 2025): 5 types, each with a required answer behaviour. Even frontier LLMs only reach 53-65% accuracy at predicting the conflict type, and giving the model the gold type lifts answer quality by about 13-30 points. Type identification is therefore the bottleneck, and it is the part our structured slots target.

### Cited Findings
- **Xu et al., "Knowledge Conflicts for LLMs: A Survey" (EMNLP 2024)** defines three categories: context-memory conflict (retrieved or prompt context vs parametric knowledge), inter-context conflict (pieces of context disagree with each other) and intra-memory conflict (the model's parameters hold inconsistent knowledge). It covers causes, model behaviour and solutions. Our task is pure inter-context conflict. [verified] — [arXiv 2403.08319](https://arxiv.org/abs/2403.08319); [ACL Anthology 2024.emnlp-main.486](https://aclanthology.org/2024.emnlp-main.486/)
- **CONFLICTS benchmark / "DRAGged into Conflicts" (Cattan et al., Google Research + Bar-Ilan, arXiv June 2025)** [verified] — [arXiv 2506.08500](https://arxiv.org/html/2506.08500v2):
  - It uses 5 conflict types, each with an expected behaviour. *No conflict*: answer directly. *Complementary information*: different but compatible answers, often from an underspecified query; consolidate them without framing a debate. *Conflicting opinions/research outcomes*: summarise the viewpoints neutrally. *Freshness / outdated information*: prefer the most recent, optionally noting the outdated source. *Misinformation*: ignore the false source.
  - 458 queries drawn from ConflictingQA, SituatedQA (Geo and Temp), FreshQA and QACC. Label counts: no conflict 161, complementary 115, opinions 115, freshness 62, misinformation 5.
  - Annotation: two expert annotators labelled independently, resolved disagreements by discussion, and a third expert did a final review. **No inter-annotator agreement score is reported.**
  - Conflict-type prediction accuracy (prompted LLM, taxonomy definitions plus 1-2 examples per class): Gemma 3 27B 53.9, Qwen 2.5 72B 53.1, GPT-4o 59.2, Gemini 2.0 Flash 60.5, Gemini 2.5 Flash 65.3.
  - Expected-behaviour accuracy, Vanilla → Pipeline (predict type, then answer) → Oracle (gold type given): Gemma 3 27B 59.4 → 71.6 → 87.6; GPT-4o 67.2 → 74.9 → 88.6; Gemini 2.5 Flash Thinking 68.3 → 76.6 → 89.3. Conflicting-opinion queries were hardest (36.2% Vanilla for Gemini 2.5 Flash Thinking).
  - The judge is a few-shot LLM evaluator that agreed with humans 89% of the time on 100 examples.
  - The paper does not train a classifier; type detection is prompting only.
- **WikiContradict (Hou et al., IBM, NeurIPS 2024 Datasets & Benchmarks)**: 253 human-annotated instances. Each has a question, two contradictory Wikipedia passages and two distinct answers, built from articles tagged as inconsistent or self-contradictory. It distinguishes explicit from implicit conflicts. The authors fine-tuned a Llama-3-70B judge that reaches F ≈ 0.8 against human judgements. Finding: "all models struggle to generate answers that accurately reflect the conflicting nature of the context, especially for implicit conflicts requiring reasoning." [verified] — [arXiv 2406.13805](https://arxiv.org/abs/2406.13805); [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c63819755591ea972f8570beffca6b1b-Abstract.html); [HF dataset](https://huggingface.co/datasets/ibm/Wikipedia_contradict_benchmark/raw/main/README.md)
- **ConflictBank (Su et al., NeurIPS 2024 D&B)**: three conflict causes, *misinformation*, *temporal* and *semantic*. About 7.45M claim-evidence pairs and 553k QA pairs, covering both retrieved-context and parametric conflicts. The data is synthetic, built from knowledge-graph facts. [verified] — [arXiv 2408.12076](https://arxiv.org/abs/2408.12076); [GitHub](https://github.com/zhaochen0110/conflictbank)
- **ClashEval (Wu, Wu & Zou, Stanford, NeurIPS 2024 D&B)**: more than 1,200 questions across 6 domains (drug dosages, Olympic records, locations, and others) with answers in the context perturbed from subtle to blatant. It measures context-memory conflict, not inter-context. Across 6 top models including GPT-4o, LLMs adopted incorrect retrieved content over their own correct prior more than 60% of the time. The further the perturbation from the truth, the less often it was adopted. Low token-probability confidence predicted adoption of the context. Metrics: accuracy, *prior bias* and *context bias*. [verified] — [arXiv 2404.10198](https://www.arxiv.org/abs/2404.10198); [code](https://github.com/kevinwu23/StanfordClashEval)
- **RAMDocs (Wang, Prasad, Stengel-Eskin, Bansal, UNC, 2025)** combines ambiguity (several valid answers), misinformation and noise, and varies how many documents support each answer. Llama-3.3-70B-Instruct reaches only 32.60 exact match. [verified] — [arXiv 2504.13079](https://arxiv.org/abs/2504.13079v2)
- **SituatedQA (Zhang & Choi, EMNLP 2021)** labels answers that depend on *temporal* or *geographic* context: roughly 16.5% of NQ-Open questions have context-dependent answers. This is the clearest precedent for our "different_period" and "different_entity/scope" labels as *non-contradictions*. [verified via search snippet] — [arXiv 2109.06157](https://arxiv.org/abs/2109.06157v1)
- **ContraDoc (Li, Raheja & Kumar, NAACL 2024)** is a human-annotated benchmark of self-contradictions within long documents, tested on GPT-3.5, GPT-4, PaLM 2 and LLaMA 2. GPT-4 did best but was unreliable on nuanced, context-dependent cases. **Negation and numeric contradictions were the easiest types, subjective ones the hardest.** [verified] — [ACL 2024.naacl-long.362](https://aclanthology.org/2024.naacl-long.362); [arXiv 2311.09182](https://arxiv.org/abs/2311.09182v2)

### Inferences
- Mapping to our labels: our *different_period* ≈ CONFLICTS "freshness" and ConflictBank "temporal". Our *different_entity/different_scope* ≈ CONFLICTS "complementary information" and SituatedQA geographic context. Our *terminology* ≈ ConflictBank "semantic" conflict. Our *contradiction* ≈ misinformation or genuine conflict. **No benchmark found separates scope vs entity vs terminology as distinct non-contradiction reasons.** That separation is our finer-grained contribution.
- The CONFLICTS Oracle-vs-Vanilla gap (about 20-28 points) is strong outside evidence that getting the *difference type* right matters more than the generator. Use it to justify investing in the typing step.
- ContraDoc's finding that numeric contradictions are "easy" assumes period, entity and scope are already aligned. In financial text, numeric mismatches are mostly *not* contradictions (different period or basis). Our slot normalisation addresses this confounder, which general benchmarks do not.

### Gaps
- None of these benchmarks reports inter-annotator agreement (kappa) for conflict *type* labels. CONFLICTS uses adjudication instead.
- There is no public benchmark with financial or company-report inter-document pairs labelled by difference type.

## 2. Conflict-aware RAG methods

### Takeaway
Methods fall into four groups. (a) Per-source isolation, then aggregation (MADAM-RAG). (b) Fact-level conflict surfacing before generation (FaithfulRAG, Astute RAG). (c) Credibility or recency metadata fed to the generator (Credibility-aware Generation). (d) Detect, classify, resolve pipelines (CONFLICTS "pipeline" prompting, ConflictRAG 2026). Explicit type-then-answer prompting is cheap and gives roughly +8 to +12 points of appropriate-behaviour accuracy. For a local 4B-12B model, per-source extraction plus a separate typing step is the most transferable pattern.

### Cited Findings
- **Astute RAG (Wang et al., Google Cloud AI Research + USC, ACL 2025)**: training-free and works with black-box models. It elicits the LLM's internal knowledge, iteratively consolidates internal and external passages *with source-awareness* (grouping consistent passages and separating conflicting ones), then picks the answer by reliability. Tested with Claude, Gemini and Mistral. It is the only method that matched or beat no-retrieval performance when all retrieved passages were unhelpful. [verified; exact per-model numbers not retrieved] — [arXiv 2410.07176](https://arxiv.org/abs/2410.07176); [ACL 2025.acl-long.1476](https://aclanthology.org/2025.acl-long.1476)
- **FaithfulRAG (Zhang et al., ACL 2025)** models conflicts at fact level. A "self-fact mining" module extracts the model's own facts about the question, aligns them with the retrieved context to locate conflicting facts, then runs a self-thinking step over the conflicts before answering. The authors report gains over state-of-the-art faithful-RAG baselines. It targets context-memory conflict. [verified] — [arXiv 2506.08938](https://arxiv.org/abs/2506.08938v2); [ACL 2025.acl-long.1062](https://aclanthology.org/2025.acl-long.1062); [code](https://github.com/DeepLearnXMU/Faithful-RAG)
- **MADAM-RAG (Wang et al., UNC, 2025)** gives each retrieved document its own agent, which answers from that document alone. The agents debate over several rounds, and an aggregator keeps several answers for ambiguous queries while dropping misinformation and noise. On Llama-3.3-70B ablations, the aggregator contributes +19% and the multi-round discussion +5.30% on FaithEval. The authors acknowledge a large remaining gap when supporting evidence is imbalanced. [verified] — [arXiv 2504.13079](https://arxiv.org/abs/2504.13079v2)
  - An independent reimplementation ("Architecture Matters: Comparing RAG Systems under Knowledge Base Poisoning", 2026) found its absolute results disappointing. It still found that the debate surfaces disagreement usable for conflict detection, and it blames the aggregation step. — [arXiv 2605.05632](https://arxiv.org/pdf/2605.05632)
- **Credibility-aware Generation (CAG; Pan et al., EMNLP 2024, "Not All Contexts Are Equal")** attaches a credibility label to each retrieved document, built from retrieval relevance, *timeliness* and source authority. The generator is instruction-tuned to use these labels. The authors chose external credibility indicators because the model's own credibility judgement is unreliable. The benchmark covers open-domain QA, time-sensitive QA and misinformation-polluted QA. Models and code are released. [verified] — [ACL 2024.emnlp-main.1109](https://aclanthology.org/2024.emnlp-main.1109); [GitHub](https://github.com/panruotong/CAG)
- **CONFLICTS "Pipeline" and "Taxonomy-aware" prompting**: predict the conflict type first, then answer conditioned on it. Gains over vanilla: +12.2 (Gemma 3 27B), +7.7 (GPT-4o), +8.3 (Gemini 2.5 Flash Thinking). [verified] — [arXiv 2506.08500](https://arxiv.org/html/2506.08500v2)
- **ConflictRAG (Wang, Li, Liu, Shu; arXiv May 2026)**: detect, classify, resolve. Detection uses a lightweight embedding-based MLP classifier first and refines selected cases with an LLM, which the authors say cuts API cost by 62%. Source credibility is scored with Entropy-TOPSIS. Reported: 90.8% detection accuracy, 88.7% detection F1, +7.1% source-selection accuracy over manual heuristics, and +5.3 to 6.1% correctness over the strongest conflict-aware baseline. The abstract does not name the conflict types or datasets. Recent preprint, not peer-reviewed. [verified abstract only] — [arXiv 2605.17301](https://arxiv.org/abs/2605.17301)
- **CRAG / Corrective RAG (Yan et al., 2024)** uses a lightweight retrieval evaluator to grade retrieved documents as correct, incorrect or ambiguous, triggers web search or knowledge refinement, and decomposes documents into strips. It handles retrieval quality, not inter-source conflict. [not verified this session] — [arXiv 2401.15884](https://arxiv.org/abs/2401.15884)
- A 2026 preprint titled "Don't Pick a Winner: Knowledge Conflicts Need a Prior, Not a Rule" appeared in search results and reuses ClashEval to compare conflict methods. I could not read its content, so its claims are unverified. — [arXiv 2610.36169](https://arxiv.org/pdf/2610.36169)

### Inferences
- **Fit for a 16 GB Mac with a 4B-12B model:**
  - *Type-then-answer pipeline* (CONFLICTS style): cheapest, at 1-2 extra prompts per pair. High fit. Our rules already do the "type" step, so they can feed the type into the answer prompt and template the answer per type, e.g. "Source A (FY2024) says X; Source B (FY2025) says Y; this is a period difference, not a contradiction."
  - *Per-source isolation* (MADAM-RAG idea without the debate): extract facts per document separately. We already do this. Multi-round debate costs N docs × R rounds of LLM calls, which is slow locally. Low-medium fit.
  - *Credibility/recency metadata in the prompt* (CAG idea): metadata injection without fine-tuning is free. Our slots already contain source type and period. High fit.
  - *Two-stage cheap classifier → LLM refine* (ConflictRAG): matches our "rules + NLI fallback" and suggests swapping the hard-coded rules for a small learned classifier, escalating only low-confidence cases to the LLM. High fit.
- Evidence that keeps dissent: MADAM-RAG's aggregator and the CONFLICTS behaviour for "conflicting opinions" both present several answers with their supporting sources. This is the format we want for genuine contradictions.

### Gaps
- No exact Astute RAG or FaithfulRAG numbers were extracted, so check their tables before quoting magnitudes.
- None of these methods was evaluated with local models below 12B on inter-document conflict typing. The smallest in CONFLICTS is Gemma 3 27B at 53.9% type accuracy. Expect worse with 4B-12B prompting alone, which argues for structured slots and a learned classifier over pure prompting. This is an inference, not measured.

## 3. Contradiction detection in NLP (classic, cross-document, numerical/temporal, financial)

### Takeaway
de Marneffe et al. (2008) already argued that contradiction detection requires *event coreference*: two sentences only contradict if they describe the same event or entity. That is exactly the role of our subject/scope/period slots. Modern work confirms numeric and temporal claims are a distinct hard subtype (QuanTemp best macro-F1 about 58). Financial misinformation work (FinFact/FMDLlama) is claim-vs-truth, not doc-vs-doc difference typing.

### Cited Findings
- **de Marneffe, Rafferty & Manning, "Finding Contradictions in Text" (ACL-08: HLT, pp. 1039-1047)** argues that event coreference is central to contradiction and adds a topicality-based coreference component. Contradictions arise from antonymy, negation or *numeric mismatches*. The system handles negation and antonymy well, while deeper inferential contradictions remain hard. [verified] — [ACL P08-1118](https://aclanthology.org/P08-1118/)
- **QuanTemp (Venktesh V, Anand, Anand, Setty; SIGIR 2024)**: 15,514 real-world numerical claims from 45 fact-checking organisations, covering comparative, statistical, interval and temporal claims (comparison claims about 10.6%). Best baseline macro-F1 is 58.32. The authors also evaluate claim decomposition and numeracy-aware models. [verified] — [arXiv 2403.17169](https://arxiv.org/pdf/2403.17169)
  - QuanTemp++ (2025) says the original had temporal leakage in its evidence. It rebuilds evidence via claim decomposition with no temporal leakage in the veracity labels (about 15k claims, 165.7k-record corpus). — [arXiv 2510.22055](https://arxiv.org/pdf/2510.22055)
  - TSVer (2025) is a fact-verification benchmark against *time-series* evidence and describes QuanTemp as the only prior dataset targeting both numerical and temporal expressions. — [arXiv 2511.01101](https://arxiv.org/html/2511.01101)
- **ContraDoc**: numeric and negation self-contradictions are easiest for LLMs, subjective ones hardest (see section 1). — [ACL 2024.naacl-long.362](https://aclanthology.org/2024.naacl-long.362)
- **FinFact / FMDLlama (Univ. of Manchester, 2024)**: financial claims (income, finance, economy, budget, taxes, debt) labelled True / False / NEI. FMDLlama is Llama-3.1-8B-Instruct fine-tuned on the FMDID instruction set and evaluated on FMD-B. The authors claim it is SOTA among open-source models and beats OpenAI's closed models on FMD-B (authors' own claim). It was the baseline in the COLING 2024 FinNLP FMD shared task (32 teams registered, 8 papers). [verified] — [arXiv 2409.16452](https://arxiv.org/abs/2409.16452); [FinNLP 2025 paper](https://aclanthology.org/2025.finnlp-1.30.pdf)

### Inferences
- An 8B fine-tuned financial model (FMDLlama) is a feasibility precedent: an 8B model fits a 16 GB Mac at 4-bit quantisation. But its task, claim veracity, differs from ours, pairwise difference typing.
- The 2008 "event coreference first" principle validates our rule order: check that entity, period and scope match *before* declaring a contradiction. Our rules effectively implement coreference over structured slots.

### Gaps
- I found no published benchmark of cross-document numeric contradiction in company filings or financial reports (e.g. press release vs 10-K, GAAP vs non-GAAP, segment vs consolidated). Searched; nothing surfaced.
- Cross-document event coreference datasets (e.g. ECB+) were not checked this session.

## 4. Temporal reasoning about facts: attaching time scopes before comparison

### Takeaway
Time-sensitive QA benchmarks (SituatedQA, TimeQA, StreamingQA, TemporalWiki) show that a large share of facts are only true relative to a time or place, so comparing claims without validity intervals produces false contradictions. Credibility-aware Generation (CAG) and CONFLICTS "freshness" put timeliness first. Our explicit period and time-window slots are a structured form of this.

### Cited Findings
- **SituatedQA**: answers depend on temporal or geographic context, affecting about 16.5% of NQ-Open questions. [verified] — [arXiv 2109.06157](https://arxiv.org/abs/2109.06157v1)
- **StreamingQA (Liška et al., ICML 2022)**: built from 14 years of WMT news (2007-2020). Each question has a question date, and evidence documents carry publication dates. It tests adaptation to new knowledge over time. [verified] — [arXiv 2205.11388](https://arxiv.org/pdf/2205.11388)
- **TimeQA (Chen et al., NeurIPS 2021 D&B)** frames time-sensitive QA as open-book QA over Wikipedia facts with validity intervals. [verified via search snippet; link not verified this session] — [arXiv 2108.06314](https://arxiv.org/abs/2108.06314)
- **TemporalWiki (Jang et al., EMNLP 2022)** is a lifelong benchmark built from consecutive Wikipedia/Wikidata snapshots that tracks changed and unchanged facts. [not verified this session] — [arXiv 2204.14211](https://arxiv.org/abs/2204.14211)
- **ConflictBank**: "temporal conflict" is one of its three conflict causes. [verified] — [arXiv 2408.12076](https://arxiv.org/abs/2408.12076)
- **CONFLICTS**: the expected behaviour for freshness conflicts is to prioritise up-to-date information. Freshness is 62 of 458 queries. [verified] — [arXiv 2506.08500](https://arxiv.org/html/2506.08500v2)
- **CAG**: uses timeliness as one of three credibility signals. [verified] — [ACL 2024.emnlp-main.1109](https://aclanthology.org/2024.emnlp-main.1109)

### Inferences
- CONFLICTS' "freshness → prefer newest" is wrong for financial reporting periods: FY2024 and FY2025 revenue are both valid. Our *different_period* label (present both, do not resolve) is a more correct behaviour for this domain and worth stating as a design choice.
- Temporal KG work (validity intervals on triples) is the conceptual parent of our period/time-window slots. A normalised interval representation (start, end, fiscal-year mapping) gives an overlap test, a deterministic and explainable feature for a learned classifier.

### Gaps
- No method found attaches *fiscal* periods (FY vs calendar, quarter vs TTM) before comparison. Domain normalisation of fiscal calendars appears unaddressed in the NLP literature found.

## 5. Learned vs rule-based fact comparison (atomic facts, structured slots + text)

### Takeaway
Decomposing text into atomic facts (FActScore, SAFE, and claim decomposition in QuanTemp) is now standard and measurably helps verification. Two-stage designs (cheap learned classifier, then LLM for hard cases) are emerging (ConflictRAG 2026). However, **no paper found learns a classifier over structured fact-slot differences to type the reason two sources disagree.** That is the gap our system can fill.

### Cited Findings
- **FActScore (Min et al., EMNLP 2023)** scores the percentage of atomic facts supported by a knowledge source. Its automated estimator approximates human FActScore with an error rate below 2%. [verified] — [arXiv 2305.14251](https://arxiv.org/abs/2305.14251)
- **SAFE (Wei et al., Google DeepMind, 2024, "Long-form factuality in large language models")** splits responses into individual facts and verifies them with search. It agrees with crowdsourced annotators on 72% of about 16k facts. In 100 disagreement cases SAFE was judged right 76% of the time, and it costs more than 20 times less than human annotators. [verified] — [arXiv 2403.18802](https://arxiv.org/abs/2403.18802v2)
  - A third-party comparison (BAFE, 2025) on its own human annotations reports FActScore at 69.97% agreement and SAFE at 84.48%. These figures are not directly comparable with SAFE's 72%. — [arXiv 2505.23295](https://arxiv.org/pdf/2505.23295)
- **FaithfulRAG** aligns fact by fact between the model's own facts and the context to locate conflicts. [verified] — [arXiv 2506.08938](https://arxiv.org/abs/2506.08938v2)
- **QuanTemp/QuanTemp++** use claim decomposition to retrieve evidence for numerical claims. [verified] — [arXiv 2510.22055](https://arxiv.org/pdf/2510.22055)
- **ConflictRAG** uses an embedding-based MLP detector, refined by an LLM on selected cases, which cuts API cost by 62% at 90.8% detection accuracy. [verified abstract] — [arXiv 2605.17301](https://arxiv.org/abs/2605.17301)

### Inferences
- **Recommended learned upgrade, low cost and local:** turn the slot comparison into a feature vector and train a small classifier (logistic regression or gradient-boosted trees) for the 6 labels. Example features:
  - same_metric, same_basis
  - entity match/overlap
  - scope match
  - period-interval overlap (none, partial, exact)
  - same source type
  - relative numeric difference after normalisation
  - unit or currency mismatch
  - embedding similarity of metric names, as a terminology signal
  - NLI contradiction/entailment probabilities from a small cross-encoder

  Training is milliseconds on a CPU. The current rules can generate silver labels on many auto-extracted pairs, and the 21 hand-labelled pairs serve as a held-out test set. Expect only 21 gold pairs to be far too few for training; plan for 150-300 labelled pairs (estimate, not sourced). Escalate low-confidence predictions to the local LLM (ConflictRAG pattern).
- An alternative is a joint model: a small LLM (4B-8B) given the structured slots *and* the source sentences, few-shot or LoRA-tuned to output the label plus a rationale. LoRA on 4B-8B is feasible on 16 GB with 4-bit QLoRA via MLX, but slower to iterate. Precedent: an 8B fine-tune is the scale FMDLlama used.
- **Novelty claim (hedged):** prior work types conflicts by *cause* at the query level (CONFLICTS, ConflictBank) or detects contradiction at sentence level (NLI, ContraDoc). We found no work that (a) extracts fact slots for metric, basis, entity, scope and period, (b) types the *dimension* that differs (period, entity, scope, terminology) as distinct non-contradiction labels, and (c) learns that typing. This is plausibly novel within the sources searched; a wider search (e.g. table-text consistency, FinQA-style work) may find partial overlaps.

### Gaps
- I did not find a paper that directly compares rule-based against learned pair classifiers on contradiction typing.
- Joint slot-and-text models for contradiction are not documented in the sources found.

## 6. Evaluation: metrics, annotation protocols, inter-annotator agreement

### Takeaway
Evaluation usually has two layers: (i) classification of conflict type or presence (accuracy, F1, macro-F1), and (ii) answer appropriateness judged by an LLM evaluator validated against humans (89% on CONFLICTS, F ≈ 0.8 on WikiContradict). Annotation is usually two experts plus adjudication. Kappa is rarely reported, which is a weakness we can avoid.

### Cited Findings
- **CONFLICTS**: two independent expert annotators, discussion to resolve disagreements, and a final third-expert review. Annotators wrote explanations and gold answers. Metrics: type-prediction accuracy, expected-behaviour accuracy, answer recall and factual grounding (about 86-98). The LLM judge agrees with humans 89% of the time on 100 examples. No IAA reported. — [arXiv 2506.08500](https://arxiv.org/html/2506.08500v2)
- **WikiContradict**: human evaluation on a subset, plus a fine-tuned Llama-3-70B judge at F ≈ 0.8 vs humans. Grades are correct / partially correct / incorrect. The Stanford AIMS measurement DB lists a 48-item human-graded subset, a different count from the full 253. — [arXiv 2406.13805](https://arxiv.org/abs/2406.13805); [Stanford AIMS entry](https://aimslab.stanford.edu/measurement-db/wikicontradict)
- **ClashEval**: accuracy, prior bias and context bias, with a two-sided design so that "always ignore context" cannot score well. — [arXiv 2404.10198](https://www.arxiv.org/abs/2404.10198)
- **QuanTemp**: macro-F1 over veracity labels (best 58.32). — [arXiv 2403.17169](https://arxiv.org/pdf/2403.17169)
- **SAFE**: per-fact agreement with crowd annotators (72%) plus adjudicated disagreement analysis (SAFE right in 76%). — [arXiv 2403.18802](https://arxiv.org/abs/2403.18802v2)
- **MADAM-RAG/RAMDocs**: exact match (Llama-3.3-70B 32.60 on RAMDocs). — [arXiv 2504.13079](https://arxiv.org/abs/2504.13079v2)

### Inferences
- For our project:
  - Report per-class precision, recall and F1 plus macro-F1 and a confusion matrix over the 6 labels, not only accuracy. 19/21 hides which classes fail.
  - Have a second annotator label the pairs blind and report Cohen's kappa. The surveyed benchmarks mostly omit kappa, so reporting it is a credibility differentiator.
  - Separately evaluate answer presentation (are conflicting values shown with source and period?) with a small rubric. An LLM judge is acceptable only if validated on about 50-100 human-rated items, following the CONFLICTS and WikiContradict practice.
  - Use a two-sided design like ClashEval: include consistent pairs and look-alike numeric differences so that "always say contradiction" or "always say different_period" cannot score well.
- With 21 pairs, a 95% confidence interval on 19/21 (90.5%) is wide, roughly 70-99% by a Wilson interval. This is computed here, not sourced. Expand the evaluation set before claiming improvements.

### Gaps
- I found no reported Cohen's or Fleiss' kappa for multi-class conflict-type labels in these benchmarks. The classic NLI agreement figures (SNLI/MNLI validation) were not checked this session.
- There is no standard metric for "presents dissent faithfully" beyond LLM-judge expected-behaviour accuracy.

# Verifier-guided test-time methods for small-LLM retrieval agents (2022-2026)

Scope: which verifier- or value-guided test-time methods could make the TTWO Investigator agent's re-investigation (triggered when TriGate says "search again") reliably better than a fixed targeted second search, on gemma3 4B/12B on a 16 GB Mac (one call at a time; 12B about 6 tok/s, 4B about 18 tok/s).

Verification note: items marked [fetched] were checked against the arXiv abstract or HTML in this session. Items marked [abstract recalled, not re-fetched] are well-known papers whose arXiv IDs and headline claims I am confident of, but I did not re-open them this session. The report writer should treat their numbers as lower-confidence.

Rough compute yardstick for this system (my inference, not from a source): an agent trajectory of about 6 tool steps with planner outputs of 50-150 tokens plus an answer of about 150 tokens is roughly 600-1,200 generated tokens. Prompt prefill comes on top. That is about 2-3+ minutes per trajectory on 12B, or under a minute on 4B. So N=2-4 candidates is plausible per hard question, while MCTS with tens of simulations is not.

---

## Q1. Best-of-N / verifier reranking of trajectories or candidate answers: evidence for small models, how many samples, when verifiers help or hurt

### Takeaway
Reranking a small pool of candidates with an external verifier works with 7-8B models. Candidate-level reranking with a strong verifier is the most robust use of a verifier (Snell et al.: best-of-N does not degrade on easy questions, while verifier-guided beam search does). With an imperfect verifier the gains cap out at a few samples (often fewer than 10), and false positives set a ceiling. For TTWO, the most defensible design is a tiny candidate pool reranked by a TriGate recalibrated on agent drafts: {fixed-second-search answer, agent answer, maybe one more}. Abstention stays an option.

### Cited Findings
- Snell et al. 2024 (PaLM 2-S*, MATH) [fetched]. Best-of-N against a PRM verifier does not degrade on easy questions (bins 1-2), but beam search against the same PRM gets worse as budget grows. The authors read that as verifier over-optimization, with symptoms such as repetitive low-information steps and overly short 1-2-step solutions. On harder bins (3-4), beam search beats best-of-N. On the hardest bin (5), neither method makes progress. — [Snell et al., arXiv:2408.03314](https://arxiv.org/abs/2408.03314)
- Stroebl et al. 2024, "Inference Scaling fLaws" [fetched]. Resampling with an imperfect verifier is "fundamentally limited". Verifier false positives cap accuracy no matter the budget. A model's single-sample accuracy correlates strongly with its false-positive rate, so weaker models cannot reach strong ones by resampling. The optimal number of samples is often under 10, after which scaling curves bend down. — [arXiv:2411.17501](https://arxiv.org/abs/2411.17501)
- RAG-Gym (Llama-3.1-8B-Instruct actor and critic) [fetched]. The process critic is trained with a Bradley-Terry loss on (state, better action, worse action) preferences that GPT-4o labeled for 1,000 HotpotQA and 1,000 MedQA questions. It is used for per-step best-of-N with N=10 by default at temperature 1.0. Gains saturate around N=15-20 (MedQA 72.8% at N=15, 71.2% at N=20). The authors recommend N of about 10-15. On 2WikiMultihopQA, a rollout-based (outcome-style) PRM got 49.6 F1, below the outcome-only baseline's 55.6 F1, while the GPT-4o-annotated critic reached 57.9 F1. A critic trained on Llama-8B trajectories transferred to a GPT-4o-mini actor (MedQA 76.8% to 78.1%). The paper gives no quantitative cost, only that critic-guided best-of-N "increases computational cost". — [RAG-Gym, arXiv:2502.13957](https://arxiv.org/html/2502.13957v3)
- RAG-Gym's abstract says shifting supervision from final answers to the search process reduces reward hacking, and that gains come mainly from better search queries rather than answer optimization. — [arXiv:2502.13957](https://arxiv.org/abs/2502.13957)
- Liu et al. 2025 [fetched]. The compute-optimal test-time scaling strategy is "highly dependent" on the policy model, the PRM and problem difficulty. With a PRM and the right strategy, a 1B model beat a 405B model on MATH-500, and a 0.5B model beat GPT-4o on MATH-500 and AIME24. This is math with strong PRMs, not RAG. — [arXiv:2502.06703](https://arxiv.org/abs/2502.06703)
- Generative verifiers (GenRM, ICLR 2025) [fetched]. Verifiers trained by next-token prediction, optionally with chain-of-thought and majority voting over verifications, beat discriminative verifiers, DPO verifiers and LLM-as-judge in best-of-N. GSM8K went from 73% to 93.4%, and easy-to-hard MATH from 28% to 44.6%. The abstract page does not list model sizes. — [arXiv:2408.15240](https://arxiv.org/abs/2408.15240)
- Brown et al. 2024, "Large Language Monkeys" [abstract recalled, not re-fetched]. Coverage keeps growing with many samples (DeepSeek-Coder-V2 on SWE-bench Lite: 15.9% with 1 sample, 56% with 250). Without an automatic verifier, majority voting and reward-model selection plateau after a few hundred samples and fail to exploit that coverage. — [arXiv:2407.21787](https://arxiv.org/abs/2407.21787)

### Inferences
- TTWO already has the key ingredient: a calibrated discriminative verifier with AUROC of about 0.91, but on pipeline drafts. The cheapest principled change is to stop treating "agent" and "fixed second search" as competing policies. Run both (or reuse the fixed answer already computed) and let a verifier pick between them or abstain. Picking the max of 2 can only help if the verifier ranks within a question better than chance. That holds even when the agent is better on average for one model size and worse for another, which matches the dev/test instability TTWO sees.
- Given Stroebl et al., N should stay at 2-4. At TTWO's speeds, larger N is also unaffordable on 12B.
- Reward-hacking risk in TTWO's setting is specific. Agent drafts may quote passages that pass the rule checks (numbers or entities present) without answering the question. Features that are easy to satisfy (string matches) are the ones most open to exploitation. This argues for weighting NLI and LLM-logit features more heavily on agent drafts after recalibration (see Q6).
- RAG-Gym's finding that process critics help mostly through better search queries suggests a cheap variant: use the verifier to score the 2-3 candidate queries the planner proposes (one short LLM call each, or embedding-only scoring) rather than whole trajectories.

### Gaps
- I found no study of best-of-N with a feature-based logistic-regression verifier (TriGate-like) over RAG agent trajectories at 4B scale. Closest evidence: RAG-Gym (8B, learned critic) and RAG-Star (8B, learned reward model; see Q3).
- No source gave per-question wall-clock or token cost for critic-guided best-of-N in RAG-Gym.

---

## Q2. Self-consistency over trajectories / answers in RAG and agents; universal self-consistency

### Takeaway
Self-consistency (majority vote) is a strong, verifier-free baseline that beats more elaborate schemes at equal sample counts (Huang et al.). Universal self-consistency extends it to free-form answers by having the LLM pick the most consistent candidate. In RAG tree search, answer-similarity voting helps but is weaker than a trained reward model (AirRAG). For TTWO, agreement between candidates is better used as a verifier feature (TriGate already has a two-search agreement feature) than as a standalone selector, since N is tiny.

### Cited Findings
- Huang et al. (GPT-3.5, GSM8K) [fetched]. Self-consistency with 3/6/9 samples gave 82.5/85.3/88.2%, versus 76.7% for a single answer. Multi-agent debate gave 83.2% with 6 responses and 83.0% with 9, so it was worse than majority vote at equal response counts. — [arXiv:2310.01798](https://arxiv.org/html/2310.01798)
- Universal self-consistency [fetched, abstract-level]. The LLM selects the most consistent answer among candidates. This improves open-ended QA and summarization, where ordinary self-consistency can't apply, matches self-consistency on math without needing answer extraction, and matches execution-based voting on code. — [arXiv:2311.17311](https://arxiv.org/abs/2311.17311)
- AirRAG (EMNLP 2025) [fetched]. Sampling n=3 outputs per action and clustering answers with Jaccard or embedding similarity raised the average over HotpotQA, MuSiQue and 2Wiki from 62.9/58.8 (n=1) to 63.4/62.1 F1/Acc. Higher-diversity sampling reached 65.1/63.9. When ranking final candidates, Jaccard and embedding consistency scoring were only slightly above the average candidate score. A trained reward model (Qwen2.5-14B, trained on more than 156K MCTS paths) and an LLM "summary-answer" aggregation step did best. — [AirRAG, arXiv:2501.10053](https://arxiv.org/html/2501.10053v3)
- Conformal abstention (Yadkori et al. 2024) [fetched]. Self-consistency, measured as the LLM judging similarity among its own samples, used as a conformal score bounds the hallucination rate on closed-book QA. It abstains much less than log-probability baselines on long answers (Temporal Sequences) and is comparable on TriviaQA. — [arXiv:2405.01563](https://arxiv.org/abs/2405.01563)
- Original self-consistency (Wang et al., ICLR 2023) [abstract recalled, not re-fetched]. Majority vote over sampled chains of thought gave large gains over greedy CoT, for example +17.9% on GSM8K. — [arXiv:2203.11171](https://arxiv.org/abs/2203.11171)

### Inferences
- With N of 2-3, majority voting is degenerate: two candidates either agree or tie. The useful signal is agreement as an input. If the fixed-second-search answer and the agent answer agree on the number, period and entity, confidence should rise. If they disagree, either the TriGate score picks or the system abstains. This turns TriGate's existing two-search agreement feature into a candidate-level feature.
- For financial numbers, agreement can be checked exactly (normalized value, unit and period), which is more reliable than Jaccard or embedding similarity. AirRAG found the latter weak.

### Gaps
- No found study measures self-consistency over whole ReAct trajectories with 4B-class models on financial QA.

---

## Q3. Tree search over agent actions (LATS, MCTS-RAG, RAG-Star, AirRAG, ReST-MCTS, ToT): numbers, model sizes, compute

### Takeaway
Tree search gives large gains on multi-hop QA with 7-8B models, but costs about 3-5x standard RAG latency at minimum. Typical settings are 4-16 rollouts (MCTS-RAG), up to 50 simulations (RAG-Star) or k=50 trajectories (LATS), and every paper flags heavy compute in its limitations. On a single 16 GB Mac at 6 tok/s (12B), full MCTS is not feasible per question. The transferable pieces are a learned value function plus a small expansion width at one or two decision points.

### Cited Findings
- LATS (ICML 2024, GPT-3.5 on HotpotQA, 100 questions) [fetched]. EM scores: ReAct 0.32, ReAct best-of-k 0.38, Reflexion 0.51, ToT(ReAct) 0.39, RAP(ReAct) 0.54, LATS(ReAct) 0.63 (n=3: 0.58; n=10: 0.65), LATS(CoT+ReAct) 0.71. Settings were n=5 children per expansion, k=50 trajectories, depth 6-7 (the paper is inconsistent), and the value function V(s) = λ·LM-score(s) + (1−λ)·self-consistency(s) with λ=0.5. Tokens consumed until success on HotpotQA were ToT 210,215, RAP 176,500 and LATS 173,290. Stated limitations are higher compute than ReAct/Reflexion and the need to revert environment state. There are no results with small open models. — [LATS, arXiv:2310.04406](https://arxiv.org/html/2310.04406)
- MCTS-RAG (Qwen2.5-7B, Llama-3.1-8B) [fetched]. With Llama-3.1-8B on CWQA/GPQA/FMT: Standard RAG 35.6/31.7/51.5, Search-o1 54.6/58.8/65.9, RAG-Star 60.1/66.3/69.8, DeepRAG 62.3/69.8/72.9, MCTS-RAG 67.3/71.3/73.8. Rollout scaling on Qwen2.5-7B:

  | Rollouts | Accuracy (CWQA / GPQA / FMT) | Avg. tokens | Latency vs Standard RAG |
  |---|---|---|---|
  | 4 | 61.4 / 64.6 / 68.3 | 11,892 | 2.8x |
  | 8 | 64.4 / 63.7 / 68.1 | 16,963 | 3.2x |
  | 12 | 68.7 / 75.2 / 69.4 | 21,860 | 3.9x |
  | 16 | 71.2 / 84.3 / 74.1 | 28,972 | 4.5x |

  Other methods: rStar 5.5x and about 19K tokens; DeepRAG 4.0x and about 13.7K; IterDRAG 3.3x and about 12.5K; Search-o1 2.8x and about 11.3K. Reported failure modes are amplification of early retrieval errors, factual confusion, and information overload. Limitations include possible instability of dynamic action spaces for small models. — [MCTS-RAG, arXiv:2503.20757](https://arxiv.org/html/2503.20757)
- RAG-Star (Llama-3.1-8B-Instruct and GPT-4o policies) [fetched]. MCTS over sub-queries, with a "query- and answer-aware" reward model trained by distillation from GPT-4o-mini plus retrieval labels (20K-80K examples; saturating). Settings: up to 50 simulations, 6 layers, 3 sub-queries per expansion, top-5 documents, UCT w=0.2. Results on 100 dev questions per dataset (EM/CEM/F1):

  | Dataset | Llama-8B baseline | Llama-8B + RAG-Star (GPT RM) |
  |---|---|---|
  | HotpotQA | 14.0 / 25.0 / 26.0 | 46.0 / 49.0 / 60.0 |
  | 2Wiki | 9.0 / 29.0 / 21.9 | 38.0 / 43.0 / 46.8 |
  | MuSiQue | 2.0 / 3.0 / 3.9 | 22.2 / 27.0 / 30.7 |

  On StrategyQA, the fine-tuned Llama-8B reward model beat the GPT reward model (71.0 vs 67.6 EM). The paper's limitations cite "massive computational cost". — [RAG-Star, arXiv:2412.12881](https://arxiv.org/html/2412.12881)
- AirRAG (EMNLP 2025) [fetched]. MCTS over 5 reasoning actions with self-consistency and a reward model. Average F1/Acc over NQ, TriviaQA, HotpotQA, MuSiQue and 2Wiki: Qwen2.5-7B went from 49.7/45.6 (vanilla RAG) to 61.1/56.6, and Qwen2.5-14B from 55.2/51.0 to 66.1/62.4. Per-question cost on HotpotQA: vanilla RAG 3.83 s with 1.00 retrieval call, IterDRAG 6.70 s with 2.04 calls, AirRAG-Lite 8.48 s with 2.25 calls, AirRAG 12.75 s with 3.84 calls (GPU server). The authors call tree-search cost "massive" and note that a larger search space adds noise. — [AirRAG, arXiv:2501.10053](https://arxiv.org/html/2501.10053v3)
- ReST-MCTS* (NeurIPS 2024) [abstract recalled, not re-fetched]. Uses MCTS with an inferred per-step process reward to collect training traces for self-training policy and reward models. It is a training-time method rather than a pure test-time one. — [arXiv:2406.03816](https://arxiv.org/abs/2406.03816)

### Inferences
- Scaling to TTWO: MCTS-RAG's cheapest setting (4 rollouts, about 12K generated tokens) would take about 33 minutes per question on 12B at 6 tok/s, or about 11 minutes on 4B at 18 tok/s. That is infeasible for an evaluation set, and likely for interactive use (my arithmetic from the reported token counts).
- What fits is "one-step lookahead with a learned value". At the agent's first decision only (which retriever or query to use for the re-search), generate 2-3 alternative queries, run the cheap retrieval for each (no LLM), score the retrieved passages with the non-LLM TriGate features (rule checks, NLI cross-encoder, table and period clues), and continue only the best branch. LATS shows most of its gain comes from value-guided expansion plus reflection, not from depth. The LATS n=3 vs n=10 gap (0.58 vs 0.65) shows width helps, but even n=3 beats ReAct by a lot.
- RAG-Star's result that a fine-tuned 8B reward model can match or beat a GPT-4o-mini reward model supports a small learned value function. TriGate is already one, if retrained on agent states.

### Gaps
- None of these papers report results at 4B, or on financial or SEC-style corpora. Their benchmarks are mostly Wikipedia multi-hop QA.
- LATS numbers are for GPT-3.5 only. I found no LATS replication at under 10B in this session.

---

## Q4. Reflection (Reflexion, Self-Refine, CRITIC) vs intrinsic self-correction failure for small models

### Takeaway
Self-correction without external feedback reliably hurts. Huang et al. show accuracy drops for every model they tested, and Llama-2-70B dropped from 62.0% to 36.5% on GSM8K after two rounds. Tool-grounded critique (CRITIC) helps, and small models (13B or smaller) gain from self-correction only when a strong external verifier decides when to correct. For TTWO, reflection should only be triggered and judged by TriGate or tool evidence (calculate, contradiction check), never by the LLM's own "is this right?" judgment alone.

### Cited Findings
- Huang et al. (ICLR 2024) [fetched], intrinsic self-correction accuracy (%):

  | Model | Benchmark | Standard | After round 2 |
  |---|---|---|---|
  | GPT-3.5 | CommonSenseQA | 75.8 | 41.8 |
  | GPT-3.5 | HotpotQA | 26.0 | 25.0 |
  | GPT-4 | HotpotQA | 49.0 | 43.0 |
  | Llama-2-70b-chat | GSM8K | 62.0 | 36.5 |
  | Llama-2-70b-chat | CommonSenseQA | 64.0 | 36.5 |

  Earlier reported gains relied on oracle labels to decide when to stop. With oracle stopping, GPT-4 on HotpotQA went from 49 to 59. The authors recommend using external feedback such as tools or trained verifiers when available. — [arXiv:2310.01798](https://arxiv.org/html/2310.01798)
- CRITIC (ICLR 2024) [fetched]. With ChatGPT, F1 on AmbigNQ/TriviaQA/HotpotQA was CoT 64.3/79.2/42.8, ReAct 64.8/69.8/50.2, CRITIC 74.9/81.7/52.9, and CRITIC without the search tool 67.3/79.9/46.1. Averaged across the two models, the gain over CoT without tools was marginal (about −0.03 F1 for Text-Davinci-003 and +2.33 for ChatGPT). LLaMA-2 7B/13B/70B results are in the paper's Table 8, which I did not extract. — [CRITIC, arXiv:2305.11738](https://arxiv.org/html/2305.11738)
- Zhang et al. 2024, "Small Language Models Need Strong Verifiers to Self-Correct Reasoning" [fetched, abstract-level]. Two models of 13B or smaller were fine-tuned on self-generated critique and refinement data across 5 math and commonsense datasets. Self-correction improved, notably when a strong GPT-4-based verifier decided when to correct. A weak self-verifier was the main limitation. — [arXiv:2404.17140](https://arxiv.org/abs/2404.17140)
- LATS on HotpotQA (GPT-3.5) [fetched]: Reflexion 0.51 EM vs ReAct 0.32. Reflexion uses environment and evaluator feedback, not purely intrinsic critique. — [arXiv:2310.04406](https://arxiv.org/html/2310.04406)
- Reflexion [abstract recalled, not re-fetched]. Verbal reinforcement from feedback signals stored in episodic memory, with 91% pass@1 on HumanEval (GPT-4). — [arXiv:2303.11366](https://arxiv.org/abs/2303.11366)
- Self-Refine [abstract recalled, not re-fetched]. Iterative self-feedback with the same LLM, reporting about 20% average improvement across 7 tasks with GPT-3.5/4. Huang et al. argue such gains do not carry over to reasoning without external signals. — [arXiv:2303.17651](https://arxiv.org/abs/2303.17651)

### Inferences
- In TTWO, the "reflection" signal should be TriGate's per-feature output, for example "the number in the draft is not in the cited passage" or "period mismatch: FY2024 vs FY2023". That is CRITIC-style tool-grounded feedback. Feeding the failing feature into the planner prompt is a principled form of external feedback, not a hand-coded rule, because the feedback comes from the learned checker's decomposition.
- The finding that gemma 4B is worse with the agent on dev but better on test (and the reverse for 12B) is consistent with a weak self-verifier problem. The planner's own decision to answer is not reliable, so the final answer choice should be external (Q1).

### Gaps
- No exact numbers were extracted for CRITIC with LLaMA-2-7B/13B (Table 8). The report writer should not cite specific small-model CRITIC gains.
- No found study tests reflection with gemma-class models of 4B or smaller in RAG.

---

## Q5. Using a calibrated verifier as value or reward to choose actions; compute-optimal test-time scaling (when to spend compute)

### Takeaway
Snell et al. show the optimal strategy depends on question difficulty. Difficulty can be predicted from the verifier's own average score, and allocating compute by predicted difficulty matches best-of-N with up to 4x less compute. Easy questions favor sequential revision or no extra compute. Medium-hard questions favor verifier-guided search. The hardest questions gain little from either. TTWO's warm start (act only when TriGate says "search again") is already a difficulty-adaptive allocation. The missing piece is a second gate: whether to trust the agent's answer, the fixed answer, or neither.

### Cited Findings
- Snell et al. [fetched]. Difficulty bins come from base-model pass@1 over 2048 samples (oracle). A predicted version uses the learned verifier's mean score and "performs nearly as well". With compute-optimal per-bin selection, search nearly matches best-of-N using up to 4x fewer generations (16 vs 64), and revisions beat best-of-N with up to 4x less compute (64 vs 256). Easy questions do best with purely sequential revision. Harder ones need a mix of sequential and parallel. In a FLOPs-matched comparison, test-time compute beats a ~14x larger model on easy and intermediate questions when the ratio of inference to pretraining tokens is low (0.16 or 0.79), but not on the hardest questions or at high ratios (22). — [arXiv:2408.03314](https://arxiv.org/html/2408.03314)
- LATS value function: V(s) = λ·LM-score + (1−λ)·self-consistency, with λ=0.5 on HotpotQA [fetched]. — [arXiv:2310.04406](https://arxiv.org/html/2310.04406)
- The RAG-Gym process critic is trained on pairwise action preferences and gives better 2Wiki F1 (57.9) than a rollout-based PRM (49.6) or outcome-only training (55.6) [fetched]. — [arXiv:2502.13957](https://arxiv.org/html/2502.13957v3)
- Liu et al.: the optimal strategy depends on the policy, the PRM and difficulty, so a strategy tuned for one model size need not transfer to another [fetched]. — [arXiv:2502.06703](https://arxiv.org/abs/2502.06703)

### Inferences
- The 4B vs 12B reversal TTWO sees is what Liu et al. predict: the compute-optimal method differs by policy model. This argues for per-model selection, for example a small held-out set per model size, or for a selector that is robust to the choice, such as picking among candidates by verifier score (Q1).
- Proposed principled policy (my synthesis): treat TriGate's probability p as the value. For a "search again" question, (a) run the fixed second search and score it (p_fixed). (b) Run the agent only if p_fixed is below a threshold chosen on dev, which is a Snell-style difficulty gate. (c) Answer with the candidate of highest recalibrated p. (d) Abstain if max p is below a conformal threshold (Q6). Spending agent compute only where the fixed search fails also cuts total time.
- Snell's finding that the very hardest bin gets little from extra compute suggests that if both candidates score low, abstention is better than spending more steps.

### Gaps
- No found study applies compute-optimal allocation specifically to RAG agents with small models. Snell's evidence is math (MATH) with PaLM 2-S*.

---

## Q6. Selective prediction / conformal guarantees for agents and RAG; recalibrating a checker under distribution shift (pipeline drafts to agent drafts)

### Takeaway
There are mature tools for both. Conformal or Learn-then-Test thresholds give finite-sample guarantees on the error rate of accepted answers, given exchangeable calibration data from the target distribution. A learned calibrator trained with some out-of-domain data beats raw confidence under shift (Kamath et al.: 56% vs 48% coverage at 80% accuracy). For TTWO's pipeline-to-agent shift, the options from cheapest to most principled are:
1. Platt or temperature recalibration of TriGate's logit on a small labeled set of agent drafts.
2. Refitting the logistic regression on pooled pipeline and agent drafts with a "source = agent" indicator or interaction terms.
3. Importance-weighted (weighted conformal) calibration, which assumes only covariate shift.

Guarantees hold only if the calibration set comes from the same mix of drafts seen at test time.

### Cited Findings
- Kamath, Jia & Liang (ACL 2020) [fetched]. A random-forest calibrator over input and softmax features, trained on held-out source data plus known out-of-domain data, "answers 56% of questions while maintaining 80% accuracy". Using the model's probabilities directly answers only 48% at 80% accuracy. Models are overconfident out of domain, and the calibrator benefits from seeing out-of-domain data even from a different domain than the test domain. — [arXiv:2006.09462](https://arxiv.org/abs/2006.09462)
- Conformal factuality (Mohri & Hashimoto 2024) [fetched]. Conformal prediction applied as a back-off algorithm: outputs are made less specific (claims dropped) until a high-probability correctness guarantee holds. Reported correctness is about 80-90% while keeping most of the original output, it needs few human-annotated samples, and it was tested on FActScore, NaturalQuestions and MATH. — [arXiv:2402.10978](https://arxiv.org/abs/2402.10978)
- Conformal abstention (Yadkori et al. 2024) [fetched]. A conformal abstention rule using a self-consistency score bounds the hallucination rate. The similarity threshold for "responses match" is itself conformally calibrated. — [arXiv:2405.01563](https://arxiv.org/abs/2405.01563)
- TRAQ (2023) [fetched]. The first end-to-end statistical correctness guarantee for RAG, applying conformal prediction to both the retriever and the generator, with Bayesian optimization to shrink sets (about 16.2% smaller than an ablation). — [arXiv:2307.04642](https://arxiv.org/abs/2307.04642)
- Learn-then-Test (Angelopoulos et al.) [abstract recalled, not re-fetched]. Frames picking a threshold or hyperparameter as multiple hypothesis testing, giving finite-sample control of arbitrary risks such as the error rate among accepted answers. — [arXiv:2110.01052](https://arxiv.org/abs/2110.01052)
- Weighted conformal prediction under covariate shift (Tibshirani et al., NeurIPS 2019) [abstract recalled, not re-fetched]. Conformal validity is kept under covariate shift by weighting calibration scores with the likelihood ratio of test to calibration covariates, which can be estimated with a domain classifier. — [arXiv:1904.06019](https://arxiv.org/abs/1904.06019)
- Conformal planning for LLM agents: KnowNo (Ren et al., CoRL 2023) [abstract recalled, not re-fetched]. Uses conformal prediction over an LLM planner's options so the robot asks for help when the prediction set is not a singleton, with statistical task-success guarantees. — [arXiv:2307.01928](https://arxiv.org/abs/2307.01928)

### Inferences
- Concrete recalibration recipe for TriGate (my synthesis from the above):
  1. Label a small set of agent drafts (for example 100-200 from dev). Pipeline drafts give a large source set.
  2. Train a domain classifier (pipeline vs agent) on TriGate's features. Its odds give importance weights w(x) = P(agent|x)/P(pipeline|x) for refitting the logistic regression on pipeline data. Use those weights for weighted conformal thresholds.
  3. Alternatively, and more simply and robustly, fit Platt scaling (a, b on TriGate's logit) on the agent drafts alone. That is 2 parameters, which is feasible with about 100 labels. Or add an agent indicator and its interactions with the 2-3 most shift-prone features (rule checks, agreement).
  4. Check calibration with reliability diagrams or ECE, and AUROC separately on agent drafts.
  5. Set the accept threshold with Learn-then-Test or split conformal on the target-distribution (agent plus fixed) calibration set, for a stated risk such as at most 10% wrong among accepted answers.
- Importance weighting only fixes covariate shift (the feature distribution changes while P(correct|features) stays the same). If agent drafts fail in new ways, for example plausible but irrelevant quotes passing the rule checks, then P(correct|features) changes too. Only target-labeled data (Platt or refitting) fixes that. Kamath's result supports including agent drafts in calibrator training.
- Small target sets give wide confidence intervals. With about 100 agent drafts, a conformal threshold at a 10% risk level will be conservative, so expect more abstention. A rough rule of thumb (not from a source): at least about 1/α calibration points per risk level.
- Because TTWO's final decision is a selection among candidates, the conformal guarantee should be calibrated on the max-score candidate actually selected, not on individual drafts. Selection changes the score distribution, so the calibration set must replay the whole select-then-threshold procedure.

### Gaps
- I found no paper on recalibrating a RAG verifier specifically from pipeline outputs to agent outputs, so this is an open application. The closest are Kamath et al. (QA domain shift) and weighted conformal prediction (general covariate shift).
- I did not verify numbers for Learn-then-Test, weighted conformal or KnowNo in this session (marked recalled).

---

## Fit to a single 16 GB Mac running gemma3 4B/12B (summary judgment, my inference from the cited costs)

| Method | Fits? | Notes |
|---|---|---|
| Rerank {fixed answer, agent answer} with recalibrated TriGate plus abstention | Yes | Adds about 0 LLM calls beyond what already runs (plus one LLM yes/no logit per extra candidate) |
| Best-of-2/3 agent trajectories on 4B | Marginal | About 1-3 min per extra trajectory on 4B; on 12B it is too slow for routine use |
| One-step lookahead on query choice scored by non-LLM TriGate features | Yes | Retrieval, cross-encoder and rule checks are cheap; no extra generation |
| CRITIC-style feedback: feed failing TriGate features back to the planner | Yes | One extra planner turn |
| Intrinsic self-reflection (LLM critiques itself) | Avoid | Huang et al. and Zhang et al. show harm or no gain without a strong verifier |
| Full MCTS (LATS, MCTS-RAG, RAG-Star, AirRAG) | No | About 12K-29K tokens per question at 7-8B (MCTS-RAG), or up to 50 simulations (RAG-Star); about 30+ min per question on 12B |
| Conformal / LTT thresholds plus Platt recalibration on agent drafts | Yes | Offline; needs about 100-200 labeled agent drafts |

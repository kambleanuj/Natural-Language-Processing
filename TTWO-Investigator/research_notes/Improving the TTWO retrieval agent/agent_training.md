# Training / self-improving small LLM retrieval agents and planners (2022-2026), for the TTWO Investigator

Scope: methods that could make the gemma3 4B/12B ReAct planner (JSON tool choice: search with retriever choice / investigate / read / calculate / compare / answer / decline) choose better actions. The setting: about 131 documents, a few hundred auto-labelled "bank" questions, 69 held-out human questions that must never be trained on, one Kaggle T4/P100 (16 GB), and an existing calibrated checker (TriGate) giving P(correct).

Verification note: all numbers below come from arXiv abstract or HTML pages fetched in this session, unless marked "unverified". Where only the abstract was read, I say so.

## Q1. Trajectory fine-tuning (FireAct, AgentTuning, Agent-FLAN, AgentBank-style data, distillation from a stronger model)

### Takeaway
Distilling about 500-1,000 teacher ReAct trajectories into a 7-13B model with LoRA reliably improves multi-hop QA. FireAct took Llama-2-7B HotpotQA EM from 14.8 to 26.2. Below about 500 trajectories, the small open models did not even learn the ReAct format, and gains flatten quickly for stronger models. This is the most feasible and lowest-risk option for one 16 GB GPU. The bottleneck is getting about 500+ good trajectories from bank questions only, not compute.

### Cited Findings
- **FireAct (Chen et al. 2023, arXiv 2310.05915):** fine-tuned on 500 GPT-4-generated ReAct trajectories on HotpotQA. — [arXiv abs](https://arxiv.org/abs/2310.05915)
- **FireAct HotpotQA EM, ReAct prompting → FireAct fine-tuning:**
  - Llama-2-7B: 14.8 → 26.2 (+77% relative)
  - Llama-2-13B: 21.2 → 34.4 (+62%)
  - CodeLlama-7B: 17.4 → 27.8
  - CodeLlama-13B: 20.8 → 29.0
  - CodeLlama-34B: 22.2 → 27.8
  - GPT-3.5: 31.4 → 39.2

  — [FireAct HTML](https://arxiv.org/html/2310.05915)
- **FireAct data-scale ablation (n = 100, 200, 500, 1000):**
  - GPT-3.5 reaches about 35 EM with 100 samples, with marginal gains after 200.
  - Llama models fail to learn the ReAct format at 100-200 samples. Non-trivial scores appear at 500, and most improve further at 1,000.

  — [FireAct HTML](https://arxiv.org/html/2310.05915)
- **FireAct, LoRA vs full fine-tuning:** full fine-tuning of Llama-2-7B reached 30.2 EM vs 26.2 for LoRA. LoRA was far cheaper. — [FireAct HTML](https://arxiv.org/html/2310.05915)
- **FireAct, robustness to noisy tools** (50% of tool calls return "None"): ReAct prompting dropped 33.8% (31.4 → 20.8) while FireAct dropped 14.2% (39.2 → 33.6). With random tool responses, the drops were 28.0% vs 5.1%. — [FireAct HTML](https://arxiv.org/html/2310.05915)
- **FireAct, mixing methods:**
  - Adding 187 CoT and 47 Reflexion trajectories to the 500 ReAct ones gave small, model-dependent effects. On GPT-3.5, ReAct scored 39.4 and ReAct+CoT 41.0. ReAct+CoT hurt the CodeLlama models.
  - An oracle that always picks the best method would score 52.0, vs 32.4 for picking a method at random. This suggests that choosing the strategy per question has large headroom.

  — [FireAct HTML](https://arxiv.org/html/2310.05915)
- **FireAct, cost/latency (GPT-3.5):** inference time per trial fell from 9.0 s to 2.7 s, and cost per trial was $2.2e-3 vs $2.6e-3. Fine-tuned agents need no few-shot prompt. — [FireAct HTML](https://arxiv.org/html/2310.05915)
- **AgentTuning (Zeng et al. 2023, arXiv 2310.12823):**
  - Builds AgentInstruct (interaction trajectories) and mixes it with general-domain instructions, to keep general ability.
  - Released AgentLM-7B/13B/70B (Llama-2). AgentLM-70B is described as comparable to GPT-3.5-turbo on unseen agent tasks.
  - Only the abstract was read: no trajectory count or mixing ratio was verified.

  — [arXiv abs](https://arxiv.org/abs/2310.12823)
- **Agent-FLAN (Chen et al. 2024, arXiv 2403.12881):**
  - Fine-tunes Llama2-7B. Reports +3.5% over prior best agent-tuning work across agent evaluation sets.
  - Finds that mixing format-following with reasoning in agent corpora shifts training away from the pre-training distribution, and that capabilities are learned at different speeds.
  - Adding constructed negative samples "greatly alleviates" hallucinated tool use.

  — [arXiv abs](https://arxiv.org/abs/2403.12881)
- **Search-R1 SFT baseline (Qwen2.5, same data):** plain SFT scored average EM 0.207 (7B) and 0.176 (3B). That is lower than RAG (0.304 / 0.270) and far below RL (0.431 / 0.325). — [Search-R1 HTML](https://arxiv.org/html/2503.09516v5)

### Inferences
- **Fit to TTWO.** A FireAct-style recipe matches the setting best. Run a strong teacher on bank questions only, with the full TTWO tool set and JSON action format. Keep trajectories whose final answer matches gold, or that TriGate scores highly, and LoRA/QLoRA fine-tune gemma3-4B on Kaggle. About 500-1,000 trajectories is the empirically supported minimum for 7B-class models. Fewer than 500 is risky for format learning. The JSON-constrained decoding already enforces format, which may lower the minimum (unverified).
- **What the oracle gap implies.** FireAct's oracle-vs-random gap (52.0 vs 32.4) suggests that learning which action or strategy to pick (for example, targeted second search vs investigate vs answer) is where the value lies. TTWO's unstable agent-vs-fixed-search results fit that picture.
- **SFT ceiling.** The Search-R1 SFT result warns that SFT on a small trajectory set can underperform plain RAG, so a held-out dev comparison against the fixed pipeline is essential.
- **Negative examples.** Agent-FLAN's negative samples map naturally to "decline" and "don't call compare when there is no conflict" examples.

### Gaps
- Exact AgentInstruct size (I recall roughly 1.9k trajectories) and AgentBank's size and gains (arXiv 2410.07706) were not verified in this session.
- No paper found that fine-tunes a 4B gemma-class model as a ReAct planner. All numbers are Llama-2 7B+ or Qwen2.5 3B/7B.
- FireAct's dollar cost of generating the 500 GPT-4 trajectories was not extracted.

## Q2. Self-improvement without a teacher (ReST, ReST-EM, rejection-sampling fine-tuning, STaR, "ReST meets ReAct")

### Takeaway
Iterated "sample, filter by a verifier or AI ranker, fine-tune" works for search agents. ReST-meets-ReAct took a small PaLM 2-XS agent from 44.7% to 65.9% on Bamboogle over two generations, using 2,000 questions. ReST-EM shows that about 1,000 questions already give significant gains. Both papers warn that gains concentrate in iterations 1-2 and that small training sets overfit, which matters with only a few hundred bank questions.

### Cited Findings
- **ReST meets ReAct (Aksitov et al. 2023, arXiv 2312.10003): setup.**
  - A ReAct-style search agent, improved by growing-batch RL with AI feedback.
  - 2,000 initial questions: 500 each from HotpotQA, Eli5, Eli5-askH and Eli5-askS.
  - Data per generation: 1st gen 2,000 trajectories (from prompted PaLM 2-L). 2nd gen 8,000 trajectories (each question repeated 4 times, from the 1st-gen fine-tuned model). That gives about 18k-72k step-level training examples.

  — [HTML](https://arxiv.org/html/2312.10003)
- **ReST meets ReAct: ranking.** An instruction-tuned PaLM 2-L reward model ranks sampled steps (4-16 samples per step, T = 0.5), applied off-policy when building the fine-tuning mixture. The authors note that "the RM rankings matter much more than absolute scores". — [HTML](https://arxiv.org/html/2312.10003)
- **ReST meets ReAct: Bamboogle auto-eval accuracy (%)**

  | Training data | XS | S | L |
  |---|---|---|---|
  | Pre-trained | N/A | N/A | 70.3 |
  | Pilot (human-filtered) | 44.7 | 56.6 | 71.5 |
  | 1st gen | 54.4 | 61.9 | 74.0 |
  | 2nd gen | 65.9 | 69.7 | 76.1 |

  — [HTML](https://arxiv.org/html/2312.10003)
- **ReST meets ReAct: human eval and auto-eval agreement.** Human eval on BamTwoogle: 2nd-gen XS 63.0, 2nd-gen L 74.0, pre-trained L 68.0. Auto-eval vs human Pearson r = 0.98. The abstract claims comparable performance with "two orders of magnitude fewer parameters". — [HTML](https://arxiv.org/html/2312.10003), [abs](https://arxiv.org/abs/2312.10003)
- **ReST-EM (Singh et al. 2023, arXiv 2312.06585): method and data.** Generate, filter with binary correctness, fine-tune, repeat. MATH training set 7,500 problems, APPS 2,342 problems. 32 or 64 samples per problem, capped at 10 correct solutions per problem to avoid over-weighting easy problems. — [HTML](https://arxiv.org/html/2312.06585v4)
- **ReST-EM: gains.** +5.94% (PaLM 2-S) and +6.34% (PaLM 2-L) on MATH. +5.6% / +6.4% on APPS. — [HTML](https://arxiv.org/html/2312.06585v4)
- **ReST-EM: data size and overfitting.**
  - A dataset-size ablation showed that 1,000 MATH questions already yield significant gains.
  - On APPS (the smaller set), most gains came in iteration 1 and performance regressed in iteration 2. Training accuracy keeps rising while test accuracy does not, which the authors attribute to overfitting small training sets.

  — [HTML](https://arxiv.org/html/2312.06585v4)

### Inferences
- **Recipe for TTWO.** Sample N (for example 4-8) trajectories per bank question from gemma3-4B/12B at temperature about 0.7. Keep those whose final answer is verified, by gold-answer match plus a high TriGate score. Cap the kept trajectories per question, as ReST-EM does. LoRA fine-tune, and do at most 1-2 iterations.
- **Budget.** With a few hundred bank questions, this is below ReST-EM's 1,000-question "significant gain" point and well below ReST-meets-ReAct's 2,000. Expect modest gains and a high risk of overfitting by iteration 2. Monitor a held-out bank split, never the 69 evaluation questions.
- **Self-distillation.** The 12B can act as the "teacher" for the 4B (self-distillation within the gemma family). This mirrors ReST-meets-ReAct's L→XS/S distillation, where the small models came within about 6-10 points of the large model.
- **Training the action choice specifically.** Because TTWO runs warm-start and only invokes the agent on "search again" cases, the filtered dataset should focus on those cases. Rank action steps by whether they increase TriGate P(correct) — a ReST-meets-ReAct-style AI ranker, with TriGate as the ranker.

### Gaps
- STaR (Zelikman et al. 2022, arXiv 2203.14465) numbers were not fetched in this session.
- No verified paper was found on rejection-sampling fine-tuning of a search agent at the 3-4B scale with only a few hundred questions.

## Q3. RL for search agents (Search-R1, R1-Searcher, ReSearch, DeepResearcher, StepSearch, ZeroSearch, ReZero, s3, follow-ups) and feasibility on one Kaggle GPU

### Takeaway
Outcome-reward RL (PPO, GRPO or Reinforce++ with EM/F1 reward and masking of retrieved tokens) gives large gains over RAG for Qwen2.5-3B/7B on a local Wikipedia corpus. Search-R1 reports +41% (7B) and +20% (3B) relative over RAG. But these runs used thousands to 170k questions on 5-8 A100/H100 GPUs. The most budget-relevant results are:
- **R1-Searcher:** stage 1 used only 350 questions to teach tool calling.
- **s3:** trains only the searcher, with 2.4k questions in about 114 minutes on 5 A100s, using a "gain beyond RAG" reward. That reward is conceptually the same as TriGate's "did the second search improve P(correct)".

Full multi-turn GRPO for a 4B model on one 16 GB T4 is at the edge of feasibility: QLoRA, short contexts and few steps. It is not demonstrated in any paper found.

### Cited Findings
- **Search-R1 (Jin et al. 2025, arXiv 2503.09516): setup.**
  - Qwen2.5-3B/7B (base and instruct).
  - Training data: merged NQ + HotpotQA train sets.
  - Retrieval: local E5 retriever over 2018 Wikipedia, top-3 passages.
  - RL: PPO by default, with GRPO compared (5 samples per prompt).
  - Reward: outcome EM only, no format reward.
  - Compute: 500 steps, batch size 512, on one node of 8×H100.

  — [HTML](https://arxiv.org/html/2503.09516v5)
- **Search-R1: average EM across 7 QA sets**
  - 7B: Search-R1-base 0.431 vs RAG 0.304, IRCoT 0.239, Search-o1 0.206, SFT 0.207, R1 without search 0.276.
  - 3B: Search-R1-instruct 0.325 vs RAG 0.270, SFT 0.176.
  - HotpotQA EM: 7B 0.433 vs RAG 0.299. 3B-instruct 0.324 vs 0.255.
  - The abstract states +41% (7B) and +20% (3B) over RAG.

  — [HTML](https://arxiv.org/html/2503.09516v5), [abs](https://arxiv.org/abs/2503.09516)
- **Search-R1: training findings.**
  - GRPO converges faster but can collapse after many steps. PPO is more stable.
  - Masking retrieved tokens from the loss matters: 7B average EM was 0.431 with masking vs 0.343 without.
  - Response length first drops, then rises as the number of search calls grows during training.
  - Instruct models start higher, but base and instruct end at similar reward.

  — [HTML](https://arxiv.org/html/2503.09516v5)
- **R1-Searcher (Song et al. 2025, arXiv 2503.05592): setup.**
  - Qwen-2.5-7B-Base and Llama-3.1-8B-Instruct, trained with a modified Reinforce++. No SFT cold start and no process reward.
  - Stage 1: only 350 medium-difficulty questions, with reward = 0.5 for making at least one retrieval call + 0.5 for correct format, and no answer reward.
  - Stage 2: about 8.1k questions, with answer-F1 reward and -2 for bad format.
  - Retrieval: local KILT Wikipedia, about 29M passages, BGE-large retriever.

  — [HTML](https://arxiv.org/html/2503.05592v2)
- **R1-Searcher: results (LLM-judge accuracy).** HotpotQA 0.750 (Qwen) and 0.746 (Llama), vs Standard RAG (Llama) 0.398 and ReARTeR (GPT-4o-mini) 0.506. Bamboogle 0.544. Musique 0.314. GRPO produced longer outputs and more retrievals than Reinforce++, while Reinforce++ did better in-domain. — [HTML](https://arxiv.org/html/2503.05592v2)
- **ReSearch (Chen et al. 2025, arXiv 2503.19470):** Qwen2.5-7B and 32B (base and instruct), trained on a single dataset. The authors report generalization across benchmarks and emergent reflection and self-correction. No numbers in the abstract. — [abs](https://arxiv.org/abs/2503.19470)
- **DeepResearcher (Zheng et al. 2025, arXiv 2504.03160):** end-to-end RL with real web search. Up to +28.9 points over prompt-engineering baselines and up to +7.2 over RAG-based RL agents. Emergent planning, cross-checking sources, reflection, and admitting when no definitive answer exists. Model size not on the abstract page. — [abs](https://arxiv.org/abs/2504.03160)
- **StepSearch (2025, arXiv 2505.15107):** step-wise PPO with process rewards for information gain and a redundancy penalty, using 19k training examples. +11.2% absolute (3B) and +4.2% (7B) over search-RL baselines on multi-hop QA. — [abs](https://arxiv.org/abs/2505.15107)
- **ZeroSearch (2025, arXiv 2505.04588):** replaces the real search engine during RL with an LLM that simulates search results, plus a curriculum that progressively degrades document quality. A 3B simulator works. A 7B simulator is comparable to a real search engine, and a 14B simulator surpasses it. The motivation is avoiding the API cost of hundreds of thousands of search calls. — [abs](https://arxiv.org/abs/2505.04588)
- **ReZero (2025, arXiv 2504.11001):** explicitly rewards retrying a search after a failed first attempt. 46.88% accuracy vs a 25% baseline. Model size not on the abstract page. — [abs](https://arxiv.org/abs/2504.11001)
- **s3 (Jiang et al. 2025, arXiv 2505.14146): setup.**
  - Trains only the searcher (Qwen2.5-7B-Instruct, PPO). The generator stays frozen.
  - Reward: "Gain Beyond RAG" (GBR) = generation accuracy with the searcher's context minus accuracy with naive top-3 RAG. Training uses only questions where naive RAG scores 0.
  - About 2.4k training examples (about 20 PPO steps), about 114 minutes on 5×A100-80GB. Search-R1 needed about 3,780 minutes on 170k examples.

  — [HTML](https://arxiv.org/html/2505.14146v2)
- **s3: results.** General QA average 58.9% vs Search-R1-7B (retrieval-only) 57.8% and RAG-E5 51.1%. Medical QA 76.6% vs 71.8% for Search-R1. The searcher transfers across frozen generators (Qwen 7B / 14B / Claude-3-Haiku). — [HTML](https://arxiv.org/html/2505.14146v2)
- **s3: reward metric.** GenAcc (span match + LLM yes/no) agreed with human labels on 96.4% of 1,000 samples, vs 15.8% for EM. — [HTML](https://arxiv.org/html/2505.14146v2)
- **Empirical study of RL for search agents (arXiv 2505.15117):**
  - A format reward improves results, and intermediate retrieval rewards have limited impact.
  - Model size and type (general vs reasoning model) significantly affect RL outcomes.
  - The search engine used in training strongly affects training dynamics and inference robustness.
  - Only the abstract was read.

  — [abs](https://arxiv.org/abs/2505.15117)
- **Single-GPU feasibility (Unsloth):** for QLoRA GRPO, VRAM is roughly the model's parameter count in GB plus context. Unsloth claims a Qwen2.5-3B "aha" run needed 2×A100 before and about 5 GB VRAM with Unsloth. Its "standby" mode was demonstrated on a single T4 with Qwen3-4B. These are vendor claims for single-turn reasoning, not multi-turn tool use, and the 5 GB figure for 3B is inconsistent across Unsloth's own pages. — [Unsloth RL guide](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide), [Unsloth memory-efficient RL](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/memory-efficient-rl)

### Inferences
- **Most transferable design: s3.** TTWO already has a fixed writer and a calibrated checker. An s3-style setup — train only the planner/searcher, with reward = TriGate P(correct) (or gold match) after the agent's actions minus that of the warm-start draft — directly targets the measured problem: the agent sometimes does worse than a fixed second search. Restricting training to questions where the warm start fails mirrors s3's "naive RAG = 0" filter.
- **Minimal R1-Searcher-style recipe.** A 350-question stage teaching valid tool use, then an outcome stage on the remaining bank questions, is the closest to the few-hundred-question budget.
- **Feasibility on one T4/P100.** Plausible for gemma3-4B with QLoRA via Unsloth/TRL GRPO: 4 rollouts per question, about 2-4k token context, a cached local BM25/dense retriever (cheap, since the corpus is only 131 docs), and a few hundred steps. Rollouts with multi-turn tool calls are slow without vLLM, so expect many hours of Kaggle time (Kaggle sessions are limited to about 12 h). 12B RL on 16 GB is very unlikely to be practical. T4 lacks bf16 and FlashAttention-2 support (general hardware knowledge, unverified here).
- **Where the gains come from.** All published gains are on Wikipedia QA with thousands of questions. With a 131-document corpus, gains may come mostly from learning when to stop, rather than from better search.

### Gaps
- No paper found that runs search-agent RL on a single 16 GB GPU, or on gemma3. GPU-hour figures were only found for s3 and Search-R1.
- Model sizes and full tables for ReZero (I recall Llama-3.2-3B), DeepResearcher (I recall Qwen2.5-7B) and ZeroSearch were not verified.
- Later 2025-2026 follow-ups (for example AutoRefine, ParallelSearch, survey papers) were not checked because of the tool-call budget.

## Q4. Process reward models / step-level verifiers, and using an existing outcome verifier as reward

### Takeaway
Step-level rewards help in some agent papers: AgentPRM lets 3B models beat GPT-4o on ALFWorld, and StepSearch reports +11.2% at 3B. But a controlled study finds that intermediate retrieval rewards have limited impact compared with outcome and format rewards. Using a verifier as the reward is well supported: s3's GenAcc, R1-Searcher's F1, and ReST-meets-ReAct's LLM ranker. TriGate could serve as a dense "gain" reward, since it is already calibrated.

### Cited Findings
- **AgentPRM (Xi et al. 2025, arXiv 2502.10325):** a lightweight actor-critic. Monte Carlo rollouts compute step-value targets for a PRM, which then guides policy optimization. InversePRM learns process rewards from demonstrations without outcome labels. Small 3B models trained this way outperform GPT-4o baselines on ALFWorld. Only the abstract was read, so there are no exact scores. — [abs](https://arxiv.org/abs/2502.10325)
- **StepSearch:** token-level process supervision from information gain (new gold-relevant evidence retrieved) minus a redundancy penalty, giving +11.2% (3B) / +4.2% (7B) absolute over outcome-only search RL. — [abs](https://arxiv.org/abs/2505.15107)
- **Empirical study:** intermediate retrieval rewards have limited impact, and a format reward helps. — [abs](https://arxiv.org/abs/2505.15117)
- **ReST meets ReAct:** a 0-shot PaLM 2-L ranker over sampled steps served as AI feedback, and "rankings matter much more than absolute scores". — [HTML](https://arxiv.org/html/2312.10003)
- **s3:** an outcome verifier (GenAcc, 96.4% human agreement) used as a differential reward ("gain over baseline retrieval"). — [HTML](https://arxiv.org/html/2505.14146v2)

### Inferences
- **Turning TriGate into a step reward.** The change in P(correct) after each action (re-draft and re-score) acts like a process reward, similar to StepSearch's information gain. It can also be used without RL: to rank actions for rejection-sampling SFT, or to train a small value model or classifier over (state, action) that picks the next tool. A learned action-value policy is a principled, non-hand-coded alternative to an LLM planner.
- **Reward hacking.** TriGate was calibrated on pipeline outputs. Once a policy optimizes against it, it may find features that raise P(correct) without correctness (Goodhart). Mix in gold-answer correctness from the bank and keep TriGate frozen.

### Gaps
- No verified numbers for AgentPRM's exact ALFWorld scores, or for any PRM applied to retrieval-QA planners at the 4B scale.

## Q5. Distribution and failure risks (overfitting few hundred questions, reward hacking, tool-use collapse)

### Takeaway
Reported failure modes are concrete:
- Overfitting of self-training on small sets, with regression after iteration 1.
- GRPO collapse after many steps.
- Small open models failing to learn the agent format with fewer than 500 trajectories.
- SFT underperforming RAG.
- Retrieval-token leakage into the loss.

With a few hundred auto-generated bank questions and a 131-document corpus, overfitting to question templates is the dominant risk.

### Cited Findings
- **ReST-EM:** on APPS (2.3k problems), most gain came in iteration 1 and test accuracy regressed in iteration 2. Training accuracy rose linearly while test accuracy did not. — [HTML](https://arxiv.org/html/2312.06585v4)
- **Search-R1:**
  - GRPO "can collapse after many steps", while PPO is more stable.
  - Without masking retrieved tokens, 7B average EM fell from 0.431 to 0.343.
  - SFT on the same data underperformed RAG (0.207 vs 0.304 at 7B).

  — [HTML](https://arxiv.org/html/2503.09516v5)
- **FireAct:** Llama models could not learn the ReAct format from 100-200 trajectories. Mixing in CoT data hurt some models. — [HTML](https://arxiv.org/html/2310.05915)
- **R1-Searcher:** GRPO led to longer outputs and more retrievals, a possible over-search failure mode. R1-Searcher needed an explicit stage-1 reward just to make the model call retrieval at all. — [HTML](https://arxiv.org/html/2503.05592v2)
- **Agent-FLAN:** prior agent-tuning caused hallucinated tool use, which negative samples mitigated. — [abs](https://arxiv.org/abs/2403.12881)
- **Empirical study:** the search engine used in training affects robustness at inference. — [abs](https://arxiv.org/abs/2505.15117)
- **s3:** EM agreed with human labels on only 15.8% of samples, vs 96.4% for GenAcc. A naive EM reward on free-form financial answers would be a noisy, hackable signal. — [HTML](https://arxiv.org/html/2505.14146v2)

### Inferences
- **Protecting the evaluation set:**
  - Split bank questions by source document or question template, to measure leakage.
  - Generate bank questions with a different generator or prompt family than the evaluation set.
  - Make all model, checkpoint and iteration selections on a held-out bank split. The 69 human questions are used once, at the end.
- **Tool-use collapse.** The planner already "rarely uses investigate/compare". RL with outcome-only reward will likely collapse further onto search → answer unless those tools actually raise reward. This is not necessarily bad, but it should be reported as an expected outcome.
- **Retriever coupling.** Train with the same retrievers (bm25 / dense / lsa / structured) used at inference, since behaviour depends on the search engine used in training.
- **Statistical power.** With 21-26 "sent-back" test questions, a few questions' difference is within noise. Training gains below about 10 points will not be detectable on that subset. Use paired bootstrap on the larger bank dev split.

### Gaps
- No paper was found that quantifies overfitting of search-agent RL or SFT specifically at a few hundred questions on a tiny (~100-document) domain corpus. This is an open risk that the project would have to measure itself.

# Parameter-efficient fine-tuning and distillation of small LLMs (1B-12B) for grounded, cited, abstaining answers, on free Kaggle GPUs and a 16 GB Apple Silicon Mac

Scope note: findings marked [V] were checked against the primary source (arXiv, ACL, ICLR, or official docs) in this session. Findings marked [K] come from well-known primary papers whose URLs are correct but whose numbers I did not re-open this session. Treat [K] numbers as "check before quoting".

## 1. PEFT methods and tooling: memory and time on Kaggle T4/P100 or an M-series Mac, and export to Ollama/GGUF

### Takeaway
A 1B-4B model (gemma3 4B, Qwen2.5-3B, Llama-3.2-3B) fits comfortably with QLoRA on one Kaggle T4 (16 GB) using Unsloth. Third-party estimates put Gemma-3-4B QLoRA at 8-12 GB. On a 16 GB M-series Mac, MLX-LM LoRA/QLoRA handles 1B-4B easily, and 7-8B is borderline (about 13-14 GB peak reported). The export path to Ollama is merge, then GGUF (Unsloth `save_pretrained_gguf`, or llama.cpp `convert_hf_to_gguf.py`), then `ollama create`. The most common failure is a chat-template mismatch.

### Cited Findings
- LoRA freezes the pretrained weights and trains low-rank update matrices. For GPT-3 175B it reports about 10,000x fewer trainable parameters and about 3x less GPU memory than full fine-tuning, with quality on par with it [K] — [LoRA, Hu et al. 2021](https://arxiv.org/abs/2106.09685)
- QLoRA backpropagates through a frozen 4-bit (NF4) base model into LoRA adapters, using double quantization and paged optimizers. It fine-tunes a 65B model on a single 48 GB GPU, and its Guanaco model reached about 99.3% of ChatGPT on the Vicuna benchmark [K] — [QLoRA, Dettmers et al. 2023](https://arxiv.org/abs/2305.14314)
- DoRA splits each weight into magnitude and direction and applies LoRA to the direction. It reports consistent gains over LoRA at the same rank on LLaMA commonsense and instruction tasks, with no inference overhead once merged. DoRA is supported in HF PEFT (`use_dora=True`) [K] — [DoRA, Liu et al. 2024 (ICML)](https://arxiv.org/abs/2402.09353)
- Unsloth publishes a Gemma 3 (4B) SFT notebook intended for a free T4 Colab instance — [Unsloth notebooks](https://unsloth.ai/docs/get-started/unsloth-notebooks); [Colab notebook](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Gemma_3_(4B).ipynb)
- A third-party tutorial estimates 8-12 GB VRAM for Gemma-3-4B QLoRA and says it fits within Kaggle GPU limits. It suggests rank 16, alpha 32, dropout 0.1 as starting values. This is an estimate, not a measured benchmark — [CircleCI tutorial, Jan 2026](https://circleci.com/blog/finetuning-gemma-3-on-private-data-with-unsloth/)
- Unsloth exports with `model.save_pretrained_gguf(dir, tokenizer, quantization_method=...)` and `push_to_hub_gguf`. Recommended methods include `q4_k_m`, `q5_k_m` and `q8_0`. The manual route is `save_pretrained_merged(..., "merged_16bit")` followed by llama.cpp `convert_hf_to_gguf.py`. Caveats from the docs: gibberish or repetitive output outside Unsloth is usually caused by a chat-template, EOS or BOS mismatch, and saving can run out of GPU memory, so lower `maximum_memory_usage` (for example to 0.5) [V] — [Unsloth docs: Saving to GGUF](https://unsloth.ai/docs/basics/running-and-saving-models/saving-to-gguf)
- Ollama imports Safetensors directories or GGUF through a Modelfile `FROM` plus `ollama create`. Ollama does not quantize GGUF on import, so quantize first with llama.cpp `llama-quantize` [V] — [Ollama docs: Import](https://docs.ollama.com/import)
- The MLX-LM workflow is `mlx_lm.lora --train --data ... --iters ...` followed by `mlx_lm.fuse` to merge adapters. Community reports from a 16 GB M1:
  - QLoRA on Mistral-7B took about 15-20 minutes and peaked at about 13-14 GB.
  - 8B LoRA needs about 12-14 GB, described as "just barely feasible".
  - `fuse --export-gguf` is reported to be limited to fp16 Llama/Mistral/Mixtral-style models.
  - GGUF export from a 4-bit-quantized base is reported not to work directly. The workaround is to train from a non-quantized base or dequantize on export.

  These are community sources and need checking against the installed mlx-lm version — [mlx-examples LoRA README](https://github.com/ml-explore/mlx-examples/blob/main/lora); [unsloth-mlx README](https://github.com/luongnv89/unsloth-mlx); [KDnuggets MLX guide](https://www.kdnuggets.com/?p=205669)
- The third-party `mlx-lm-lora` package adds QLoRA (4/6/8-bit), DPO and ORPO training on Apple Silicon — [mlx-lm-lora (GitHub)](https://github.com/Goekdeniz-Guelmez/mlx-lm-lora); [PyPI](https://pypi.org/project/mlx-lm-lora/)
- Gemma 3 4B is available in Unsloth-prepared form on Hugging Face — [unsloth/gemma-3-4b-it](https://huggingface.co/unsloth/gemma-3-4b-it)

### Inferences
- **Practical split.** Do training on Kaggle: Unsloth + QLoRA, T4, fp16 because the T4 has no bf16, sequence length 2-4k. Do evaluation and inference on the Mac through Ollama. Gemma-3-4B QLoRA at seq 2048 with r=16 over a few thousand examples should take roughly 1-3 GPU-hours per epoch on a T4. This is my extrapolation, not a measured figure. It fits easily within a 30 h/week quota and leaves room for several ablations.
- **On the Mac,** 4B LoRA in MLX is the safe tier. To avoid the GGUF-from-4-bit problem, train LoRA on the bf16/fp16 base (4B fp16 is about 8 GB of weights, which is tight but plausible on 16 GB with small batch and gradient checkpointing). Alternatively, keep the Mac for evaluation only.
- **Choice of method.** DoRA is a cheap, low-risk switch in PEFT. The expected gains are small and should not be the focus. Data design (sections 2-4) matters far more than LoRA vs QLoRA vs DoRA.
- **Chat template.** Keep the Gemma 3 template identical between training (Unsloth) and serving (Ollama Modelfile TEMPLATE), or exported models degrade.

### Gaps
- I found no measured peak-VRAM or tokens/sec figure for Gemma-3-4B QLoRA on a Kaggle T4 or P100 from an official source. Measure it in the first run.
- The Ollama `ADAPTER` instruction (loading a LoRA adapter without merging) was not covered on the doc pages I fetched. Its support for Gemma 3 adapters is unverified.
- I did not verify the exact current Kaggle quota terms (commonly cited as about 30 GPU h/week, T4x2 or P100) in this session.

## 2. Training LLMs to cite, stay grounded and refuse: ALCE, FRONT, Trust-Align, RAFT, RA-DIT, Self-RAG, R-Tuning

### Takeaway
There is direct, peer-reviewed evidence that fine-tuning small (0.5B-8B) open models on citation and refusal targets beats prompting alone. The best fit for this project is Trust-Align (ICLR 2025 oral), which uses DPO on about 19K pairs and covers 1B-8B models including Llama-3.2-1B/3B, Qwen-2.5 0.5B-7B and Phi-3.5. It optimises exactly the combination needed here: refuse when documents lack the answer, answer correctly, and cite supporting documents. RAFT, which trains with distractor documents and verbatim quoting, and FRONT, which extracts quotes and then answers, add useful training-data design patterns.

### Cited Findings
- **ALCE benchmark** (EMNLP 2023) covers ASQA, QAMPARI and ELI5 with a retrieval corpus. It scores fluency, correctness and citation quality. Citation recall and precision are judged with an NLI model (TRUE/T5-11B) and correlate strongly with human judgment. Even the best models lacked complete citation support about half the time on ELI5 [V] — [Gao et al. 2023, arXiv](https://arxiv.org/abs/2305.14627); [ACL Anthology](https://aclanthology.org/2023.emnlp-main.398); [code](https://github.com/fallcat/ALCE)
- **FRONT** (Findings of ACL 2024) is a two-stage method. First, Grounding-Guided Generation extracts supporting quotes tagged with document IDs. Then it generates the attributed answer, with a consistency-aware alignment stage. With LLaMA-2-7B it reports an average 14.21% citation-quality improvement across ALCE datasets, surpassing ChatGPT [V] — [Huang et al. 2024, arXiv](https://arxiv.org/abs/2408.04568); [ACL](https://aclanthology.org/2024.findings-acl.838); [code](https://github.com/LuckyyySTA/Fine-grained-Attribution)
- **Trust-Score / Trust-Align** (ICLR 2025, oral).
  - Trust-Score measures refusal when documents lack the answer, correctness, and citation support. It is designed to isolate the LLM from retriever quality.
  - Trust-Align builds about 19K examples (question, documents, preferred response, dispreferred response) and aligns with DPO.
  - It beat baselines in 26 of 27 model/dataset configurations on ASQA, QAMPARI and ELI5.
  - For LLaMA-3-8B, v4 reports gains over FRONT of 12.56% (ASQA), 36.04% (QAMPARI) and 17.69% (ELI5). Earlier arXiv versions give different numbers.
  - Tested on LLaMA 1B-8B, Qwen-2.5 0.5B-7B and Phi-3.5 (3.8B).
  - In-context learning did not adapt models effectively.

  [V] — [arXiv 2409.11242 v4](https://arxiv.org/html/2409.11242v4); [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/4c88827decab6c046b881a2c3a99c76f-Abstract-Conference.html); [code](https://github.com/declare-lab/trust-align)
- **RAFT** (Zhang et al. 2024) fine-tunes Llama-2-7B on question + documents. For a fraction P of examples it includes the oracle document plus distractors; the remaining (1-P) get distractors only. Targets are chain-of-thought answers that quote the relevant passage verbatim.

  Table 1 accuracy:

  | Benchmark | RAFT | Llama2-7B + RAG | DSF + RAG | GPT-3.5 + RAG |
  |---|---|---|---|---|
  | PubMed | 73.30 | 58.8 | 71.6 | 71.6 |
  | HotpotQA | 35.28 | 0.03 | 4.41 | 41.5 |
  | HuggingFace | 74.00 | 26.43 | 42.59 | 29.08 |
  | TorchHub | 84.95 | 8.60 | 82.80 | 60.21 |
  | TensorFlow | 86.86 | 43.06 | 60.29 | 65.59 |

  The best P varied by dataset (40-100%); including some oracle-free examples helped. Training used 1 golden document plus 4 distractors. The paper's text is internally inconsistent about the best distractor count, giving 1-4 depending on dataset and section. No compute details are reported [V] — [RAFT arXiv 2403.10131](https://arxiv.org/html/2403.10131v2); [Berkeley blog](https://gorilla.cs.berkeley.edu/blogs/9_raft.html)
- **RA-DIT** (ICLR 2024) fine-tunes the LM to use retrieved text and separately fine-tunes the retriever (Dragon) toward LM preferences. RA-DIT 65B beats in-context RAG baselines by up to +8.9% in 0-shot and +1.4% in 5-shot settings, averaged across tasks. Each step helps, and combining both helps more. The results are at 65B scale, so they do not transfer directly to small models [V, snippet level] — [Lin et al., arXiv 2310.01352](https://arxiv.org/abs/2310.01352); [ICLR](https://proceedings.iclr.cc/paper_files/paper/2024/hash/536d18fbb454f80221465f1a42c6f389-Abstract-Conference.html)
- **Self-RAG** (ICLR 2024) trains a generator to emit reflection tokens (Retrieve, ISREL, ISSUP, ISUSE). The critic is trained on reflection tokens collected by prompting GPT-4 and is then used to label the generator's training data offline. Self-RAG 7B/13B outperformed ChatGPT and retrieval-augmented Llama2-chat on several tasks, with "significant gains" in citation accuracy for long-form generation. I did not re-verify the exact ALCE numbers this session. Generator training used about 150K instances [K] — [Asai et al., arXiv 2310.11511](https://arxiv.org/abs/2310.11511)
- **R-Tuning** (NAACL 2024) runs the base model on the training data, splits examples into certain and uncertain (the model got them wrong), and appends "I am unsure" style refusals to the uncertain ones. It improved answering known questions while refusing unknown ones. Refusal generalised out of domain as a "meta-skill", and calibration was better than with test-time uncertainty methods. The setting is parametric knowledge, not RAG [V] — [Zhang et al., arXiv 2311.09677](https://arxiv.org/abs/2311.09677); [ACL](https://aclanthology.org/2024.naacl-long.394); [code](https://github.com/shizhediao/R-Tuning)

### Inferences
- **For an evidence-grounded investigator,** the refusal signal should come from retrieval context ("is the answer in these documents?"), as in Trust-Align, not from parametric knowledge as in R-Tuning. Unanswerable training examples can be built by deliberately removing the gold document, which is RAFT's (1-P) trick. This yields "missing" ledger entries for free.
- **Recommended data recipe for a 4B generator:**
  - RAFT-style contexts: gold plus 3-4 distractors, with 20-40% gold-removed.
  - FRONT-style targets: quote, then claim, then citation.
  - Trust-Align-style DPO on top.
- **Trust-Align's released 19K data and code** are directly reusable as a starting point and include 1B-3B results. This is the lowest-risk path to a measurable citation and refusal gain.

### Gaps
- I did not extract exact small-model (1B/3B) Trust-Score deltas from the Trust-Align tables.
- I found no published Gemma-3-specific citation fine-tuning result.
- The Self-RAG ALCE precision and recall numbers were not re-verified.

## 3. Distillation from a larger local model (12B) or synthetic data into a 1B-4B model: data sizes and risks

### Takeaway
Distilling labels from a stronger teacher is standard practice: Self-RAG's critic, MiniCheck and Trust-Align all build training data from stronger models. High-quality datasets in the low thousands are typical. The main risk is Gekhman et al.'s finding that fine-tuning on facts the model does not know increases hallucination. In a RAG setting, train only on answers grounded in the provided context, and filter or early-stop.

### Cited Findings
- **Gekhman et al.** (EMNLP 2024) studied closed-book QA. Unknown fine-tuning examples are learned much more slowly than Known ones, and the tendency to hallucinate rises linearly as Unknown examples are fitted. The best dev performance comes when most Known examples and few Unknown ones are fitted. Early stopping, or filtering out Unknown examples, reduces the risk without hurting performance [V] — [arXiv 2405.05904](https://arxiv.org/abs/2405.05904); [ACL](https://aclanthology.org/2024.emnlp-main.444)
- **KnownPatch** (preprint, Nov 2025) proposes a follow-up mitigation: add a small number of Known samples late in training. It links new-knowledge learning to weakened attention on key entities in the question — [arXiv 2511.02626](https://arxiv.org/abs/2511.02626)
- **MiniCheck** (EMNLP 2024) is a Flan-T5 model (770M) fine-tuned on GPT-4-generated synthetic factual-error data plus ANLI. It reaches GPT-4-level accuracy on the LLM-AggreFact grounding benchmark at about 400x lower cost. This shows that a small task model distilled from synthetic teacher data can act as the verifier [V] — [Tang et al., arXiv 2404.10774](https://arxiv.org/abs/2404.10774); [ACL](https://aclanthology.org/2024.emnlp-main.499)
- **LIMA** shows that about 1,000 carefully curated examples suffice for strong instruction-following style alignment ("superficial alignment hypothesis") [K] — [Zhou et al. 2023, arXiv 2305.11206](https://arxiv.org/abs/2305.11206)
- **Trust-Align** used about 19K examples [V]; **Self-RAG** used about 150K [K]. Both are upper references, not minimums — see the section 2 sources.

### Inferences
- **Data size.** For a narrow output format (evidence-ledger JSON over SEC/financial-style documents), about 1-3K teacher-generated, verifier-filtered examples is a reasonable first target. About 300-500 are likely enough to teach the format alone. This is an inference from LIMA and practitioner norms; I found no controlled study for this exact task.
- **The Gekhman risk is lower in RAG** if every target claim is entailed by the supplied context. A cheap safeguard is to run an NLI/MiniCheck filter on the teacher (gemma3 12B) outputs and drop any claim not supported by the context. This prevents the student learning to assert unsupported facts. Also use early stopping on a held-out faithfulness metric, not on loss.
- **A 12B teacher running locally** on a 16 GB Mac (Q4 is about 7-8 GB) is slow but feasible for a few thousand examples overnight. Kaggle T4x2 can run the 12B with vLLM or llama.cpp faster.

### Gaps
- I found no study quantifying hallucination increase from context-grounded (RAG) SFT, as opposed to closed-book SFT.
- I found no paper measuring 12B to 4B distillation specifically for citation tasks.

## 4. Preference optimisation for faithfulness (DPO, ORPO, KTO) with verifier-generated pairs

### Takeaway
DPO on automatically constructed pairs is the best-evidenced, cheapest step after SFT for faithfulness and citation. Trust-Align (DPO, citation and refusal), Context-DPO, SSFO and TrueBrief all report gains. One small-model study found that DPO's advantage over plain SFT is largest below 3B and shrinks with size. ORPO and KTO avoid a reference model or paired data, which saves memory on a T4.

### Cited Findings
- **DPO** optimises preferences directly with a classification-style loss and needs no reward model or RL [K] — [Rafailov et al. 2023, arXiv 2305.18290](https://arxiv.org/abs/2305.18290)
- **ORPO** is a single-stage SFT plus odds-ratio preference loss with no reference model [K] — [Hong et al. 2024, arXiv 2403.07691](https://arxiv.org/abs/2403.07691)
- **KTO** learns from unpaired good/bad labels, a prospect-theory loss that suits binary verifier outputs [K] — [Ethayarajh et al. 2024, arXiv 2402.01306](https://arxiv.org/abs/2402.01306)
- **Trust-Align** uses DPO with automatically constructed preferred and dispreferred responses that target citation, refusal and correctness errors. It improved 26/27 settings, including 1B-3B models [V] — [arXiv 2409.11242](https://arxiv.org/html/2409.11242v4)
- **Context-DPO** uses faithful vs. stubborn responses on the ConFiQA knowledge-conflict benchmark. It reports 35%-280% context-faithfulness improvements on open models [V, search snippet] — [arXiv 2412.15280](https://arxiv.org/abs/2412.15280)
- **SSFO** (preprint 2025) is label-free. The preferred response is the answer generated with context; the dispreferred is the answer without context. It then applies DPO and attributes the gain to shifting probability mass from parametric to context-aligned tokens — [arXiv 2508.17225](https://arxiv.org/abs/2508.17225)
- **TrueBrief** (preprint 2026) builds preference data by injecting hallucinations into reference summaries. Preference optimisation improved faithfulness of small models (<3B), and DPO's relative advantage over SFT diminishes as model size increases — [arXiv 2601.04212](https://arxiv.org/abs/2601.04212)
- Both DPO and ORPO training are available on Apple Silicon through `mlx-lm-lora` — [GitHub](https://github.com/Goekdeniz-Guelmez/mlx-lm-lora)

### Inferences
- **Cost.** DPO with LoRA keeps the reference model implicit (PEFT disables the adapter to get the reference model's log-probabilities), so a 4B DPO on a T4 is feasible with Unsloth or TRL. A full forward pass is needed for both chosen and rejected responses, so expect about 2x the SFT time per example. ORPO and KTO are cheaper alternatives.
- **Pair sources available locally, all free:**
  - Context vs. no-context answers (SSFO).
  - Gold-removed contexts, where the preferred response is a refusal or "missing" and the dispreferred is a confident answer (Trust-Align style).
  - Citation-swap negatives: the same answer with a wrong document ID.
  - Teacher outputs filtered by MiniCheck/NLI, where a pass is chosen and a fail is rejected. This is a form of RLAIF using a fact-checker.

### Gaps
- I found no published cost or quality comparison of DPO vs. ORPO vs. KTO specifically for citation faithfulness at 1-4B.
- The Context-DPO and SSFO numbers come from abstracts or snippets; the full tables were not read.

## 5. Structured output (JSON evidence ledgers): constrained decoding vs. fine-tuning

### Takeaway
Use constrained decoding for syntactic validity. It is free and already in Ollama via a JSON schema in `format`, in llama.cpp via GBNF grammars, and in Outlines. Use fine-tuning or DPO for semantic correctness of the ledger labels (supported / conflicting / inferred / missing). Strict JSON-mode can degrade reasoning, so let the model reason, or quote evidence, inside schema fields that come before the verdict fields, or use two passes.

### Cited Findings
- Ollama structured outputs (Dec 2024) constrain generation to a JSON schema passed in `format`, defined with Pydantic or Zod. The OpenAI-compatible `response_format` is also supported [V] — [Ollama blog](https://ollama.com/blog/structured-outputs)
- llama.cpp supports GBNF grammars and JSON-schema-to-grammar conversion for constrained sampling [K] — [llama.cpp grammars README](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md)
- Outlines compiles regex or JSON-schema constraints into a finite-state machine over the vocabulary for efficient guided generation [K] — [Willard & Louf 2023, arXiv 2307.09702](https://arxiv.org/abs/2307.09702)
- "Let Me Speak Freely?" (EMNLP 2024 Industry Track) found that format restrictions significantly reduce LLM reasoning performance. Stricter constraints cause bigger drops, and JSON-mode was the worst. Key ordering matters. Looser formats reduced variance, and classification tasks can be unaffected or improve [V] — [Tam et al., arXiv 2408.02442](https://arxiv.org/abs/2408.02442); [ACL](https://aclanthology.org/2024.emnlp-industry.91)

### Inferences
- **Schema design.** Order keys as `claim`, then `evidence_quote`, then `doc_id`, then `status`, so the model commits to the quote before the label. This mirrors FRONT's quote-first design and the key-ordering finding.
- **Constrained decoding** guarantees parseable output but not correct labels. Fine-tuning on ledger examples plus schema-constrained decoding at inference is complementary, not either/or.
- **Classification-like ledger labels** are the task type where format restrictions hurt least, according to Tam et al.

### Gaps
- I found no study directly comparing a fine-tuned small model against a constrained-decoding-only small model on claim-level evidence labelling.

## 6. Evaluation protocols: citation precision/recall, faithfulness, abstention, held-out splits

### Takeaway
Reuse the ALCE citation recall and precision definitions (NLI-judged) and the Trust-Score components (refusal correctness, answer correctness, grounded citation). Use MiniCheck or a similar small NLI model as a cheap local judge. Hold out by document or company and time, not by random question split, to avoid leakage.

### Cited Findings
- **ALCE metrics.** Citation recall asks whether the concatenated cited passages entail each statement. Citation precision asks whether each citation is necessary or relevant, judged by an NLI model. Correctness is scored per dataset (EM recall for ASQA, claim recall for ELI5) [V for metric family; detailed definitions K] — [ALCE](https://arxiv.org/abs/2305.14627)
- **Trust-Score** combines response truthfulness, attribution groundedness and refusal behaviour on answerable and unanswerable questions, and is designed to be independent of retriever quality [V] — [Trust-Align](https://arxiv.org/html/2409.11242v4)
- **LLM-AggreFact** unifies grounding fact-checking datasets. MiniCheck-FT5 (770M) matches GPT-4 there and is cheap enough to run locally as a judge [V] — [MiniCheck](https://arxiv.org/abs/2404.10774)

### Inferences
- **Minimal protocol:**
  1. Build about 200-500 held-out questions over held-out filings, mixing answerable, partially answerable and unanswerable (gold-removed) items.
  2. Report citation precision and recall (NLI), claim-level faithfulness (MiniCheck), abstention precision and recall, and the over-refusal rate on answerable items.
  3. Report JSON validity and the ledger-label F1 against a small hand-labelled set.
  4. Compare four arms: base + RAG, SFT, SFT + DPO, and each of those with and without constrained decoding.
- **Avoid judging with the teacher model.** The 12B teacher and its filter should not double as the evaluation judge; use an independent NLI model plus a human spot-check.

### Gaps
- There is no standard abstention metric shared across papers. Trust-Score, R-Tuning's AP and others differ, so pick one and define it explicitly.

## Candidate novel combinations (for the report writer; these are proposals, not established results)
1. **Verifier-in-the-loop DPO for evidence-ledger JSON.**
   - The 12B teacher drafts ledgers.
   - MiniCheck/NLI checks each `supported` claim against its quoted span.
   - Gold-removed contexts produce `missing` targets.
   - Pairs are formed from passing and failing ledgers.
   - Then DPO or KTO (KTO suits per-claim binary verdicts) runs on a 4B student, with schema-constrained decoding at inference.

   This combines Trust-Align, MiniCheck, RAFT and Ollama structured outputs. I found no paper doing exactly this for claim-status ledgers.
2. **RAFT distractors with conflict injection.** Add contradicting distractor passages (for example, an outdated filing value) so the model learns a `conflicting` label. This extends RAFT's irrelevant-distractor idea to knowledge conflict, as in Context-DPO's ConFiQA.
3. **Gekhman-aware filtering for RAG SFT.** Drop teacher targets that contain any claim the NLI filter cannot ground in the provided context, and early-stop on held-out faithfulness.
4. **Small task-model stack.** Pair a fine-tuned 4B generator with a small distilled verifier (MiniCheck-style, under 1B) used at inference to downgrade unsupported claims to `inferred` or `missing`. This is cheap on a 16 GB Mac and gives a "generator + critic" system without Self-RAG's full reflection-token training.

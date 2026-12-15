# Numerical and Financial Claim Verification, Numerical NLI and Table-Text Reasoning (2019-2026)

Scope: evidence for redesigning the TTWO Investigator claim verifier. It currently combines rule checks (numbers with rounding tolerance, entities, fiscal periods) with zero-shot NLI from cross-encoder/nli-deberta-v3-xsmall. Measured failures: it misses order-of-magnitude errors ($2.9B vs $290M got p=0.11), cannot judge rounding (16% vs -15.6%), treats different-period statements as contradictions, and PDF tables get flattened.

Verification status: all findings below were checked this session against an arXiv, ACL Anthology or official project page, unless the Gaps sections say otherwise. Search tools sometimes summarised only the abstract. Where that happened, the note says so.

---

## Q1. Numerical NLI / quantitative reasoning: which methods improve number handling in small transformers?

### Takeaway
Generic pretrained encoders, including BERT-family NLI models, handle numbers poorly. They rely on lexical cues and do not extrapolate magnitudes. The methods with measured gains are:
- intermediate training on automatically generated numeric data (GenBERT: DROP F1 49.3 to 72.3);
- numeracy-specialised checkpoints (on QuanTemp, a FinQA-pretrained RoBERTa beats generic NLI models);
- moving arithmetic out of the model entirely (program execution).

Number-embedding redesigns such as NumGPT exist but need pretraining from scratch, which is impractical here.

### Cited Findings
- EQUATE (Ravichander, Naik, Rose, Hovy, CoNLL 2019) has five NLI test sets featuring quantities. Testing 9 published NLI models, the authors conclude most "are incapable of quantitative reasoning", relying on lexical cues instead. It also introduces Q-REAS, a shallow symbolic semantic-reasoning baseline. — [ACL Anthology K19-1033](https://aclanthology.org/K19-1033/); [arXiv 1901.03735](https://www.arxiv.org/pdf/1901.03735)
- "Do NLP Models Know Numbers? Probing Numeracy in Embeddings" (Wallace et al., EMNLP 2019) has four findings:
  - GloVe and word2vec encode magnitude for numbers up to about 1,000.
  - Character-level embeddings (ELMo) show stronger numeracy than sub-word models, and BERT "struggles".
  - Probes fail to extrapolate outside the training range.
  - Source: [ACL Anthology D19-1534](https://aclanthology.org/D19-1534/); [arXiv 1909.07940](https://arxiv.org/pdf/1909.07940)
- "Injecting Numerical Reasoning Skills into Language Models" (Geva, Gupta, Berant, ACL 2020) adds extra pretraining on automatically generated numeric data, then textual data. This raised GenBERT's DROP F1 from 49.3 to 72.3, matching comparable-size state-of-the-art models. Code and data generators are released. — [arXiv 2004.04487](https://arxiv.org/abs/2004.04487v1); [GitHub ag1988/injecting_numeracy](https://www.github.com/ag1988/injecting_numeracy)
- NumGPT (Jin et al., arXiv 2109.03137) embeds numerals as mantissa (prototype-based embedding) plus exponent embedding, with a numeral-aware loss. It beats GPT and GPT+DICE on measurement estimation, number comparison and math word problems. Peer-reviewed venue not confirmed. — [arXiv 2109.03137](https://arxiv.org/pdf/2109.03137)
- "Representing Numbers in NLP: a Survey and a Vision" (Thawani et al., 2021) offers a taxonomy of numeracy tasks and reviews 18 number encoders and decoders, e.g. value embeddings and DigitRNN. Its key point: BPE and WordPiece split numbers into arbitrary chunks. — [arXiv 2103.13136](https://arxiv.org/abs/2103.13136)
- Recent number-embedding work exists, but neither paper was checked beyond its abstract:
  - single-token number embeddings, which critique xVal and FoNE: [arXiv 2510.06824](https://arxiv.org/pdf/2510.06824)
  - value-aware numeric prefix tokens: [arXiv 2601.09706](https://arxiv.org/html/2601.09706v1)
- QuanTemp (SIGIR 2024) tested numeracy-pretrained checkpoints on real-world numerical claims, fine-tuned:
  - FinQA-RoBERTa-Large scored 58.32 macro-F1, the best result.
  - bart-large-mnli scored 56.71 and RoBERTa-large 54.43.
  - NumT5-small beat T5-small by about 11.8% relative macro-F1 (50.26 vs 44.96).
  - Source: [arXiv 2403.17169](https://arxiv.org/html/2403.17169v1)

### Inferences
- The $2.9B vs $290M miss fits the Wallace and EQUATE findings: sub-word NLI models treat numbers as tokens, not magnitudes. No amount of NLI-threshold tuning will fix that reliably. The fix belongs in a deterministic normalisation layer that parses value × unit × scale (thousand/million/billion) × sign × percent-vs-points, then compares with tolerance. NLI should only judge the non-numeric relation.
- "16%" vs "-15.6%" is a sign and direction problem ("declined 16%" vs a -15.6% change), plus a rounding problem. Handle it with explicit direction-word extraction (declined/fell/decrease → negative) and significant-figure-aware tolerance: 16 is consistent with 15.5 ≤ |x| < 16.5. This is symbolic, not neural.
- If a neural model must see numbers, GenBERT-style synthetic numeric pre-finetuning is the cheapest proven recipe for a small encoder. Running it on DeBERTa-v3-xsmall is untested, so treat it as an experiment.
- Canonicalising numbers in the NLI input should help the cross-encoder, e.g. rewriting "$2.9 billion" to "2,900 million USD" on both sides. The papers support this direction, but I found no paper measuring this exact trick. Flagged as a hypothesis.

### Gaps
- I did not retrieve EQUATE's per-model accuracy tables. One snippet mentioned "+24.2%" and "-8.1%" without context, so it is not used.
- I found no study that benchmarks number canonicalisation of NLI inputs for small DeBERTa models.
- NumGPT's venue and the peer-review status of the 2025/2026 number-embedding preprints are unconfirmed.
- I did not find "QNLI-style numeric benchmarks" beyond EQUATE and QuanTemp in this pass. Other candidates from memory were not verified this session: AWPNLI/NewsNLI inside EQUATE, the Stress Test numerical subset (Naik et al. 2018), and FERMAT (2023).

---

## Q2. Financial fact-checking and claim verification datasets and methods: which models and accuracies?

### Takeaway
Numerical claim verification is still hard. Best macro-F1 is about 58 on QuanTemp, and below 61 F1 on Fin-Fact even with a 7B finance-tuned checker.

Two patterns are consistent:
- Fine-tuned small or mid-size models beat zero/few-shot GPT-3.5 on numeric claims.
- In-domain synthetic perturbation data gives large gains. MiniCheck-7B rose from 59.7 to 70.5 F1 on FinDVer after FISCAL tuning.

### Cited Findings
- **QuanTemp** (Venktesh et al., SIGIR 2024; the arXiv HTML title is "NumTemp"):
  - Size: 15,514 real-world numerical claims from 45 fact-checking sites. Splits are 9,935 train, 3,084 validation and 2,495 test.
  - Labels: False 57.9%, Conflicting 23.3%, True 18.8%.
  - Claim types: statistical 47%, temporal 27%, interval 15%, comparison 11%.
  - Evidence corpus: 423,320 snippets, though the introduction says 443,320, which is internally inconsistent.
  - Results (macro-F1):
    - FinQA-RoBERTa-Large: 58.32
    - bart-large-mnli: 56.71
    - gpt-3.5 few-shot: 47.00
    - gpt-3.5 zero-shot: 33.87
    - gpt-3.5 few-shot with gold evidence: 53.37
  - The Conflicting class is hardest, with best F1 of 47.33.
  - Training only on numerical claims beats mixing in non-numerical claims by about 7.1% relative macro-F1.
  - Source: [arXiv 2403.17169](https://arxiv.org/html/2403.17169v1)
- **QuanTemp++** (arXiv Oct 2025) adds about 15k claims and a 165.7k-record open corpus built to fix temporal leakage in the evidence. Only the abstract was seen. — [arXiv 2510.22055](https://arxiv.org/html/2510.22055v1)
- **Fin-Fact** (Rangapur et al., 2023): multimodal (text + image) financial claims with expert explanations from PolitiFact, Snopes and FactCheck. A comparison table lists 3,369 items. The licence conflicts: MIT on GitHub, Apache-2.0 on Hugging Face. — [arXiv 2309.08793](https://arxiv.org/html/2309.08793v2); [GitHub IIT-DM/Fin-Fact](https://github.com/IIT-DM/Fin-Fact); [HF dataset](https://huggingface.co/datasets/amanrangapur/Fin-Fact/blob/main/README.md?code=true)
- **FinDVer** (Zhao et al., EMNLP 2024): explainable entailed/refuted verification over long, hybrid text+table financial documents.
  - Sources disagree on size. The arXiv v1 says 2,400 expert-annotated examples in 3 subsets (information extraction, numerical reasoning, knowledge-intensive). The ACL version reportedly says 4,000 in 4 subsets. Unresolved.
  - An aggregator says documents average about 40K tokens and about 41 tables. This is unverified secondary data.
  - 25 LLMs were tested in long-context and RAG settings. GPT-4o is best but still lags human experts.
  - Source: [ACL 2024.emnlp-main.818](https://aclanthology.org/2024.emnlp-main.818); [arXiv 2411.05764](https://arxiv.org/abs/2411.05764)
- **FISCAL** (arXiv 2511.19671, Nov 2025):
  - Data: synthetic claim-document pairs from FinanceBench evidence. Six generators: paraphrase, conflict insertion, fact exclusion, fact value distortion (values, dates, entities), mis-attribution and summarisation. LLM judges filtered them (κ=0.892). Splits are 14,304 train, 1,792 eval and 1,784 test.
  - Model: MiniCheck-7B with LoRA, outputting a single yes/no token whose P(yes) is the confidence score.
  - F1, MiniCheck-FISCAL vs MiniCheck-7B: FISCAL-test 86.43 vs 67.27; FinDVer 70.53 vs 59.69; Fin-Fact 60.69 vs 53.14.
  - FinDVer FDV-IE accuracy: 75.6, vs GPT-4o 78.5 and Claude-3.5-Sonnet 80.5. So the abstract's claim that it "rivals" these models is generous.
  - Ablation: removing the paraphraser cut F1 from 86.43 to 66.86, the largest drop. Removing value distortion alone barely mattered (86.28).
  - Source: [arXiv 2511.19671](https://arxiv.org/html/2511.19671v1)
- **MiniCheck** (Tang, Laban, Durrett, EMNLP 2024): Flan-T5 checkers trained on GPT-4-synthesised hard errors plus standard entailment data. MiniCheck-FT5 (770M) reaches GPT-4-level accuracy on LLM-AggreFact at about 400x lower cost. It beats prior specialised systems by 4-10 points absolute. Models, data-synthesis code and the benchmark are released. — [arXiv 2404.10774](https://arxiv.org/abs/2404.10774); [ACL 2024.emnlp-main.499](https://aclanthology.org/2024.emnlp-main.499)
- **FinQA** (Chen et al., EMNLP 2021): 8,281 QA pairs with gold reasoning programs, written by 11 finance professionals over S&P 500 earnings reports.
  - FinQANet execution accuracy is 65.05% in the paper. A later paper cites 61.24%, possibly a different setup.
  - Experts reach about 91.16% execution accuracy and non-expert crowd workers 50.68%.
  - Source: [arXiv 2109.00122](https://arxiv.org/abs/2109.00122)
- **SciTab** (Lu, Pan, Liu, Nakov, Kan, EMNLP 2023): 1,225 scientific-table claims labelled Supported, Refuted or NEI, needing compositional reasoning. All models except GPT-4 were "barely above random", and chain-of-thought gave little gain. A 2025 follow-up found models score high label macro-F1 but low cell-selection (rationale) accuracy, even GPT-4o. — [arXiv 2305.13186](https://arxiv.org/abs/2305.13186v3); [Findings EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.135.pdf)
- **VitaminC** (Schuster, Fisch, Barzilay, NAACL 2021): over 400k claim-evidence pairs from more than 100k Wikipedia revisions that change a fact, plus synthetic pairs. Contrastive training improved robustness by 10% on adversarial fact verification and 6% on adversarial NLI (abstract figures). — [ACL 2021.naacl-main.52](https://aclanthology.org/2021.naacl-main.52)

### Inferences
- FISCAL is the closest prior art to TTWO Investigator: SEC-style evidence, atomic numeric claims, perturbation negatives and a calibrated P(yes) score. Its recipe (atomic claim extraction, then perturbation, then judge filtering) can be copied at small scale for Take-Two filings.
- A 7B LoRA model is heavy for a 16 GB Mac at query time. It is feasible on a free Kaggle T4/P100 for training, and possibly for 4-bit inference on Mac, though latency is unmeasured.
- MiniCheck-FT5 (770M), or a smaller MiniCheck variant if one exists (unverified), is a realistic drop-in replacement for nli-deberta-v3-xsmall. It runs on CPU/MPS. Fine-tuning it on FISCAL-style TTWO pairs is a plausible upgrade path.
- QuanTemp's finding that numeric-only training helps argues for a dedicated numeric verifier head or model, not one general NLI model.
- The paraphrase ablation in FISCAL suggests the most valuable synthetic negatives may be paraphrase-preserving positives. These teach the model not to flag rewording as contradiction, which matches the observed false contradictions.

### Gaps
- Not verified this session, so no numbers are reported for: TAT-QA (Zhu et al. ACL 2021; TagOp), ConvFinQA (Chen et al. EMNLP 2022), FinanceBench (Islam et al. 2023), TabFact (Chen et al. ICLR 2020), FEVEROUS (Aly et al. 2021) and Climate-FEVER (Diggelmann et al. 2020). Do not cite figures for these without checking the papers.
- No search hit turned up "FinFact" as a dataset distinct from Fin-Fact.
- FinDVer's final size is unresolved: 2,400 vs 4,000.

---

## Q3. Program-of-thought / executable verification and hybrid symbolic+neural verification: does it reduce numeric errors?

### Takeaway
Moving arithmetic into executed code is consistently better than having a model "reason" numbers in text. PoT averages about 12% over chain-of-thought on FinQA, ConvFinQA, TAT-QA and math sets. Claim decomposition (including program-based decomposition) adds about 1-5 macro-F1 points on numerical claim verification.

### Cited Findings
- Program of Thoughts (Chen, Ma, Wang, Cohen; TMLR 2023):
  - Codex writes Python/SymPy programs that are then executed.
  - Average gain is about 12% over CoT across GSM8K, AQuA, SVAMP, TabMWP, MultiArith, FinQA, ConvFinQA and TAT-QA, in few-shot and zero-shot settings.
  - With self-consistency it is near state of the art on the financial sets.
  - Per-dataset numbers were not reliably extracted.
  - Source: [arXiv 2211.12588](https://arxiv.org/abs/2211.12588)
- FinQANet (FinQA paper) uses a retriever plus a program generator over a small DSL (add, subtract, divide, compare, table ops). Execution accuracy is 65.05% vs about 91% for experts. — [arXiv 2109.00122](https://arxiv.org/abs/2109.00122)
- Claim decomposition on QuanTemp, with a RoBERTa-Large-MNLI verifier (macro-F1):

  | Setup | Macro-F1 |
  |---|---|
  | Original claim | 52.48 |
  | ProgramFC decomposition | 53.43 |
  | ClaimDecomp | 57.12 |
  | Gold evidence | 62.85 |

  The largest gains were on comparison and interval claims and on the Conflicting class. — [arXiv 2403.17169](https://arxiv.org/html/2403.17169v1)
- EQUATE's Q-REAS is a symbolic quantity-reasoning baseline, i.e. an early hybrid. — [ACL K19-1033](https://aclanthology.org/K19-1033/)
- Later PoT work for finance (FINDER, 2025) reports execution-accuracy gains of 5.98 on FinQA and 4.05 on ConvFinQA over the prior state of the art. Only the abstract or snippet was seen. — [arXiv 2510.13157](https://arxiv.org/abs/2510.13157v1)

### Inferences
- For TTWO Investigator, "verify by computing" means extracting the claim into a structured tuple: (metric, value, unit, scale, sign, period, entity, basis such as GAAP or non-GAAP, comparison type such as level, YoY or QoQ). Then pull the matching cell or sentence and compute deterministically. Derived claims ("revenue grew 16%") are recomputed from the two period values.
- An LLM is only needed for parsing into the tuple, and a small local LLM or rules may suffice. This is a stronger form of the current rule verifier and directly fixes the magnitude and rounding failures.
- Decomposition helps mostly on comparison and interval claims, which are common in earnings releases (e.g. "net bookings of $X to $Y").

### Gaps
- I could not confirm exact PoT accuracies on FinQA, ConvFinQA or TAT-QA. The snippets were scrambled.
- I found no paper that directly measures the reduction in numeric false negatives from adding a symbolic checker in front of an NLI model for financial claims. This is a gap and a possible contribution.

---

## Q4. Table extraction and table reasoning from PDFs: tools, accuracy, CPU/MPS cost

### Takeaway
On financial filings, rule-based extractors (Camelot) perform poorly. Learned structure recognition (Table Transformer) has high recall but low precision. Docling leads recent scientific-PDF benchmarks. No rigorous head-to-head on SEC filings was found.

For table reasoning, intermediate pretraining with counterfactual and synthetic statements (TAPAS) gave about 6 points on TabFact. That is relevant because it is the table analogue of VitaminC-style contrastive data.

### Cited Findings
- TASER (arXiv 2508.13404), on SEC-style fund filings: Camelot variants scored 13-34% F1. Table Transformer scored 49.31% F1 with near-total recall but 32.75% precision. — [arXiv 2508.13404](https://arxiv.org/pdf/2508.13404)
- Comparative study on DocLayNet categories (arXiv 2410.09871): Table Transformer led table detection on financial documents with high recall, and Camelot did best on government tenders. This measures detection, not cell accuracy. — [arXiv 2410.09871](https://arxiv.org/html/2410.09871v1)
- Benchmark on heterogeneous scientific PDFs (arXiv 2511.16134, 2025): Docling scored well above pdfplumber and Camelot on several table metrics. The domain is scientific, not financial. — [arXiv 2511.16134](https://arxiv.org/pdf/2511.16134)
- A 2026 master's thesis compares Docling and other tools on 50 insurance financial tables. Only the table of contents was visible, so there are no findings to report. — [Ahmad 2026, Åbo Akademi](https://www.doria.fi/bitstream/10024/194924/2/ahmad_muhammad.pdf)
- A blog figure of "97.9% cell accuracy" for Docling has no study behind it and is not reliable. — [dev.to](https://dev.to/vtempest/pdf-gec)
- TAPAS intermediate pretraining (Eisenschlos, Krichene, Müller, Findings EMNLP 2020):
  - Counterfactual statements (entity swaps in table-paired sentences) and synthetic statements give +6 points over the previous state of the art on TabFact with BERT-base.
  - Google says this cuts the gap to human performance by about 50%.
  - Column selection to 256 tokens makes it up to 2x faster with a very small accuracy loss.
  - Source: [arXiv 2010.00571](https://arxiv.org/pdf/2010.00571v1); [Google Research blog](https://research.google/blog/learning-to-reason-over-tables-from-less-data/); [SemEval-2021 follow-up, 68.03 vs 57.01](https://arxiv.org/abs/2104.01099)
- SciTab: claim-label F1 can be high while cell-level grounding stays low, so label accuracy overstates true table reasoning. — [Findings EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.135.pdf)

### Inferences
- For SEC 10-K/10-Q filings, a better route than PDF table extraction is often the EDGAR HTML/iXBRL source. XBRL facts already carry concept, value, scale (decimals), unit and period context, which removes most of the magnitude and period ambiguity. This is not cited from a paper here and is flagged as an engineering inference. For earnings-release PDFs, Docling (with its TableFormer model) is the first candidate to test, with pdfplumber as a cheap fallback for born-digital, ruled tables.
- Serialising tables as row-header | column-header | value | period triples, rather than flattened text, makes them directly usable by the symbolic checker in Q3. Neural table models (TAPAS/TAPEX/OmniTab) are then optional.
- TAPAS-base is about the size of BERT-base, so it is runnable on CPU/MPS. Its 512-token limit means large financial tables need column or row selection first.

### Gaps
- No measured CPU or Apple-MPS throughput was found for Docling, Table Transformer or TAPAS/TAPEX in this pass. Benchmark locally.
- TAPEX and OmniTab results were not verified this session, and no numbers are given.
- No rigorous cell-level benchmark of extractors on SEC filings or earnings releases was found.

---

## Q5. Contrastive/counterfactual training data and fine-tuning a small NLI model on a few hundred to a few thousand in-domain pairs

### Takeaway
Contrastive minimal-edit data has repeatedly improved verifier robustness: VitaminC +10% adversarial FV, TAPAS counterfactuals +6 on TabFact, FISCAL +11 F1 on FinDVer. Synthetic numeric data also teaches numeracy (GenBERT +23 F1 on DROP).

No paper found measures the specific setting of DeBERTa-v3-xsmall plus a few thousand financial pairs, so the expected gain is an extrapolation.

### Cited Findings
- VitaminC: training on revision-based contrastive pairs gives +10% on adversarial fact verification and +6% on adversarial NLI. — [ACL 2021.naacl-main.52](https://aclanthology.org/2021.naacl-main.52)
- FISCAL perturbation types: value distortion, conflict insertion, fact exclusion, mis-attribution, paraphrase and summarisation.
  - 14.3k training triplets lifted MiniCheck-7B by +10.8 F1 on FinDVer and +7.6 on Fin-Fact (out-of-domain test sets).
  - The paraphrase generator mattered most (removing it cost -19.6 F1 in-domain).
  - Source: [arXiv 2511.19671](https://arxiv.org/html/2511.19671v1)
- MiniCheck: about 14k-scale GPT-4-synthesised hard examples plus standard NLI data let a 770M model match GPT-4 on grounding fact-checks. The exact training size was not verified this session. — [arXiv 2404.10774](https://arxiv.org/abs/2404.10774)
- TAPAS counterfactual entity-swap pretraining gives +6 on TabFact. — [arXiv 2010.00571](https://arxiv.org/pdf/2010.00571v1)
- GenBERT: synthetic numeric pretraining gives DROP F1 49.3 → 72.3. — [arXiv 2004.04487](https://arxiv.org/abs/2004.04487v1)
- QuanTemp: training on numeric claims only beats mixing in general claims (about +7.1% relative macro-F1). — [arXiv 2403.17169](https://arxiv.org/html/2403.17169v1)

### Inferences
Recommended recipe:
- Generate 2-5k pairs from TTWO filings. Take true atomic claims from 10-K/10-Q/earnings releases, then apply these perturbations:
  - scale swap (billion↔million, ×10, ×1000)
  - sign or direction flip (increase↔decrease)
  - rounding-preserving paraphrase, labelled SUPPORT, e.g. 15.6% → "about 16%"
  - rounding-violating edit (15.6% → 18%)
  - period swap (FY2025 ↔ FY2024; Q3 ↔ Q2), labelled NOT-ENOUGH-INFO or MISMATCHED-SCOPE, not CONTRADICT
  - GAAP↔non-GAAP / net revenue↔net bookings mis-attribution
  - entity swap (Take-Two vs EA)
- Then fine-tune from an NLI checkpoint (cross-encoder/nli-deberta-v3-small or xsmall), keeping some MNLI/VitaminC data mixed in to limit forgetting.

Risks:
- The model may learn generator artefacts, so evaluate on a hand-labelled set of real claims, not synthetic ones.
- Label noise in LLM-generated pairs; FISCAL used dual judges.
- Overfitting with very few pairs.
- Most important: a neural model will still be unreliable at magnitude comparison (Wallace: no extrapolation). Keep the symbolic numeric check as the primary arbiter and use the fine-tuned NLI for relation and scope.

Cost: DeBERTa-v3-xsmall/small fine-tuning on a few thousand pairs is minutes-scale on a free Kaggle T4, and feasible on an M-series Mac via MPS. These are engineering estimates, not measured here.

### Gaps
- I found no published learning curve for small DeBERTa NLI models fine-tuned on a few hundred to a few thousand in-domain financial pairs. Expected gains cannot be quoted.
- VitaminC per-model numbers beyond the abstract were not retrieved.
- Whether a smaller-than-770M MiniCheck variant (e.g. RoBERTa or DeBERTa based) exists was not verified this session.

---

## Q6. Calibration of verifier scores for downstream abstention

### Takeaway
Pretrained transformers are fairly well calibrated in-domain. Temperature scaling further reduces in-domain ECE. Label smoothing helps out-of-domain, with up to 3.5x lower OOD calibration error than baselines.

Zero-shot use of an NLI model on financial claims is effectively out-of-domain, so its raw probabilities (e.g. p=0.11) should not drive abstention without recalibration on in-domain labelled pairs.

### Cited Findings
- "Calibration of Pre-trained Transformers" (Desai & Durrett, EMNLP 2020) covers BERT and RoBERTa on SNLI/MNLI-style NLI, QQP and SWAG:
  - They are calibrated in-domain out of the box.
  - Temperature scaling (one scalar on the logits, from Guo et al. 2017) further reduces in-domain ECE.
  - Label smoothing helps OOD, with up to 3.5x lower OOD calibration error.
  - Code: github.com/shreydesai/calibration.
  - Source: [ACL 2020.emnlp-main.21](https://aclanthology.org/2020.emnlp-main.21); [arXiv 2003.07892](https://arxiv.org/abs/2003.07892)
- FISCAL and MiniCheck expose a single P(yes) probability intended as a confidence score, which is a natural target for temperature or Platt scaling. — [arXiv 2511.19671](https://arxiv.org/html/2511.19671v1)

### Inferences
- Fit a temperature, or Platt or isotonic scaling, on about 200-500 hand-labelled TTWO claim/evidence pairs. Then choose the abstention threshold from a risk-coverage curve rather than a fixed 0.5.
- Calibrate per claim type (numeric-exact, derived/percentage, qualitative), since error profiles differ.
- Combine the symbolic check's deterministic outcome as a hard gate: if the numbers mismatch beyond tolerance, refute regardless of NLI.

### Gaps
- I did not retrieve Desai & Durrett's exact ECE numbers per task.
- I found no calibration study specific to financial claim verifiers.

---

## Cross-cutting: unexplored combinations relevant to period/scope-aware numeric verification (candidate novelty)

### Takeaway
The literature treats numeric correctness (QuanTemp, FinQA/PoT) and temporal grounding (temporal claim verification, TSVer) separately. None of the papers found treats period or scope mismatch as its own verdict class, distinct from "contradiction", for financial claims.

### Cited Findings
- Evidence-Based Temporal Fact Verification (Barik, Hsu, Lee; EMNLP 2024 industry track) links time expressions to events so retrieved evidence shares the claim's timeline, and introduces two temporal claim datasets. — [arXiv 2407.15291](https://arxiv.org/abs/2407.15291)
- TSVer (Strong & Vlachos, EMNLP 2025) verifies claims against time-series evidence. Choosing a different date range often changes the verdict. Even Gemini-2.5-Pro struggles. The claim count differs between versions: 287 vs 304. — [arXiv 2511.01101](https://arxiv.org/html/2511.01101)
- QuanTemp: 27% of real numerical claims are temporal, and the Conflicting class (partly true, mixed scope) is hardest, with best F1 47.33. — [arXiv 2403.17169](https://arxiv.org/html/2403.17169v1)
- QuanTemp++ was motivated by temporal leakage in evidence, i.e. evidence published after the claim. — [arXiv 2510.22055](https://arxiv.org/html/2510.22055v1)

### Inferences (candidate novelty; none found already published in this search)
1. **A 4-way scope-aware verdict scheme**: SUPPORTED, REFUTED, SCOPE-MISMATCH (different fiscal period, segment, GAAP basis or entity) and NEI. Train with VitaminC/FISCAL-style period-swap perturbations labelled SCOPE-MISMATCH, not REFUTED. This directly addresses the observed false contradictions.
2. **Fiscal-calendar normalisation as a symbolic layer**: Take-Two's fiscal year ends 31 March, so "FY2025" means calendar Apr 2024 to Mar 2025. Map claims and evidence to canonical (start, end) intervals before comparison. Combining this with numeric tolerance and NLI is not covered by any paper found.
3. **Rounding-aware tolerance from significant figures** (a claim of "16%" implies the interval [15.5, 16.5)), plus direction semantics, as a formal check. EQUATE's Q-REAS is the nearest precedent, but it is not financial or period-aware.
4. **XBRL-grounded verification**: use iXBRL facts (concept, period context, decimals) as structured evidence for symbolic checks, with NLI only for text spans. No paper on this was found in the search (gap, not a confirmed absence).
5. **Calibrated hybrid gate**: a symbolic verdict combined with a temperature-scaled NLI probability, with selective prediction and risk-coverage evaluation on a TTWO-specific test set.

### Gaps
- I did not systematically search for XBRL-based claim verification or fiscal-calendar-aware fact checking. A targeted search is needed before claiming novelty.
- No financial benchmark was found with an explicit "wrong period / scope" label.

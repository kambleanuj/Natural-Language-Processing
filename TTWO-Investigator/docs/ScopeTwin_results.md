# ScopeTwin-NLI: results (2026-12-12)

All numbers come from `experiments/scopetwin_runs.sh` (one JSON per run in `experiments/results/`,
config and seed inside), aggregated by `experiments/scopetwin_summary.py` into
`experiments/results/scopetwin_summary.md`. Seeds 1-3, mean ± sample std. Mac mini M6 (MPS).

## What was built

A 7-way pair classifier (consistent, contradiction, different_period, different_entity,
different_scope, terminology, unrelated) fine-tuned from `cross-encoder/nli-deberta-v3-xsmall`.

- **Data** (`src/ttwo/train/scopetwin_data.py`): label-by-construction pairs built from our own
  corpus. A real sentence (anchor) is restated as a short claim and then edited in one controlled
  way: change the number (contradiction), change the period (different_period), the metric name
  (terminology), add a scope qualifier (different_scope), change the company (different_entity),
  or keep it the same (consistent); plus unrelated pairs and natural different-period pairs
  (near-identical sentences from two quarterly releases). Train 4,527 / held-out 407 pairs.
  Held-out pairs come only from Q3 FY2025 (period split). Sentences used in the blind 60 or the
  21 draft pairs are excluded from training.
- **Model inputs**: each side gets slot tags `[P=period][S=scope:subject][M=metric][B=basis][K=source]`
  from our fact extractor, and numbers are written in one canonical form (`$1.35 billion` ->
  `1,350.0 million USD`).
- **Loss**: cross-entropy (label smoothing 0.1) + counterfactual margin loss (an edited pair must
  score lower on "consistent" than its unedited twin, alpha 0.5) + period loss (a period edit must
  not raise P(contradiction), beta 0.2).
- **Arms (ablations)**: `full` (everything); `plain` (no tags, no canonical numbers, no extra
  losses, no smoothing: plain fine-tuning); `notags` (full minus slot tags); `nonatural` (full
  minus the natural different-period pairs).
- **Baselines**: our rule-based checker (`src/ttwo/evidence/contradiction.py`, no NLI here) and the
  same DeBERTa with the 7-way head initialised from its NLI head but not trained (zero-shot).
- **Hybrids**: `rules_then_model` (model only where the rules say insufficient/unrelated) and
  `model_with_gate` (rules override when they say contradiction or consistent).

## Results

Three test sets:
- **heldout**: synthetic pairs from the held-out quarter (n=407). Same generator as training.
- **draft21**: 21 natural pairs written by Claude (dev set; the same author as the rules).
- **blind60**: 60 natural pairs sampled blind from the corpus; labels drafted by a separate AI
  instance and accepted unchanged by Anuj (see AI usage log). No pair has the label
  "contradiction", so contradiction recall cannot be measured on it.

| method | heldout acc | draft21 acc | blind60 acc | blind60 look-alikes called contradiction |
|---|---|---|---|---|
| rules (no NLI) | 0.715 | **0.857** | 0.083 | 0.108 |
| zero-shot NLI | 0.300 | 0.190 | 0.117 | 0.297 |
| full: model | 0.981 ± 0.003 | 0.333 ± 0.096 | 0.250 ± 0.058 | 0.135 ± 0.027 |
| plain: model | 0.925 ± 0.014 | 0.349 ± 0.028 | 0.305 ± 0.025 | 0.099 ± 0.031 |
| notags: model | 0.925 ± 0.009 | 0.413 ± 0.110 | **0.322 ± 0.035** | **0.081 ± 0.027** |
| nonatural: model | 0.982 ± 0.002 | 0.301 ± 0.055 | 0.239 ± 0.026 | 0.099 ± 0.041 |
| notags: rules_then_model | 0.717 | **0.905** | 0.111 ± 0.010 | 0.108 |
| full: model_with_gate | 0.912 | 0.555 ± 0.073 | 0.222 ± 0.054 | 0.216 ± 0.027 |

Full table with macro-F1 and all hybrids: `experiments/results/scopetwin_summary.md`.
Training time: about 9 min (full) and 6 min (plain/notags) per run on MPS.

## What this means (honest reading)

1. **Training works on the synthetic task, but this does not transfer to natural pairs.** The full
   model reaches 0.98 on held-out synthetic pairs (rules 0.72, zero-shot 0.30). On natural pairs it
   drops to 0.25-0.33. This is the synthetic-to-real gap the research report warned about: the
   model learns how our generator edits sentences, not how real documents differ.
2. **Fine-tuning still clearly beats the zero-shot NLI baseline on natural pairs.** On blind60 the
   trained models score 0.24-0.32 vs 0.12, and they call look-alike pairs "contradiction" about
   half to a third as often (0.08-0.14 vs 0.30). This is the problem the project started from
   (zero-shot NLI flags different-period pairs as contradictions), and fine-tuning reduces it.
3. **Our design additions help on synthetic data and hurt on natural data.** Slot tags, canonical
   numbers and the extra losses lift held-out accuracy from 0.925 (plain) to 0.981 (full). On
   blind60, plain (0.305) and notags (0.322) beat full (0.250). The tags appear to make the model
   rely on tag patterns that look different in real text. Natural different-period pairs make no
   clear difference (nonatural vs full, within one std).
4. **Biggest error:** real different-period pairs are called "unrelated" (42 of 99 seed-pooled
   different_period rows for the full model). Natural pairs from different quarters are worded more
   differently than our synthetic edits, so the model does not see them as the same statement.
5. **Rules vs model depends on who wrote the labels.** The rules score 0.857 on draft21 but 0.083
   on blind60. draft21 was written by the same author as the rules (same conventions). On blind60
   the labeller checked "different period" before "different scope", while the rules check scope
   first: most rule errors are different_period -> different_scope. So blind60 accuracy partly
   measures a convention mismatch, not only a mistake. The look-alike false-alarm column does not
   depend on that ordering, and there the rules (0.108) and the best model (0.081) are similar.
6. **Hybrids:** `rules_then_model` with notags gives the best draft21 score (0.905) but does not
   help on blind60, where the rules are confident (and conventionally "wrong") on most rows.

## Decision for the system

- The **rule checker stays the default** for contradiction typing in the app. No ScopeTwin
  variant beats it on the dev pairs, and the blind60 gain comes with a label-convention caveat.
- ScopeTwin (notags arm) is reported as the **section C fine-tuned component** with a clear win
  over its baseline (zero-shot NLI) on natural pairs, and as an honest negative result for the
  slot-tag design. It is a candidate signal for TriGate, not a replacement for the rules.
- Models were not saved in these runs (`--save` off). To use one in the app, re-train the chosen
  arm with `--save` (about 6 min).

## Limitations

- blind60 labels are AI-drafted and human-accepted, not independently human-labelled; no
  contradiction rows; 19 rows were flagged low-confidence by the drafter.
- draft21 is small and was written by the rules' author; it was used to make design decisions
  early on (claim-style data), so it is a dev set, not a test set.
- One run (nonatural_s1) was slowed by memory swapping (2,372 s). The results are unaffected:
  nonatural_s2 was restarted after a memory fix and produced identical loss values.
- Memory fix: `torch.mps.empty_cache()` every 25 steps (only memory, the maths are unchanged).

## Not done yet

- A larger natural training stratum (hand-checked pairs) to close the synthetic-to-real gap.
- Contradiction recall on natural data (needs natural contradiction pairs).
- Saved model and an app integration.

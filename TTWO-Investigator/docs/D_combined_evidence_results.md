# D. Does the answer depend on the combined evidence? (2026-12-14)

Script: `experiments/d_combined_evidence.py` (frozen: `experiments/frozen/d_combined_20261214.sha256`).
Results: `experiments/results/d_combined_evidence_dev_{gemma312b,gemma34b}[_strict].json`.
Questions: the 8 checked DEV questions whose reference names 2+ evidence items. Writer = production prompt,
temperature 0, seed 0. Measurement only; nothing was tuned on it. Test questions not used.

Design: the writer gets N = (evidence chunks + 2) passages in every condition.
ALL = every evidence item + filler; DROP e = evidence item e replaced by filler; ONLY e = only item e + filler.
Key-fact recall = share of the reference answer's numbers in the answer (content words if it has none).
"Depends" = ALL scores higher than every ONLY e (no single evidence item is enough).
- normal: filler = the router's other results (they may repeat a fact from another document);
- strict: filler may also not contain any number of the reference answer, so removing an item removes the
  INFORMATION, not only that passage. Strict was added after the first run showed that filler often repeated
  the facts (disclosed; hash appended before the strict run).

| | ALL | best single item | mean drop-one | ALL - best single (95% CI) | depends |
|---|---|---|---|---|---|
| **12B strict** | **0.73** | 0.52 | 0.51 | **+0.21 [+0.06, +0.35]**, 5 wins / 1 loss / 2 ties | **5/8** |
| 12B normal | 0.79 | 0.71 | 0.64 | +0.08 [-0.02, +0.22] | 2/8 |
| 4B strict | 0.48 | 0.46 | 0.42 | +0.02 [-0.03, +0.09] | 1/8 |
| 4B normal | 0.54 | 0.70 | 0.58 | -0.16 [-0.35, +0.07] | 1/8 |

Reading:
1. **With 12B, the answer depends on combining evidence**: when each piece of information is available only from
   its own evidence item (strict), giving all items beats the best single item by 0.21 (CI excludes 0) and taking
   any one item away lowers the answer from 0.73 to 0.51 on average. Examples: Q040 (GTA VI day one vs GTA V first
   24 h: needs both figures), Q041 (GTA V sell-in 220M -> 235M: needs both 10-Qs), Q046 (RCS -5% GAAP vs -9%
   bookings), Q026 (release-date timeline).
2. **In the normal setting one passage is often enough** (2/8): the corpus repeats facts across documents (an IR
   release and its SEC copy, news restating figures), so "several evidence items" does not always mean "several
   needed passages".
3. **4B does not combine evidence reliably**: with more evidence it often does worse than with one item (normal:
   0.54 vs 0.70). Consistent with G7 and the end-to-end results: 12B is the configuration for multi-document
   questions.
4. Q050 (is $3.79B revenue?) never depends: its reference is a definition answered by one passage; Q033 is answered
   fully by one passage.

Limits: 8 questions, one run per condition (temperature 0); key-fact recall is an automatic proxy; filler choice
affects the result (shown by normal vs strict). The mechanism itself (decompose -> retrieve per step -> combine,
"missing" when a step's evidence is removed) is also covered by unit tests (`tests/test_reasoning_offline.py`).

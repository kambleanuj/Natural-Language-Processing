# Section G: resource-constrained optimisation (working notes)

**Status: DRAFT.** All quality numbers use the 19 **dev** questions, whose reference answers and
evidence are not yet checked by Anuj (very wide confidence intervals; dev was also used to fix
bugs, so numbers are optimistic). Speed numbers are from the **Mac mini** (M-series, 16 GB, MPS);
the **MacBook Air M4** (demo machine, fanless) has **not** been measured yet. Every number comes
from a script in `experiments/` with its output in `experiments/results/`.

| Brief item | Experiment | Status |
|---|---|---|
| chunk size | G1 + G2 (200 vs 400 words, equal text budget) | done (draft) |
| retrieval depth | G2 (k = 1, 3, 5, 10, 20) | done (draft) |
| exact vs approximate indexing | G3 (flat vs own IVF, real + simulated 100k/500k) | done |
| context length / generation latency | G4 (3/6/10 passages x 200/400 words) | done (draft) |
| embedding model choice | G6 (MiniLM vs bge-small vs bge-base; LSA as non-neural in G5) | done (draft) |
| model size | G7 (gemma3 1B / 4B / 12B) | done (draft); 12B speed to re-measure alone |

## G1 Chunk size (`experiments/b_retrieval_eval.py --chunks w400`, `g1_chunk_index_stats.json`)

| | 200 words / 40 overlap | 400 words / 60 overlap |
|---|---|---|
| chunks | 4,579 | 2,489 |
| median tokens per chunk | 152 | 303 |
| BM25 index / dense vectors | 4.0 MB / 7.0 MB | 3.3 MB / 3.8 MB |
| auto Hit@5 / MRR (dev, draft) | 0.72 / 0.39 | 0.83 / 0.51 |

At the same k, larger chunks look better, but they hand the LLM about twice as much text (see G2).

## G2 Retrieval depth x chunk size (`g2_depth_chunks.py`)

Evidence coverage (share of evidence items retrieved), router "auto", dev (draft):

| k | 1 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| 200-word chunks | 0.08 (152 tok) | 0.48 (438) | 0.55 (796) | 0.74 (1,582) | 0.79 (3,168) |
| 400-word chunks | 0.29 (255) | 0.57 (800) | 0.71 (1,285) | 0.76 (2,576) | 0.88 (5,011) |

- **Equal text budget:** 10 x 200 words -> 0.74 coverage (1,582 tokens) vs 5 x 400 words -> 0.71
  (1,285 tokens). The apparent advantage of large chunks in G1 is mostly the doubled text.
- **Depth:** coverage gains shrink after k = 10 while the text doubles (diminishing returns).
- Dense alone stays at 0.28 even at k = 20 (period blindness, see the dense investigation).

## G3 Exact vs approximate vector search (`g3_exact_vs_ivf.py`, `src/ttwo/retrieval/ivf.py`)

Own IVF (k-means, nlist = 4·sqrt(N)); recall@10 against exact search; 219 queries; ms per query.
Collections above 4,579 are simulated (real vectors + noise), to show scaling only.

| N | exact | IVF nprobe 4 | IVF nprobe 16 | IVF nprobe 64 | IVF build |
|---|---|---|---|---|---|
| 4,579 (real) | 0.041 ms | 0.78 / 0.017 ms | 0.92 / 0.035 ms | 0.98 / 0.100 ms | 0.1 s |
| 100,000 | 1.5 ms | 0.60 / 0.18 ms | 0.84 / 0.42 ms | 0.96 / 1.07 ms | 9 s |
| 500,000 | 8.7 ms | 0.55 / 0.43 ms | 0.83 / 0.72 ms | 0.96 / 2.8 ms | 52 s |

**Decision: exact (flat) search.** At our size it takes 0.04 ms and loses nothing; IVF only pays off
from about 10^5 vectors. Dense retrieval time (~4 ms) is dominated by encoding the question.

## G5 LSA dimensions (`g5_lsa_dims.py`)

| dims | 50 | 100 | 200 | 400 | 800 |
|---|---|---|---|---|---|
| MRR (dev, draft) | 0.23 | 0.08 | 0.14 | 0.15 | 0.13 |
| explained variance | 0.30 | 0.42 | 0.57 | 0.72 | 0.87 |

No consistent trend with 18 questions (noise). Kept at 200; LSA is only a supporting signal.

## G4 Context length vs latency and quality (`g4_context_latency.py`)

One generation round, gemma3:12b, 19 dev questions (draft), Mac mini. "verified" = every claim passed
the verifier; "numbers" = share of the reference answer's numbers present in the answer.

| setting | median time | prompt tokens | verified | supported claims | numbers |
|---|---|---|---|---|---|
| 200 words x 3 | 10.5 s | 1,051 | 0.39 | 0.72 | 0.76 |
| **200 words x 6** | **12.5 s** | **1,980** | **0.67** | **0.85** | **0.84** |
| 200 words x 10 | 14.0 s | 3,140 | 0.67 | 0.83 | 0.81 |
| 400 words x 3 | 12.2 s | 1,642 | 0.44 | 0.61 | 0.78 |
| 400 words x 5 | 13.7 s | 2,503 | 0.67 | 0.81 | 0.77 |

**Setup error found and fixed:** the first G4 run truncated every passage to 700 characters (half a
200-word chunk, a quarter of a 400-word chunk), so the chunk-size comparison was meaningless and the
model often lacked the evidence (kept as `DRAFT_g4_context_latency_TRUNCATED700.json`). With full
passages, 200 words x 6: verified 0.44 -> 0.67, supported 0.70 -> 0.85.

**Decision:** 200-word chunks, 6 passages for generation (pipeline default). Most time is generation
(~17 tokens/s); prompt size matters less than output length.

## G6 Embedding model (`g6_embeddings.py`)

Same chunks (200 words, no title) and router; dev (draft, 18 answerable questions).

| model | params / dims | vectors | corpus encode | query encode | dense MRR | dense Hit@5 | auto EvidenceCov@10 |
|---|---|---|---|---|---|---|---|
| all-MiniLM-L6-v2 (June baseline) | 22M / 384 | 7.0 MB | 8 s | 2.5 ms | 0.15 | 0.17 | 0.74 |
| **bge-small-en-v1.5** | 33M / 384 | 7.0 MB | 25 s* | 4.3 ms | 0.18 | 0.28 | 0.74 |
| bge-base-en-v1.5 | 109M / 768 | 14.1 MB | 74 s | 6.8 ms | 0.22 | 0.33 | 0.74 |

*measured earlier (cached in this run). Encode times were taken while an Ollama download ran.
Alone, larger models retrieve better; inside the hybrid the dense model makes no measurable difference
(identical coverage; auto MRR 0.44 / 0.39 / 0.34 runs against model size, most likely noise with 18
questions). **Decision: keep bge-small** (bge-base: 2x storage, 9x encode time, no system-level gain).

## G7 LLM size (`g7_llm_size.py`)

Same 6 passages per question for every model (gemma3 family, 4-bit), one round, dev (draft).

| model | memory (ollama ps) | time / answer | tokens/s | verified | supported claims | numbers |
|---|---|---|---|---|---|---|
| gemma3:1b | 0.9 GB | 0.4 s | 16 | 0.28 | 0.50 | 0.31 |
| **gemma3:4b** | **2.3 GB** | **2.2 s** | 18 | **0.67** | **0.86** | 0.73 |
| gemma3:12b | 7.2 GB | 10.0 s | 6 ** | 0.67 | 0.85 | 0.84 |

** 12B ran at 17 tokens/s in G4 when it was the only loaded model; here the smaller models were still in
memory, so this speed is too pessimistic and must be re-measured alone. 1B ignores the citation rule
and computes wrongly (e.g. "2.2 times" for a ~4.7x ratio). None of the models declined the single
not-answerable dev question in one round (abstention relies on the verifier/retry loop).
**Trade-off:** 4B matches 12B on verification at about a third of the memory and a fraction of the
time; 12B reproduces the reference numbers more often (0.84 vs 0.73). **Recommendation (pending test
split + laptop):** gemma3:4b as the laptop default (16 GB, fanless), 12B as the quality option.

## Current configuration and why (to be re-confirmed on the test split and the laptop)

| choice | value | evidence |
|---|---|---|
| chunks | 200 words, 40 overlap | G2 (equal budget), G4 (better verified rate at fewer tokens) |
| retrieval | router "auto" (BM25 + bge-small dense + structured + LSA 0.5) | retrieval eval, dense investigation, G6 |
| depth | 10 candidates for ranking, 6 passages into the LLM | G2, G4 |
| vector index | exact flat | G3 |
| LSA | 200 dims | G5 (no clear effect) |
| LLM | gemma3:4b on the laptop (recommended), 12B as quality option; temperature 0 | G7 |

## Downloads done for G6 / G7 (approved by Anuj, 2026-12-12)

all-MiniLM-L6-v2 (rev 1110a243, ~91 MB, Apache-2.0), bge-base-en-v1.5 (rev a5beb1e3, ~438 MB, MIT) into
models/hf; Ollama gemma3:4b (68ceab7e468a, 3.4 GB) and gemma3:1b (97558784bdc9, 806 MB) into ~/.ollama.
All added to scripts/setup_mac.sh.

## Still to do for G
- re-measure 12B speed with only one model loaded; measure everything on the MacBook Air (fanless,
  sustained load); re-run all G experiments on the TEST split after Anuj checks the questions.

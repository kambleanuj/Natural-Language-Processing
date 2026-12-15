"""Retrieval metrics, written out explicitly so every number can be explained.

Notation: for one query, `ranked` is the retrieved chunk list (best first), `rel` the set of
relevant chunks (chunks that contain a reference evidence quote), and `groups` the evidence
items, each a set of chunks (one quote may span two overlapping chunks).

  Hit@k        1 if any relevant chunk is in the top k, else 0
  Recall@k     |top-k ∩ rel| / |rel|
  MRR          1 / rank of the first relevant chunk (0 if none in the list)   - "how far down
               must I read?"
  nDCG@k       DCG@k / IDCG@k with binary gains:  DCG@k = Σ_{i=1..k} rel_i / log2(i + 1);
               IDCG@k is the DCG of a perfect ranking. Rewards relevant chunks near the top.
  EvidenceCoverage@k   share of evidence ITEMS with at least one of their chunks in the top k.
               This is the multi-hop / contradiction view: an answer that needs a 10-Q quote
               AND a news quote is only possible if BOTH are retrieved (section D/E).
  AllEvidence@k  1 if every evidence item is covered (strict version of the above)

Not-answerable queries have no relevant chunks; they are excluded from these metrics and are
evaluated by the abstention mechanism (section F) instead.
"""
from __future__ import annotations

import math


def hit_at_k(ranked: list[str], rel: set[str], k: int) -> float:
    return float(any(c in rel for c in ranked[:k]))


def recall_at_k(ranked: list[str], rel: set[str], k: int) -> float:
    return len(set(ranked[:k]) & rel) / len(rel) if rel else 0.0


def mrr(ranked: list[str], rel: set[str]) -> float:
    for i, c in enumerate(ranked, 1):
        if c in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], rel: set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, c in enumerate(ranked[:k], 1) if c in rel)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(rel), k) + 1))
    return dcg / ideal if ideal else 0.0


def evidence_coverage_at_k(ranked: list[str], groups: list[set[str]], k: int) -> float:
    if not groups:
        return 0.0
    top = set(ranked[:k])
    return sum(bool(g & top) for g in groups) / len(groups)


def all_evidence_at_k(ranked: list[str], groups: list[set[str]], k: int) -> float:
    return float(bool(groups) and evidence_coverage_at_k(ranked, groups, k) == 1.0)


def query_metrics(ranked: list[str], groups: list[set[str]], ks=(1, 3, 5, 10)) -> dict[str, float]:
    rel = set().union(*groups) if groups else set()
    m = {"MRR": mrr(ranked, rel)}
    for k in ks:
        m[f"Hit@{k}"] = hit_at_k(ranked, rel, k)
        m[f"Recall@{k}"] = recall_at_k(ranked, rel, k)
        m[f"nDCG@{k}"] = ndcg_at_k(ranked, rel, k)
        m[f"EvidenceCoverage@{k}"] = evidence_coverage_at_k(ranked, groups, k)
        m[f"AllEvidence@{k}"] = all_evidence_at_k(ranked, groups, k)
    return m

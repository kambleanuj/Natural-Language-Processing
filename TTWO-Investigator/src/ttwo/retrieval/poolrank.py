"""PoolRank: a learned picker that chooses the writer's passages from a POOL of all retrievers' results.

Why (experiments/evidence_diagnosis.py, bank questions): when no passage with the answer reaches the writer it is
almost never right (0-1 of 45), and most failures are of this kind. But the answer is often in SOME retriever's
top 12-20 (plain BM25 alone beats the router's top 6 on these questions). The prompt only fits ~8 passages
(4,096-token context), so the question is which 8 to send.

How (the maths):
  1. Pool = stage-1 passages  ∪  top-POOL_K of each retriever (auto, hybrid, bm25, dense, structured).
  2. Each candidate chunk c gets a small feature vector x(q, c):
       reciprocal rank 1/r in each retriever's list (0 if absent), how many lists contain it, whether it was in the
       stage-1 prompt, fiscal-period fit (same period / a report that prints the asked period in a column /
       known other period), share of the question's content words in the chunk, number density (tables), doc type.
  3. Logistic regression gives P(chunk prints the answer | x) = sigmoid(w·x + b); the top k by P go to the writer.
Trained on the automatic bank (labels: the chunk prints the gold answer string), never on the 69 evaluation
questions. Logistic regression, like TriGate: few hundred questions, weights are readable, calibrated scores.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

POOL_K = 20
LISTS = ("auto", "hybrid", "bm25", "dense", "structured")
DOC_TYPES = ("10-K", "10-Q", "8-K/EX-99.1", "earnings_release", "investor_presentation", "earnings_presentation",
             "prepared_remarks", "news_article", "8-K")
_STOP = set("""a an the of in on at for to and or by with from as is was were be been what how much many did does do
which when who whom whose that this these those take-two take two interactive ttwo company report reported its it
fiscal year quarter q1 q2 q3 q4 fy ended ending end march june september december 30 31 as""".split())
NAMES = ([f"rr_{n}" for n in LISTS] + ["n_lists", "in_stage1", "period_same", "period_has_column", "period_other",
         "period_unknown", "term_overlap", "num_density"] + [f"doc_{d}" for d in DOC_TYPES])


def as_passage(searcher, cid: str) -> dict:
    """A chunk in the passage format the writer and TriGate use."""
    c = searcher.by_id[cid]
    return {"chunk_id": cid, "title": c["title"], "publisher": c["publisher"], "published": c["published"],
            "doc_type": c.get("doc_type"), "reported_period": c.get("reported_period"), "page": c.get("page"), "text": c["text"]}


def load_for(llm_name: str) -> "PoolRank | None":
    """The picker trained with this LLM's stage-1 passages (models/poolrank/poolrank_<llm>.json), or None if missing."""
    path = Path(f"models/poolrank/poolrank_{llm_name.replace(':', '')}.json")
    return PoolRank.load(path) if path.exists() else None


def words(t: str) -> list[str]:
    return re.findall(r"[a-z][a-z\-]+|\d[\d,.]*", t.lower())


def content_words(q: str) -> set[str]:
    return {w for w in words(q) if w not in _STOP and not re.fullmatch(r"\d{4}", w)}


def pool(searcher, query: str, stage1_ids: list[str]) -> tuple[list[str], dict[str, dict[str, int]]]:
    """Candidate chunk ids and, per list, each candidate's rank (1-based)."""
    ranks = {}
    for n in LISTS:
        ids = [r["chunk_id"] for r in searcher.search(query, n, POOL_K)["results"]]
        ranks[n] = {c: i + 1 for i, c in enumerate(ids)}
    cand = list(dict.fromkeys(list(stage1_ids) + [c for n in LISTS for c in ranks[n]]))
    hidden = getattr(searcher, "hidden", set()) or set()
    return [c for c in cand if c in searcher.by_id and c not in hidden], ranks


def features(searcher, query: str, cand: list[str], ranks: dict, stage1_ids: list[str]) -> np.ndarray:
    from ttwo.gate.signals import asked_period, expected_columns
    from ttwo.train.periodtwin_data import chunk_period
    asked = asked_period(query)
    qw = content_words(query)
    s1 = set(stage1_ids)
    X = []
    for cid in cand:
        c = searcher.by_id[cid]
        rr = [1.0 / ranks[n][cid] if cid in ranks[n] else 0.0 for n in LISTS]
        rep = chunk_period(c)
        same = has_col = other = unknown = 0.0
        if asked is None or rep is None:
            unknown = 1.0
        elif (asked[0], asked[1]) == rep:
            same = 1.0
        elif expected_columns(asked, rep):
            has_col = 1.0
        else:
            other = 1.0
        cw = words(c["text"])
        overlap = len(qw & set(cw)) / len(qw) if qw else 0.0
        dens = sum(w[0].isdigit() for w in cw) / max(1, len(cw))
        X.append(rr + [sum(r > 0 for r in rr), float(cid in s1), same, has_col, other, unknown, overlap, dens]
                 + [float(c.get("doc_type") == d) for d in DOC_TYPES])
    return np.array(X, dtype=float)


class PoolRank:
    def __init__(self, w: np.ndarray, b: float, mu: np.ndarray, sd: np.ndarray, meta: dict | None = None):
        self.w, self.b, self.mu, self.sd, self.meta = w, b, mu, sd, meta or {}

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, C: float = 1.0, meta: dict | None = None) -> "PoolRank":
        from sklearn.linear_model import LogisticRegression
        mu, sd = X.mean(0), X.std(0) + 1e-9
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit((X - mu) / sd, y)
        return cls(m.coef_[0], float(m.intercept_[0]), mu, sd, meta)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(((X - self.mu) / self.sd) @ self.w + self.b)))

    def select(self, searcher, query: str, stage1_ids: list[str], k: int = 8) -> tuple[list[str], np.ndarray]:
        cand, ranks = pool(searcher, query, stage1_ids)
        if not cand:
            return [], np.array([])
        p = self.predict(features(searcher, query, cand, ranks, stage1_ids))
        order = np.argsort(-p)[:k]
        return [cand[i] for i in order], p[order]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"names": NAMES, "w": self.w.tolist(), "b": self.b, "mu": self.mu.tolist(),
                                    "sd": self.sd.tolist(), "meta": self.meta}, indent=1))

    @classmethod
    def load(cls, path: Path) -> "PoolRank":
        d = json.loads(Path(path).read_text())
        assert d["names"] == NAMES, "feature list changed since this model was trained"
        return cls(np.array(d["w"]), d["b"], np.array(d["mu"]), np.array(d["sd"]), d.get("meta"))

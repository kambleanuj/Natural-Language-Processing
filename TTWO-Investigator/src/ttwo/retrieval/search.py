"""Search over a frozen snapshot with selectable strategies (the examiner can compare them).

Strategies: bm25 | dense | lsa | structured | hybrid (all four, equal weights) | auto (router).
Usage:
  python -m ttwo.retrieval.search "What were net bookings in Q2 FY2027?" --strategy auto
  python -m ttwo.retrieval.search "..." --compare          # all strategies side by side
Indexes are built on first use and cached in data/indexes/<snapshot>/ (BM25 as JSON).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

from ttwo.ingest import entities as E
from ttwo.retrieval import router, temporal
from ttwo.retrieval.bm25 import BM25Index
from ttwo.retrieval.lsa import LSAIndex
from ttwo.retrieval.structured import StructuredIndex

DEFAULT_SNAPSHOT = "snap_2026-12-11b"
DERIVED = Path("data/processed/clean_v3")          # entities/relations built from the same docs
CHUNKS = "chunks_w200_o40.jsonl"
STRATEGIES = ("bm25", "dense", "lsa", "structured", "hybrid", "auto")
POOL = 50                                           # candidates per retriever before fusion
MIN_AFTER_FILTER = 3
# "Newest source wins" (2026-12-14, docs/Recency_fix_results.md): for questions that name no period, a
# recency ranking of the top RECENCY_POOL fused candidates (newest first) is fused with the relevance
# ranking by weighted RRF. Relevance still decides WHICH passages compete; recency only reorders among
# them, so an old but relevant passage stays reachable. Weight chosen on the dev split only.
RECENCY_POOL = 20
RECENCY_WEIGHT = 0.25                               # dev sweep 0/0.25/0.5/1: 0.25 best MRR (2 up, 0 down)


def recency_fuse(fused: list[tuple[str, float]], published: dict[str, str], weight: float,
                 pool_size: int = RECENCY_POOL) -> list[tuple[str, float]]:
    """Weighted RRF of the relevance order of the top `pool_size` candidates and the same candidates
    newest first; everything below the pool keeps its place after them."""
    pool = [cid for cid, _ in fused[:pool_size]]
    newest = sorted(pool, key=lambda c: published.get(c) or "", reverse=True)
    return router.rrf({"relevance": pool, "recency": newest}, {"relevance": 1.0, "recency": weight}) + fused[pool_size:]


class Searcher:
    def __init__(self, snapshot: str = DEFAULT_SNAPSHOT, chunk_file: str = CHUNKS, lsa_dims: int = 200,
                 use_dense: bool = True, dense_model: str = "bge-small"):
        snap = Path("data/snapshots") / snapshot
        self.snapshot_id = json.loads((snap / "manifest.json").read_text())["snapshot_id"]
        self.chunks = [json.loads(l) for l in (snap / "processed" / chunk_file).read_text(encoding="utf-8").splitlines()]
        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        self.recency_weight = RECENCY_WEIGHT
        cache = Path("data/indexes") / snapshot
        cache.mkdir(parents=True, exist_ok=True)
        bm_path = cache / f"bm25_{chunk_file.replace('.jsonl', '')}.json"
        t0 = time.perf_counter()
        if bm_path.exists():
            self.bm25 = BM25Index.load(bm_path)
        else:
            self.bm25 = BM25Index()
            for c in self.chunks:
                self.bm25.add(c["chunk_id"], c["title"] + "\n" + c["text"])
            self.bm25.save(bm_path)
        self.lsa = LSAIndex(dims=lsa_dims).fit([c["chunk_id"] for c in self.chunks],
                                               [c["title"] + "\n" + c["text"] for c in self.chunks])
        self.dense = None
        self.dense_note = ""
        if use_dense:
            try:
                from ttwo.retrieval.dense import MODELS, QUERY_PREFIX, DenseIndex, model_dir
                meta = False
                if dense_model.startswith("periodtwin_") or dense_model == "bge-small+prefix":
                    # PeriodTwin (models/periodtwin_<tag>, trained by ttwo.train.periodtwin_train) or the
                    # frozen model with the same metadata prefix (training-free arm A1)
                    from ttwo.train.periodtwin_data import meta_prefix
                    if dense_model == "bge-small+prefix":
                        mdir, rev, prefix, meta = model_dir("bge-small"), MODELS["bge-small"][1], QUERY_PREFIX, True
                    else:
                        mdir = Path("models") / dense_model
                        cfg = json.loads((mdir / "periodtwin_config.json").read_text())
                        rev, prefix, meta = cfg["tag"], QUERY_PREFIX, cfg["prefix"]
                    texts = [(meta_prefix(c) if meta else "") + c["text"] for c in self.chunks]
                else:
                    _, rev, prefix, _ = MODELS[dense_model]
                    mdir = model_dir(dense_model)
                    # Chunk text WITHOUT the document title: every chunk of a document shares the title
                    # ("8-K 2026-11-09 (ex-99.1)"), which pulled its chunks together in vector space.
                    # Dev-set check (18 queries, 2026-12-11): dense MRR 0.106 with titles -> 0.184 without.
                    texts = [c["text"] for c in self.chunks]
                self.dense = DenseIndex(mdir, query_prefix=prefix)
                self.dense_model = dense_model
                tag = "meta" if meta else "notitle"
                self.dense_encode_seconds = self.dense.load_or_build(
                    [c["chunk_id"] for c in self.chunks], texts,
                    cache / f"dense_{dense_model.replace('+', '_')}_{rev[:8]}_{tag}_{chunk_file.replace('.jsonl', '')}.npy")
            except (ImportError, FileNotFoundError) as e:      # demo still works without the model
                self.dense_note = f"dense retriever unavailable: {e}"
        self.structured = StructuredIndex.build(self.chunks, DERIVED / "entities.jsonl", DERIVED / "relations.jsonl")
        self.matcher = E.GazetteerMatcher(E.load_gazetteer())
        self.build_seconds = time.perf_counter() - t0
        self.hidden: set[str] = set()   # chunks no retriever may return (TriGate bank: "answer removed" questions)
        self.expand = True          # query expansion (switchable for the ablation in section G)

    # ------------------------------------------------------------------ helpers
    def _allowed(self, t: temporal.TimeConstraint) -> set[str] | None:
        if not (t.quarter or t.fiscal_year or t.start or t.end):
            return None
        return {c["chunk_id"] for c in self.chunks if temporal.chunk_matches(c, t)}

    def _run(self, name: str, query: str, p: router.Plan, allowed: set[str] | None) -> list[str]:
        ids = self._run_raw(name, query, p, allowed)
        return [c for c in ids if c not in self.hidden] if self.hidden else ids

    def _run_raw(self, name: str, query: str, p: router.Plan, allowed: set[str] | None) -> list[str]:
        q = p.expanded_query if self.expand else query
        if name == "bm25":
            return [c for c, _ in self.bm25.search(q, POOL, allowed)]
        if name == "lsa":
            return [c for c, _ in self.lsa.search(q, POOL, allowed)]
        if name == "dense":
            # the encoder handles "Q2 FY2027" vs "second quarter" itself: raw query, no expansion
            return [c for c, _ in self.dense.search(query, POOL, allowed)] if self.dense else []
        return [c for c, _ in self.structured.search(p.entities, p.metrics, p.period_text, p.want_relation, POOL,
                                                     allowed, p.role)]

    # ------------------------------------------------------------------ main entry
    def search(self, query: str, strategy: str = "auto", k: int = 10) -> dict:
        t0 = time.perf_counter()
        p = router.plan(query, self.matcher)
        if strategy != "auto":
            p.expanded_query = query        # plain strategies get the raw query (fair comparison)
        if strategy in ("bm25", "dense", "lsa", "structured"):
            weights, allowed, notes = {strategy: 1.0}, None, []
        elif strategy == "hybrid":
            weights, allowed, notes = {"bm25": 1.0, "dense": 1.0, "lsa": 1.0, "structured": 1.0}, None, []
        else:
            weights, notes = dict(p.weights), list(p.reasons)
            allowed = self._allowed(p.time)
            if allowed is not None and len(allowed) < MIN_AFTER_FILTER:
                notes.append(f"time filter left only {len(allowed)} chunks -> filter dropped (soft)")
                allowed = None
        if self.dense is None and weights.get("dense"):
            weights["dense"] = 0.0
            notes.append(self.dense_note or "dense retriever not loaded")
        rankings = {n: self._run(n, query, p, allowed) for n, w in weights.items() if w > 0}
        if allowed is not None and sum(len(v) for v in rankings.values()) == 0:
            notes.append("no results inside the time window -> searched without it")
            allowed = None
            rankings = {n: self._run(n, query, p, None) for n, w in weights.items() if w > 0}
        fused = router.rrf(rankings, weights)
        w_rec = self.recency_weight if os.environ.get("TTWO_NO_RECENCY") != "1" else 0.0
        if strategy == "auto" and w_rec > 0 and p.time.empty() and len(fused) > 1:
            fused = recency_fuse(fused, {c: self.by_id[c]["published"] for c, _ in fused[:RECENCY_POOL]}, w_rec)
            notes.append(f"no period in the question -> newer documents favoured (recency weight {w_rec})")
        if strategy == "auto" and (p.time.latest or p.time.timeline):
            # keep relevance first, then order the top results by date (newest first for
            # "latest", oldest first for a timeline)
            top = fused[:k]
            top.sort(key=lambda x: self.by_id[x[0]]["published"], reverse=p.time.latest)
            fused = top + fused[k:]
        results = []
        for rank, (cid, score) in enumerate(fused[:k], 1):
            c = self.by_id[cid]
            results.append({"rank": rank, "chunk_id": cid, "score": round(score, 5),
                            "from": {n: ids.index(cid) + 1 for n, ids in rankings.items() if cid in ids},
                            "title": c["title"], "publisher": c["publisher"], "published": c["published"],
                            "doc_type": c.get("doc_type"), "reported_period": c.get("reported_period"),
                            "page": c.get("page"), "text": c["text"]})
        return {"query": query, "strategy": strategy, "snapshot_id": self.snapshot_id,
                "weights": weights, "reasons": notes, "features": p.features,
                "entities": sorted(p.entities), "metrics": sorted(p.metrics),
                "time_filter_chunks": None if allowed is None else len(allowed),
                "latency_ms": round(1000 * (time.perf_counter() - t0), 1), "results": results}


def _print(res: dict, width: int = 160) -> None:
    print(f"\n=== {res['strategy']}  ({res['latency_ms']} ms)  weights={res['weights']}")
    for r in res["reasons"]:
        print("   ·", r)
    for r in res["results"]:
        snippet = " ".join(r["text"].split())[:width]
        print(f" {r['rank']:>2}. [{r['published']} | {r['publisher'][:22]} | {r['doc_type']} {r['reported_period'] or ''}"
              f" p{r['page']}] {r['from']}\n     {snippet}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Search the frozen snapshot")
    ap.add_argument("query")
    ap.add_argument("--strategy", choices=STRATEGIES, default="auto")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("-k", type=int, default=5)
    a = ap.parse_args(argv)
    s = Searcher()
    print(f"indexes ready in {s.build_seconds:.1f}s (snapshot {s.snapshot_id}, {len(s.chunks)} chunks)")
    for strat in (STRATEGIES if a.compare else [a.strategy]):
        _print(s.search(a.query, strat, a.k))
    return 0


if __name__ == "__main__":
    sys.exit(main())

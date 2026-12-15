"""Section G3: exact (flat) vs approximate (IVF) dense search - recall@10 vs latency vs build time.

Real collection: 4,579 chunk vectors (bge-small, 384-d). Larger collections are SIMULATED by
taking real vectors, adding Gaussian noise (sigma 0.05 per dimension) and re-normalising, so the
structure resembles real embeddings; this shows how the trade-off scales, not real recall on real
documents. Queries: the dev evaluation questions + 200 synthetic intent questions (only their text
is used; no relevance labels, so no test information is involved). Recall@10 = overlap with the
exact top-10. Timings on the Mac mini; median per query.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from ttwo.nlu.intent_data import generate
from ttwo.retrieval.dense import DenseIndex
from ttwo.retrieval.ivf import IVFIndex, exact_search

SEED, K = 0, 10


def main() -> int:
    rng = np.random.default_rng(SEED)
    base = np.load("data/indexes/snap_2026-12-11b/dense_bge-small_5c38ec7c_notitle_chunks_w200_o40.npy").astype(np.float32)
    qs = [json.loads(l)["query"] for l in Path("eval/drafts/queries_draft.jsonl").read_text().splitlines() if json.loads(l)["split"] == "dev"]
    qs += [r["text"] for r in generate(30, seed=7)][:200]
    enc = DenseIndex(device="cpu")
    Q = enc.encode(qs, query=True)
    out = {"n_queries": len(qs), "dims": int(base.shape[1]), "collections": {}}
    for n in (len(base), 100_000, 500_000):
        if n == len(base):
            X = base
        else:
            X = base[rng.integers(0, len(base), n)] + rng.normal(0, 0.05, (n, base.shape[1])).astype(np.float32)
            X /= np.linalg.norm(X, axis=1, keepdims=True)
        t0 = time.perf_counter()
        truth = [exact_search(X, q, K) for q in Q]
        exact_ms = (time.perf_counter() - t0) / len(Q) * 1000
        res = {"exact": {"recall@10": 1.0, "ms_per_query": round(exact_ms, 3), "build_s": 0.0}}
        nlist = int(4 * np.sqrt(n))
        t0 = time.perf_counter()
        ivf = IVFIndex(nlist, SEED).fit(X)
        build = time.perf_counter() - t0
        for nprobe in (1, 4, 16, 64):
            if nprobe > nlist:
                continue
            t0 = time.perf_counter()
            got = [ivf.search(q, K, nprobe) for q in Q]
            ms = (time.perf_counter() - t0) / len(Q) * 1000
            rec = float(np.mean([len(set(g) & set(t)) / K for g, t in zip(got, truth)]))
            res[f"ivf nlist={nlist} nprobe={nprobe}"] = {"recall@10": round(rec, 3), "ms_per_query": round(ms, 3), "build_s": round(build, 1)}
        out["collections"][str(n)] = res
        print(f"\nN={n:,} vectors ({X.nbytes / 1e6:.0f} MB)")
        for name, r in res.items():
            print(f"  {name:<28} recall@10 {r['recall@10']:.3f}  {r['ms_per_query']:8.3f} ms/query  build {r['build_s']} s")
    Path("experiments/results/g3_exact_vs_ivf.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

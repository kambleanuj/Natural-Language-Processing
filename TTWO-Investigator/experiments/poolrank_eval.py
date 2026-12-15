"""PoolRank step 1: does a learned picker put the answer passage into the writer's 8 passages more often?

Data: bank questions with a gold answer whose evidence is NOT hidden (xbrl, qa, fact); never the 69 evaluation
questions. Label of a candidate: it prints the gold answer string (trigate_collect.hidden_chunks; approximate).
Out-of-fold: 5-fold GroupKFold by the bank's "group" (same XBRL concept / same source document stay together), so
every question is scored by a model that never saw its group. Stage-1 passages come from the stored 12B bank run
(the 4B run is reported too); they are part of the pool.

Compared, all at 8 passages (the prompt limit):
  stage1      the stored stage-1 prompt (6 passages; what the writer saw first)
  fixed2      the stored stage-2 prompt (fixed targeted second search)
  bm25_8      plain BM25 top 8
  rrf_pool    unlearned: reciprocal-rank fusion of all five lists + stage-1 (ablation: is learning needed?)
  poolrank    learned picker (out-of-fold)
Metric: share of questions whose 8 passages contain >= 1 gold passage (+ bootstrap 95% CI of poolrank - fixed2).
Also trains the final model on all bank questions -> models/poolrank/poolrank_<tag>.json
Usage: python experiments/poolrank_eval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from trigate_collect import hidden_chunks  # noqa: E402
from ttwo.retrieval.poolrank import LISTS, NAMES, PoolRank, features, pool  # noqa: E402
from ttwo.retrieval.search import Searcher  # noqa: E402

BANK = Path("data/train/trigate")
K, SEED, FOLDS = 8, 0, 5


def main() -> int:
    from sklearn.model_selection import GroupKFold
    s = Searcher()
    bank = [b for b in map(json.loads, (BANK / "bank.jsonl").read_text().splitlines()) if b.get("gold") and not b.get("removed")]
    out = {"label": "bank (automatic labels), NOT the evaluation questions", "k": K, "folds": FOLDS, "features": NAMES}
    for tag in ("gemma312b", "gemma34b"):
        runs = {r["id"]: r for r in map(json.loads, (BANK / f"runs_bank_{tag}.jsonl").read_text().splitlines())}
        items = [b for b in bank if b["id"] in runs]
        data = []
        for it in items:
            st = runs[it["id"]]["stages"]
            s1 = st[0]["passages"]
            cand, ranks = pool(s, it["query"], s1)
            gold = hidden_chunks(s, it)
            X = features(s, it["query"], cand, ranks, s1)
            y = np.array([c in gold for c in cand], dtype=int)
            rrf = {c: sum(1.0 / (60 + ranks[n][c]) for n in LISTS if c in ranks[n]) + (1.0 / 61 if c in s1 else 0) for c in cand}
            data.append({"id": it["id"], "group": it["group"], "stratum": it["stratum"], "cand": cand, "X": X, "y": y,
                         "gold": gold, "s1": s1, "s2": st[1]["passages"], "bm25": [c for c, r in sorted(ranks["bm25"].items(), key=lambda x: x[1])][:K],
                         "rrf": sorted(cand, key=lambda c: -rrf[c])[:K]})
        groups = [d["group"] for d in data]
        oof = [None] * len(data)
        for tr, te in GroupKFold(n_splits=FOLDS).split(data, groups=groups):
            m = PoolRank.fit(np.vstack([data[i]["X"] for i in tr]), np.concatenate([data[i]["y"] for i in tr]))
            for i in te:
                p = m.predict(data[i]["X"])
                oof[i] = [data[i]["cand"][j] for j in np.argsort(-p)[:K]]
        hit = lambda ids, d: bool(set(ids) & d["gold"])
        rows = [{"id": d["id"], "stratum": d["stratum"], "has_gold_in_corpus": bool(d["gold"]),
                 "stage1": hit(d["s1"], d), "fixed2": hit(d["s2"], d), "bm25_8": hit(d["bm25"], d),
                 "rrf_pool": hit(d["rrf"], d), "poolrank": hit(oof[i], d), "in_pool": bool(set(d["cand"]) & d["gold"]),
                 "poolrank_ids": oof[i]} for i, d in enumerate(data)]
        n = len(rows)
        rng = np.random.default_rng(SEED)
        diff = np.array([r["poolrank"] - r["fixed2"] for r in rows], dtype=float)
        bs = [diff[rng.integers(0, n, n)].mean() for _ in range(10000)]
        res = {"questions": n, **{k: round(sum(r[k] for r in rows) / n, 3) for k in ("stage1", "fixed2", "bm25_8", "rrf_pool", "poolrank", "in_pool")},
               "poolrank_minus_fixed2": round(float(diff.mean()), 3),
               "poolrank_minus_fixed2_ci95": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
               "by_stratum": {st: {"n": sum(r["stratum"] == st for r in rows),
                                   **{k: sum(r[k] for r in rows if r["stratum"] == st) for k in ("fixed2", "rrf_pool", "poolrank", "in_pool")}}
                              for st in sorted({r["stratum"] for r in rows})}}
        final = PoolRank.fit(np.vstack([d["X"] for d in data]), np.concatenate([d["y"] for d in data]),
                             meta={"trained_on": f"bank questions with visible gold ({n}), stage-1 from runs_bank_{tag}", "label": "chunk prints gold string"})
        final.save(Path(f"models/poolrank/poolrank_{tag}.json"))
        res["weights_standardised"] = {nm: round(float(w), 3) for nm, w in zip(NAMES, final.w)}
        out[tag] = res
        Path(f"data/train/agent/poolrank_oof_{tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    Path("experiments/results/poolrank_eval.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({t: {k: v for k, v in out[t].items() if k != "weights_standardised"} for t in ("gemma312b", "gemma34b")}, indent=1))
    print(json.dumps(out["gemma312b"]["weights_standardised"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

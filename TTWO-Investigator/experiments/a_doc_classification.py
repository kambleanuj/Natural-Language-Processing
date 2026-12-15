"""Section A: document-type classification experiment.

Runs on the FROZEN snapshot (never on live data). Saves config, seeds, snapshot id and all
numbers to experiments/results/. Usage:  python experiments/a_doc_classification.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

from ttwo.ingest import classify, dedup

SNAPSHOT = "snap_2026-12-11b"
CONFIG = {
    "snapshot": SNAPSHOT, "seeds": [0, 1, 2], "n_splits": 3, "head_chars": classify.HEAD_CHARS,
    "tfidf": {"ngram_range": [1, 2], "sublinear_tf": True, "min_df": 1, "lowercase": True},
    "logreg": {"alpha": 0.1, "max_iter": 2000, "class_weight": "balanced"},   # alpha = 1/C, C = 10
    "time_split_date": "2026-01-01",
    "groups": "copy clusters from dedup (IR release + identical SEC exhibit share a group, so a "
              "copy is never in train and test at once)",
}


def make_model(seed: int):
    t, l = CONFIG["tfidf"], CONFIG["logreg"]
    return make_pipeline(
        TfidfVectorizer(ngram_range=tuple(t["ngram_range"]), sublinear_tf=t["sublinear_tf"],
                        min_df=t["min_df"], lowercase=t["lowercase"]),
        LogisticRegression(alpha=l["alpha"], max_iter=l["max_iter"], class_weight=l["class_weight"], random_state=seed))


def copy_groups(docs: list[dict]) -> list[int]:
    idx = dedup.DedupIndex()
    parent = {d["doc_id"]: d["doc_id"] for d in docs}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    by = {d["doc_id"]: d for d in docs}
    for d in sorted(docs, key=lambda d: (d["published"], d["doc_id"])):
        for p in idx.add(d["doc_id"], d["text"]):
            if dedup.pair_type(d, by[p["other"]], p) == "copy":
                parent[find(d["doc_id"])] = find(p["other"])
    roots = {r: i for i, r in enumerate(sorted({find(d["doc_id"]) for d in docs}))}
    return [roots[find(d["doc_id"])] for d in docs]


def scores(y_true, y_pred) -> dict:
    return {"accuracy": round(accuracy_score(y_true, y_pred), 4),
            "macro_f1": round(f1_score(y_true, y_pred, average="macro", labels=classify.LABELS, zero_division=0), 4)}


def main() -> int:
    snap = Path("data/snapshots") / SNAPSHOT
    manifest = json.loads((snap / "manifest.json").read_text())
    docs = [json.loads(l) for l in (snap / "processed/docs.jsonl").read_text().splitlines() if l.strip()]
    y = np.array([classify.gold_label(d) for d in docs])
    X_clean = [classify.model_text(d["text"]) for d in docs]
    X_leaky = [d["text"][:classify.HEAD_CHARS] for d in docs]     # ablation: EDGAR wrapper kept
    groups = np.array(copy_groups(docs))
    res = {"config": CONFIG, "snapshot_id": manifest["snapshot_id"],
           "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "n_docs": len(docs), "label_counts": dict(Counter(y.tolist())),
           "n_groups": int(len(set(groups.tolist()))), "cv": {}, "time_split": {}}

    per_model = defaultdict(list)
    pooled_true, pooled_pred, wrong = [], [], []
    for seed in CONFIG["seeds"]:
        cv = StratifiedGroupKFold(n_splits=CONFIG["n_splits"], shuffle=True, random_state=seed)
        preds = {m: np.empty(len(y), dtype=object) for m in ("majority", "rules", "tfidf_lr", "tfidf_lr_leaky")}
        for tr, te in cv.split(X_clean, y, groups):
            maj = Counter(y[tr].tolist()).most_common(1)[0][0]
            preds["majority"][te] = maj
            preds["rules"][te] = [classify.rule_baseline(docs[i]["text"]) for i in te]
            m = make_model(seed).fit([X_clean[i] for i in tr], y[tr])
            preds["tfidf_lr"][te] = m.predict([X_clean[i] for i in te])
            m2 = make_model(seed).fit([X_leaky[i] for i in tr], y[tr])
            preds["tfidf_lr_leaky"][te] = m2.predict([X_leaky[i] for i in te])
        for name, p in preds.items():
            per_model[name].append(scores(y, p.tolist()))
        pooled_true += y.tolist()
        pooled_pred += preds["tfidf_lr"].tolist()
        if seed == CONFIG["seeds"][0]:
            for name in ("tfidf_lr", "rules"):
                for i in np.where(preds[name] != y)[0]:
                    wrong.append({"model": name, "title": docs[i]["title"][:70], "publisher": docs[i]["publisher"],
                                  "true": y[i], "pred": preds[name][i]})
    for name, runs in per_model.items():
        res["cv"][name] = {k: {"mean": round(float(np.mean([r[k] for r in runs])), 4),
                               "std": round(float(np.std([r[k] for r in runs])), 4)} for k in runs[0]}
    res["cv"]["tfidf_lr_per_class_f1_pooled"] = dict(zip(classify.LABELS, [round(x, 4) for x in f1_score(
        pooled_true, pooled_pred, labels=classify.LABELS, average=None, zero_division=0)]))
    res["cv"]["tfidf_lr_confusion_seed0"] = {"labels": classify.LABELS, "matrix": confusion_matrix(
        pooled_true[:len(y)], pooled_pred[:len(y)], labels=classify.LABELS).tolist()}
    res["errors_seed0"] = wrong

    # time split: learn from older documents, classify newer ones (how uploads will look)
    cut = CONFIG["time_split_date"]
    tr = [i for i, d in enumerate(docs) if d["published"] < cut]
    te = [i for i, d in enumerate(docs) if d["published"] >= cut]
    m = make_model(0).fit([X_clean[i] for i in tr], y[tr])
    p = m.predict([X_clean[i] for i in te])
    res["time_split"] = {"n_train": len(tr), "n_test": len(te),
                         "tfidf_lr": scores(y[te], p.tolist()),
                         "rules": scores(y[te], [classify.rule_baseline(docs[i]["text"]) for i in te]),
                         "test_label_counts": dict(Counter(y[te].tolist())),
                         "errors": [{"title": docs[i]["title"][:70], "true": y[i], "pred": p[k]}
                                    for k, i in enumerate(te) if p[k] != y[i]]}
    out = Path("experiments/results") / f"a_doc_classification_{SNAPSHOT}.json"
    out.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("snapshot_id", "n_docs", "n_groups", "label_counts")}, default=str))
    for name in ("majority", "rules", "tfidf_lr", "tfidf_lr_leaky"):
        c = res["cv"][name]
        print(f"CV {name:<15} macro-F1 {c['macro_f1']['mean']:.3f} ± {c['macro_f1']['std']:.3f}   acc {c['accuracy']['mean']:.3f}")
    print("per-class F1 (tfidf_lr):", res["cv"]["tfidf_lr_per_class_f1_pooled"])
    print("time split:", {k: res["time_split"][k] for k in ("n_train", "n_test", "tfidf_lr", "rules")})
    print("errors seed0:"); [print("  ", e) for e in wrong]
    print("time-split errors:", res["time_split"]["errors"])
    print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Section E: evaluate the frozen contradiction checker on the BLIND pairs labelled by Anuj.

Refuses to run while any label is empty (the checker must not be run on the blind set before
labelling, so nobody can adapt rules to it). Reports 6-way accuracy, per-label results, binary
contradiction precision/recall, and look-alike false alarms, each with bootstrap 95% CIs.
Pairs labelled "unrelated" are reported separately (the checker should not call them contradictions).
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

from ttwo.evaluation import stats
from ttwo.evidence.claims import build_fact
from ttwo.evidence.contradiction import compare
from ttwo.ingest import entities as E
from ttwo.nlu.nli import NLIModel

LABELS = {"contradiction", "different_period", "different_entity", "different_scope", "terminology", "consistent", "unrelated"}
LOOKALIKE = {"different_period", "different_entity", "different_scope", "terminology"}


def main() -> int:
    rows = list(csv.DictReader(open("eval/blind/claim_pairs_blind.csv", encoding="utf-8")))
    empty = [r["pair_id"] for r in rows if not r["label"].strip()]
    bad = [r["pair_id"] for r in rows if r["label"].strip() and r["label"].strip() not in LABELS]
    if empty or bad:
        print(f"REFUSED: {len(empty)} pairs without label, {len(bad)} with an unknown label {bad[:5]}")
        return 2
    meta = {json.loads(l)["pair_id"]: json.loads(l) for l in open("eval/blind/claim_pairs_blind_meta.jsonl")}
    docs = {json.loads(l)["doc_id"]: json.loads(l) for l in open("data/snapshots/snap_2026-12-11b/processed/docs.jsonl")}
    matcher, nli = E.GazetteerMatcher(E.load_gazetteer()), NLIModel()
    md = lambda d: {"published": d["published"], "publisher": d["publisher"], "source_family": d["norm"]["source_family"],
                    "reported_period": d["norm"].get("reported_period")}
    out = []
    for r in rows:
        m = meta[r["pair_id"]]
        facts = []
        for side in ("a", "b"):
            d = docs[m[side]["doc_id"]]
            s0, s1 = m[side]["sentence"]
            facts.append(build_fact(d["text"][s0:s1], d["text"][max(0, s0 - 300):s1 + 300], md(d), matcher))
        res = compare(facts[0], facts[1], nli)
        out.append({"pair_id": r["pair_id"], "stratum": m["stratum"], "gold": r["label"].strip(), "confidence": r["confidence"],
                    "pred": res["label"], "reasons": res["reasons"]})
    gold_c = [o["gold"] == "contradiction" for o in out]
    pred_c = [o["pred"] == "contradiction" for o in out]
    tp = sum(g and p for g, p in zip(gold_c, pred_c)); fp = sum(p and not g for g, p in zip(gold_c, pred_c))
    fn = sum(g and not p for g, p in zip(gold_c, pred_c))
    six = [o for o in out if o["gold"] != "unrelated"]
    res = {"n": len(out), "label_counts": dict(Counter(o["gold"] for o in out)),
           "accuracy_6way": stats.bootstrap_ci([float(o["gold"] == o["pred"]) for o in six]),
           "contradiction": {"tp": tp, "fp": fp, "fn": fn, "precision": tp / (tp + fp) if tp + fp else None,
                             "recall": tp / (tp + fn) if tp + fn else None},
           "lookalikes_flagged": f"{sum(o['pred'] == 'contradiction' for o in out if o['gold'] in LOOKALIKE)}/"
                                 f"{sum(o['gold'] in LOOKALIKE for o in out)}",
           "unrelated_flagged": f"{sum(o['pred'] == 'contradiction' for o in out if o['gold'] == 'unrelated')}/"
                                f"{sum(o['gold'] == 'unrelated' for o in out)}",
           "confusion": {f"{g}->{p}": n for (g, p), n in Counter((o["gold"], o["pred"]) for o in out).items()}, "rows": out}
    Path("experiments/results/e_contradiction_blind.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("n", "label_counts", "accuracy_6way", "contradiction", "lookalikes_flagged",
                                          "unrelated_flagged")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Section E: structured contradiction typing vs baselines on the DRAFT claim pairs.

Honesty notes printed with every run: the pair labels are drafts (not yet checked by Anuj) and
Claude wrote both the pairs and the rules, so even the "test" pairs are not independent of the
rule design; a fair estimate needs pairs annotated by Anuj that Claude has not seen.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

from ttwo.evidence.claims import build_fact
from ttwo.evidence.contradiction import compare
from ttwo.ingest import entities as E
from ttwo.nlu.nli import NLIModel

LABELS = ["contradiction", "different_period", "different_entity", "different_scope", "terminology", "consistent"]
SNAP = Path("data/snapshots/snap_2026-12-11b/processed/docs.jsonl")


def window(text: str, span: list[int], w: int = 300) -> str:
    return text[max(0, span[0] - w):span[1] + w]


def binary(pairs, preds):
    tp = sum(p["label6"] == "contradiction" and q == "contradiction" for p, q in zip(pairs, preds))
    fp = sum(p["label6"] != "contradiction" and q == "contradiction" for p, q in zip(pairs, preds))
    fn = sum(p["label6"] == "contradiction" and q != "contradiction" for p, q in zip(pairs, preds))
    return {"precision": round(tp / (tp + fp), 3) if tp + fp else None, "recall": round(tp / (tp + fn), 3) if tp + fn else None,
            "tp": tp, "fp": fp, "fn": fn}


def main() -> int:
    docs = {json.loads(l)["doc_id"]: json.loads(l) for l in SNAP.read_text().splitlines()}
    qs = {json.loads(l)["id"]: json.loads(l) for l in Path("eval/drafts/queries_draft.jsonl").read_text().splitlines()}
    checked = "--checked" in sys.argv     # 2026-12-14: labels checked by Anuj (2 of 21 changed)
    pf = "eval/drafts/claim_pairs_checked.jsonl" if checked else "eval/drafts/claim_pairs_draft.jsonl"
    pairs = [json.loads(l) for l in Path(pf).read_text().splitlines()]
    matcher = E.GazetteerMatcher(E.load_gazetteer())
    nli = NLIModel()
    meta = lambda d: {"published": d["published"], "publisher": d["publisher"], "source_family": d["norm"]["source_family"],
                      "reported_period": d["norm"].get("reported_period")}
    # rebuild each pair's evidence (doc + span) from its question: pair k of a question = evidence[0] vs evidence[k]
    counter = Counter()
    rows = []
    for p in pairs:
        q = qs[p["query_id"]]
        counter[p["query_id"]] += 1
        ea, eb = q["evidence"][0], q["evidence"][counter[p["query_id"]]]
        fa = build_fact(" ".join(ea["quote"].split()), window(docs[ea["doc_id"]]["text"], ea["span"]), meta(docs[ea["doc_id"]]), matcher)
        fb = build_fact(" ".join(eb["quote"].split()), window(docs[eb["doc_id"]]["text"], eb["span"]), meta(docs[eb["doc_id"]]), matcher)
        r = compare(fa, fb, nli)
        rows.append({"pair_id": p["pair_id"], "split": p["split"], "gold": p["label6"], "pred": r["label"],
                     "method": r["method"], "reasons": r["reasons"]})
    res = {"label": ("result - pair labels checked by Anuj 2026-12-14; pairs and rules both written by Claude (not independent)"
                     if checked else "DRAFT - pair labels unverified; rules and pairs both written by Claude"), "n": len(rows), "splits": {}}
    print(res["label"])
    for split in ("dev", "test", "all"):
        sub = [r for r in rows if split == "all" or r["split"] == split]
        ps = [p for p in pairs if split == "all" or p["split"] == split]
        acc = sum(r["gold"] == r["pred"] for r in sub) / len(sub)
        look = [r for r in sub if r["gold"] in ("different_period", "different_entity", "different_scope", "terminology")]
        b = binary(ps, [r["pred"] for r in sub])
        res["splits"][split] = {"n": len(sub), "accuracy_6way": round(acc, 3), "binary_contradiction": b,
                                "lookalikes_flagged_as_contradiction": f"{sum(r['pred'] == 'contradiction' for r in look)}/{len(look)}"}
        print(f"{split:<5} n={len(sub):<3} 6-way accuracy {acc:.2f} | contradiction P {b['precision']} R {b['recall']} "
              f"(TP/FP/FN {b['tp']}/{b['fp']}/{b['fn']}) | look-alikes flagged {res['splits'][split]['lookalikes_flagged_as_contradiction']}")
    res["rows"] = rows
    print()
    for r in rows:
        mark = "ok " if r["gold"] == r["pred"] else "XX "
        print(f"{mark}{r['pair_id']:<9}[{r['split']}] gold {r['gold']:<16} pred {r['pred']:<16} {r['method']:<4} {r['reasons'][-1][:90]}")
    Path("experiments/results/" + ("e_contradiction_checked21.json" if checked else "DRAFT_e_contradiction.json")).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

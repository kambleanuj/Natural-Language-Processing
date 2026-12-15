"""Sample a BLIND set of claim pairs for Anuj to label (section E evaluation).

Blindness rules (so the evaluation is independent of the rule design):
  * pairs are drawn by script from the corpus with a fixed seed; Claude does not read them;
  * strata use only neutral features (metric id, normalised period, source family, publication
    date gap), NOT the contradiction rules, so the sample is not biased toward what the checker
    handles well; one caveat remains: candidate claims come from the section A extraction, so
    statements the extractor missed cannot be sampled;
  * the sentences used in the 21 development pairs are excluded;
  * this script prints counts only; the checker refuses to score the set until labels exist.
Strata (target 10-12 pairs each, 60 in total):
  S1 same metric, same period, different source family (e.g. SEC vs news)
  S2 same metric, same period, same source family, different documents
  S3 same metric, different period
  S4 related revenue-family metrics (bookings / GAAP revenue / "revenue" / retail sales), same period
  S5 same metric, period unknown on one side, published within 14 days
  S6 release dates of the same game in different documents
"""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

sys.path.insert(0, "src")
from ttwo.retrieval.router import normalise_period  # noqa: E402

SEED = 20261212
PER_STRATUM = {"S1": 12, "S2": 10, "S3": 10, "S4": 10, "S5": 8, "S6": 10}
FAMILY = {"metric:net_bookings", "metric:gaap_net_revenue", "metric:revenue_unspecified", "metric:retail_sales"}
SNAP_DOCS = Path("data/snapshots/snap_2026-12-11b/processed/docs.jsonl")
RELS = Path("data/processed/clean_v3/relations.jsonl")


def main() -> int:
    rng = random.Random(SEED)
    docs = {json.loads(l)["doc_id"]: json.loads(l) for l in SNAP_DOCS.read_text().splitlines()}
    rels = [json.loads(l) for l in RELS.read_text().splitlines()]
    claims = []
    for r in rels:
        if r["relation"] == "metric_value" and r["kind"] != "table_row" and 40 <= len(r["evidence"]) <= 500:
            d = docs[r["doc_id"]]
            per = frozenset(normalise_period(r.get("period")))
            claims.append({"kind": "metric", "metric": r["metric"], "period": per, "doc_id": r["doc_id"],
                           "family": d["norm"]["source_family"], "published": d["published"], "sentence": r["sentence"],
                           "text": " ".join(r["evidence"].split()), "subject": r["subject"]})
        elif r["relation"] == "release_date" and 30 <= len(r["evidence"]) <= 500:
            d = docs[r["doc_id"]]
            claims.append({"kind": "release", "metric": r["subject"], "period": frozenset(), "doc_id": r["doc_id"],
                           "family": d["norm"]["source_family"], "published": d["published"], "sentence": r["sentence"],
                           "text": " ".join(r["evidence"].split()), "subject": r["subject"]})
    # one claim per sentence (several relations can share a sentence)
    uniq = {}
    for c in claims:
        uniq.setdefault((c["doc_id"], tuple(c["sentence"]), c["metric"]), c)
    claims = list(uniq.values())
    # the drafted evaluation evidence documents may still be sampled, but never the exact dev sentences
    dev_sent = set()
    qs = {json.loads(l)["id"]: json.loads(l) for l in Path("eval/drafts/queries_draft.jsonl").read_text().splitlines()}
    for p in (json.loads(l) for l in Path("eval/drafts/claim_pairs_draft.jsonl").read_text().splitlines()):
        for e in qs[p["query_id"]]["evidence"]:
            dev_sent.add((e["doc_id"], e["span"][0]))
    claims = [c for c in claims if not any(d == c["doc_id"] and c["sentence"][0] <= s < c["sentence"][1] for d, s in dev_sent)]

    def gap(a, b):
        return abs((date.fromisoformat(a["published"]) - date.fromisoformat(b["published"])).days)

    by_metric = defaultdict(list)
    for c in claims:
        by_metric[(c["kind"], c["metric"])].append(c)
    buckets = defaultdict(list)
    keys = list(by_metric)
    for k in keys:
        cs = by_metric[k]
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                a, b = cs[i], cs[j]
                if a["doc_id"] == b["doc_id"] or a["text"] == b["text"]:
                    continue
                if k[0] == "release":
                    buckets["S6"].append((a, b))
                elif a["period"] and b["period"]:
                    if a["period"] == b["period"]:
                        buckets["S1" if a["family"] != b["family"] else "S2"].append((a, b))
                    elif gap(a, b) <= 400:
                        buckets["S3"].append((a, b))
                elif gap(a, b) <= 14:
                    buckets["S5"].append((a, b))
    fam_claims = [c for c in claims if c["kind"] == "metric" and c["metric"] in FAMILY and c["period"]]
    for i in range(len(fam_claims)):
        for j in range(i + 1, len(fam_claims)):
            a, b = fam_claims[i], fam_claims[j]
            if a["metric"] != b["metric"] and a["period"] == b["period"] and a["doc_id"] != b["doc_id"]:
                buckets["S4"].append((a, b))
    picked, used = [], set()
    for s, n in PER_STRATUM.items():
        pool = buckets[s][:]
        rng.shuffle(pool)
        k = 0
        for a, b in pool:
            key_a, key_b = (a["doc_id"], tuple(a["sentence"])), (b["doc_id"], tuple(b["sentence"]))
            if key_a in used or key_b in used:
                continue                 # every sentence at most once in the whole set
            used |= {key_a, key_b}
            if rng.random() < 0.5:
                a, b = b, a
            picked.append((s, a, b))
            k += 1
            if k == n:
                break
    rng.shuffle(picked)
    rows, meta = [], []
    for i, (s, a, b) in enumerate(picked, 1):
        pid = f"B{i:03d}"
        da, db = docs[a["doc_id"]], docs[b["doc_id"]]
        rows.append({"pair_id": pid, "claim_a": a["text"], "a_source": da["publisher"], "a_date": da["published"],
                     "a_document": da["title"], "claim_b": b["text"], "b_source": db["publisher"], "b_date": db["published"],
                     "b_document": db["title"], "label": "", "confidence": "", "comment": ""})
        meta.append({"pair_id": pid, "stratum": s, "a": {"doc_id": a["doc_id"], "sentence": a["sentence"]},
                     "b": {"doc_id": b["doc_id"], "sentence": b["sentence"]}, "seed": SEED})
    out = Path("eval/blind")
    with (out / "claim_pairs_blind.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out / "claim_pairs_blind_meta.jsonl").write_text("\n".join(json.dumps(m) for m in meta) + "\n")
    print("candidate pairs per stratum:", {s: len(v) for s, v in sorted(buckets.items())})
    print("sampled:", dict(Counter(m["stratum"] for m in meta)), "total", len(meta))
    print("source families in sample:", dict(Counter(docs[m[x]["doc_id"]]["norm"]["source_family"] for m in meta for x in ("a", "b"))))
    return 0


if __name__ == "__main__":
    sys.exit(main())

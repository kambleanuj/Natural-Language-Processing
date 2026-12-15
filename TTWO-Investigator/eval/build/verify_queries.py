"""Verify draft queries against the frozen snapshot and write eval/drafts/queries_draft.jsonl.

For every evidence quote: find it in the named document (whitespace-insensitive), record its
character span, and list the chunks (200- and 400-word files) that overlap it. Any quote that
cannot be found makes the run fail, so a draft can never point at text that does not exist.
Split: a fixed, stratified random 19 queries are "dev" (may be used to tune router weights and
thresholds); the other 50 are "test" (never used for tuning).
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from draft_queries import Q  # noqa: E402

SNAP = Path("data/snapshots/snap_2026-12-11b")
CHUNK_FILES = ["chunks_w200_o40.jsonl", "chunks_w400_o60.jsonl"]
N_DEV, SEED = 19, 20261211
MIN_WORDS_FOR_COPIES = 8


def main() -> int:
    manifest = json.loads((SNAP / "manifest.json").read_text())
    docs = {json.loads(l)["doc_id"]: json.loads(l) for l in (SNAP / "processed/docs.jsonl").read_text().splitlines()}
    chunks = {f: defaultdict(list) for f in CHUNK_FILES}
    for f in CHUNK_FILES:
        for l in (SNAP / "processed" / f).read_text().splitlines():
            c = json.loads(l)
            chunks[f][c["doc_id"]].append((c["char_start"], c["char_end"], c["chunk_id"]))

    def resolve(sel: str) -> str:
        if sel in docs:
            return sel
        kv = dict(x.split("=", 1) for x in sel.split("|"))
        hits = [d for d in docs.values() if d["publisher"] == kv["pub"] and d["published"] == kv["date"]
                and ("type" not in kv or d["norm"]["doc_type"] == kv["type"])]
        if len(hits) != 1:
            raise ValueError(f"selector {sel!r} matched {len(hits)} documents")
        return hits[0]["doc_id"]

    failures, out = [], []
    for i, q in enumerate(Q, 1):
        qid = f"Q{i:03d}"
        evs = []
        for e in q.get("evidence", []):
            try:
                did = resolve(e["doc"])
            except ValueError as err:
                failures.append((qid, str(err)))
                continue
            pat = r"\s+".join(re.escape(w) for w in e["quote"].split())
            m = re.search(pat, docs[did]["text"])
            if not m:
                failures.append((qid, f"quote not found in {did} ({docs[did]['publisher']}): {e['quote'][:70]!r}"))
                continue
            rel = {f: [cid for s, en, cid in chunks[f][did] if s < m.end() and m.start() < en] for f in CHUNK_FILES}
            # The same long quote verbatim in ANOTHER document (e.g. the IR copy of an SEC press
            # release) is the same evidence: those chunks count as relevant too. Short quotes
            # (< 8 words, e.g. a date) are too generic and only count in the named document.
            also = []
            if len(e["quote"].split()) >= MIN_WORDS_FOR_COPIES:
                for other_id, od in docs.items():
                    if other_id == did:
                        continue
                    mo = re.search(pat, od["text"])
                    if mo:
                        also.append(other_id)
                        for f in CHUNK_FILES:
                            rel[f] += [cid for s, en, cid in chunks[f][other_id] if s < mo.end() and mo.start() < en]
            evs.append({"doc_id": did, "also_in_docs": also, "publisher": docs[did]["publisher"], "published": docs[did]["published"],
                        "doc_type": docs[did]["norm"]["doc_type"], "quote": e["quote"], "span": [m.start(), m.end()],
                        "chunks": rel})
        out.append({"id": qid, "type": q["type"], "query": q["query"], "reference_answer": q["answer"],
                    "answerable": q.get("answerable", True), "contradiction_label": q.get("label"),
                    "evidence": evs, "split": None, "status": "draft", "drafted_by": "claude", "checked_by": None,
                    "snapshot_id": manifest["snapshot_id"]})
    # stratified dev/test split (fixed seed): dev share per type proportional to its size
    rng = random.Random(SEED)
    by_type = defaultdict(list)
    for r in out:
        by_type[r["type"]].append(r)
    dev_quota = {t: round(N_DEV * len(v) / len(out)) for t, v in by_type.items()}
    while sum(dev_quota.values()) > N_DEV:
        dev_quota[max(dev_quota, key=dev_quota.get)] -= 1
    while sum(dev_quota.values()) < N_DEV:
        dev_quota[max(by_type, key=lambda t: len(by_type[t]) - dev_quota[t])] += 1
    for t, v in by_type.items():
        dev_ids = {r["id"] for r in rng.sample(v, dev_quota[t])}
        for r in v:
            r["split"] = "dev" if r["id"] in dev_ids else "test"
    if failures:
        print(f"{len(failures)} FAILURES:")
        for f in failures:
            print("  ", f)
        return 1
    path = Path("eval/drafts/queries_draft.jsonl")
    # Anuj checked all 69 on 2026-12-12; never overwrite human check marks with drafts
    if path.exists() and any(json.loads(l).get("status") == "checked" for l in path.read_text().splitlines() if l):
        print(f"REFUSED: {path} contains human-checked queries; write a new file instead")
        return 1
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n")
    print(f"ok: {len(out)} queries written to {path}")
    print("types:", dict(Counter(r["type"] for r in out)))
    print("split:", dict(Counter(r["split"] for r in out)), "| test by type:",
          dict(Counter(r["type"] for r in out if r["split"] == "test")))
    print("evidence items with verbatim copies in other documents:",
          sum(bool(e["also_in_docs"]) for r in out for e in r["evidence"]))
    print("evidence items:", sum(len(r["evidence"]) for r in out), "| docs used:",
          len({e["doc_id"] for r in out for e in r["evidence"]}), "| answerable:",
          sum(r["answerable"] for r in out), "| families:",
          dict(Counter(docs[e["doc_id"]]["norm"]["source_family"] for r in out for e in r["evidence"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())

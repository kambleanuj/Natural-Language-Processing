"""Varied training questions for PeriodTwin, written by a local LLM (gemma3:4b via Ollama).

Why: the first PeriodTwin runs used only template questions ("What was {metric} in {period}?") and
did not transfer to the more varied dev questions. Following InPars / Promptagator / TMRL (TMRL used
a 4B model, Qwen3-4B), a small local LLM writes questions a reader of the passage might ask.

Per chunk the LLM writes (JSON, schema-constrained):
  * 2 questions that name the reporting period (we tell it the period and several ways to write it)
  * 1 question with no period at all
Filters (all automatic, no evaluation question is ever shown to the LLM or used here):
  * period questions: parse_period(question) must equal the chunk's period, else dropped
  * period-free questions: parse_period must find nothing
  * round-trip consistency (Promptagator idea): BM25 top-20 must contain the chunk, a copy or a twin
  * 6-40 words, ends with "?"
Labels:
  * period question -> positives = chunk + same-period copies; hard negatives = twins (minus twins
    that contain the same numbers as the question)
  * period-free question -> positives = chunk + copies + twins (the twin answers it too), no hard negatives
Output: data/train/periodtwin/llm_train.jsonl and llm_heldout.jsonl (held-out quarter Q3 FY2025).
Resumable: chunks already processed are skipped. Run:
  python -m ttwo.train.periodtwin_llmq --n-train 1000
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import requests

from ttwo.train import periodtwin_data as D

MODEL = "gemma3:4b"
URL = "http://localhost:11434/api/chat"
OPTIONS = {"temperature": 0.7, "seed": 0, "num_ctx": 2048, "num_predict": 200}
SCHEMA = {"type": "object", "properties": {
    "with_period": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2},
    "without_period": {"type": "string"}}, "required": ["with_period", "without_period"]}
SYSTEM = ("You write search questions for a financial document search engine about Take-Two Interactive. "
          "Questions must be answerable from the passage, sound like a real analyst or journalist, and vary "
          "in style (what/how/why/did/compare). Do not copy long phrases from the passage.")


def prompt(c: dict, phrasings: list[str]) -> str:
    return (f"Passage from a {c.get('doc_type')} published {c.get('published', '')[:10]} that reports "
            f"{phrasings[0]}:\n\"\"\"\n{c['text'][:1400]}\n\"\"\"\n\n"
            f"Write 2 different questions this passage answers that mention the reporting period. Write the "
            f"period in different ways, for example: {'; '.join(phrasings)}.\n"
            f"Then write 1 question this passage answers that mentions NO period, quarter, year or date.")


def ask(c: dict, phrasings: list[str]) -> dict | None:
    r = requests.post(URL, timeout=300, json={
        "model": MODEL, "stream": False, "format": SCHEMA, "options": OPTIONS,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt(c, phrasings)}]})
    try:
        return json.loads(r.json()["message"]["content"])
    except (KeyError, json.JSONDecodeError):
        return None


def ok_text(q: str) -> bool:
    return q.strip().endswith("?") and 6 <= len(q.split()) <= 40


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--n-heldout", type=int, default=150)
    a = ap.parse_args(argv)
    rng = random.Random(D.SEED)
    chunks = [json.loads(l) for l in (D.SNAP / "chunks_w200_o40.jsonl").read_text(encoding="utf-8").splitlines()]
    by_id = {c["chunk_id"]: c for c in chunks}
    twins, copies = D.find_twins(chunks)
    from ttwo.retrieval.bm25 import BM25Index
    bm25 = BM25Index.load(Path("data/indexes/snap_2026-12-11b/bm25_chunks_w200_o40.json"))

    cand = [cid for cid in twins if len(by_id[cid]["text"].split()) >= 60]
    held = [c for c in cand if by_id[c].get("reported_period") in D.HOLDOUT_PERIODS]
    train = [c for c in cand if by_id[c].get("reported_period") not in D.HOLDOUT_PERIODS
             and not any(by_id[t].get("reported_period") in D.HOLDOUT_PERIODS for t in copies.get(c, []))]
    rng.shuffle(held); rng.shuffle(train)
    jobs = [("llm_heldout", c) for c in held[:a.n_heldout]] + [("llm_train", c) for c in train[:a.n_train]]

    done = set()
    for name in ("llm_train", "llm_heldout"):
        p = D.OUT / f"{name}.jsonl"
        if p.exists():
            done |= {json.loads(l)["src_chunk"] for l in p.read_text().splitlines() if l.strip()}
    log = defaultdict(int)
    t0 = time.time()
    for k, (name, cid) in enumerate(jobs):
        if cid in done:
            continue
        c = by_id[cid]
        cp = D.chunk_period(c)
        label = D.period_label(*cp)
        phr = D.period_phrasings(*cp)
        out = ask(c, phr)
        log["chunks"] += 1
        rows = []
        if out:
            pos = [cid] + copies.get(cid, [])
            for q in out.get("with_period", [])[:2]:
                log["generated"] += 1
                if not ok_text(q) or D.parse_period(q) != cp:
                    log["drop_period_mismatch_or_format"] += 1
                    continue
                nums = set(re.findall(r"\d[\d,.]*\d|\d", q))
                neg = [t for t in twins[cid] if D.period_label(*D.chunk_period(by_id[t])) != label
                       and not any(n in by_id[t]["text"] for n in nums if len(n) >= 3 and not n.startswith("20"))]
                if not neg:
                    log["drop_no_negative"] += 1
                    continue
                rows.append({"query": q, "query_period": label, "chunk_period": label, "kind": "llm_period",
                             "pos": pos, "twin_negs": neg, "num_neg_text": None})
            q = out.get("without_period", "")
            log["generated"] += 1
            if ok_text(q) and D.parse_period(q) is None and not re.search(r"\b(19|20)\d{2}\b|quarter", q, re.I):
                rows.append({"query": q, "query_period": None, "chunk_period": label, "kind": "llm_noperiod",
                             "pos": pos + twins[cid], "twin_negs": [], "num_neg_text": None})
            else:
                log["drop_noperiod_format"] += 1
        kept = []
        for r in rows:                                  # round-trip consistency filter
            top = {x for x, _ in bm25.search(r["query"], 20)}
            if top & (set(r["pos"]) | set(twins[cid])):
                kept.append({**r, "src_chunk": cid})
            else:
                log["drop_roundtrip"] += 1
        if not kept:                                     # still record the chunk as processed
            kept = [{"src_chunk": cid, "query": None}]
        with (D.OUT / f"{name}.jsonl").open("a") as f:
            for r in kept:
                f.write(json.dumps(r) + "\n")
        log["kept"] += sum(1 for r in kept if r["query"])
        if log["chunks"] % 25 == 0:
            el = time.time() - t0
            print(f"{k + 1}/{len(jobs)} chunks, {el / log['chunks']:.1f}s/chunk, eta {el / log['chunks'] * (len(jobs) - k - 1) / 60:.0f} min, {dict(log)}", flush=True)
    stats = {"model": MODEL, "options": OPTIONS, **dict(log)}
    (D.OUT / "llm_stats.json").write_text(json.dumps(stats, indent=1))
    print(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""TriGate step 2: run both stages for every calibration-bank question and store drafts + clues (resumable).

Both stages are ALWAYS run, whatever the gate would decide, so every policy (TriGate, baselines, ablations,
any threshold) can later be replayed on exactly the same drafts without calling the LLM again.
Usage: python experiments/trigate_collect.py --llm gemma3:4b [--questions bank|dev|test] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from ttwo.gate.grading import grade
from ttwo.gate.run import StageRunner, public
from ttwo.generation.llm import OllamaLLM
from ttwo.nlu.nli import NLIModel
from ttwo.pipeline import Pipeline
from ttwo.retrieval.search import Searcher

OUT = Path("data/train/trigate")


def hidden_chunks(s: Searcher, item: dict) -> set[str]:
    """Every chunk that prints the gold answer (plus the source passage and its neighbours)."""
    rx = [re.compile(r"(?<![\w.,])" + r"\s+".join(re.escape(w) for w in h.split()) + r"(?![\w])", re.I) for h in item["hide"]]
    hid = {c["chunk_id"] for c in s.chunks if any(r.search(c["text"]) for r in rx)}
    if item.get("source_chunk"):
        d, n = item["source_chunk"].rsplit(":", 1)
        hid |= {f"{d}:{int(n) + k:04d}" for k in (-1, 0, 1)}
    return hid


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True)
    ap.add_argument("--questions", choices=["bank", "dev", "test"], default="bank")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.questions == "bank":
        items = [json.loads(l) for l in (OUT / "bank.jsonl").read_text().splitlines()]
    else:
        items = [{"id": q["id"], "query": q["query"], "stratum": a.questions, "answerable": q["answerable"], "gold": None}
                 for q in map(json.loads, Path("eval/drafts/queries_draft.jsonl").read_text().splitlines()) if q["split"] == a.questions]
    path = OUT / f"runs_{a.questions}_{a.llm.replace(':', '')}.jsonl"
    done = {json.loads(l)["id"] for l in path.read_text().splitlines()} if path.exists() else set()
    s = Searcher()
    llm = OllamaLLM(a.llm)
    llm.generate("warm up", max_tokens=1)
    run = StageRunner(Pipeline(s, llm, NLIModel()))
    todo = [i for i in items if i["id"] not in done][:a.limit or None]
    t0 = time.time()
    with path.open("a") as f:
        for n, it in enumerate(todo, 1):
            s.hidden = hidden_chunks(s, it) if it.get("removed") else set()
            s1 = run.stage1(it["query"])
            s2 = run.stage2(it["query"], s1)
            rec = {"id": it["id"], "llm": f"{llm.model}@{llm.digest}", "stages": []}
            for st in (s1, s2):
                old = None if st["insufficient"] else run.ver.check_answer(st["answer"], st["_passages"], st["_computed"])["verdict"]
                rec["stages"].append({**public(st), "old_verdict": old, "grade": grade(it, st["answer"]) if it.get("gold") else None})
            f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n"); f.flush()
            if n % 20 == 0 or a.limit:
                print(f"{n}/{len(todo)} {(time.time() - t0) / n:.1f}s each | {it['stratum']} {it['query'][:60]} -> "
                      f"{s1['answer'][:70]!r} {rec['stages'][0]['grade']}", flush=True)
    print("COLLECT_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

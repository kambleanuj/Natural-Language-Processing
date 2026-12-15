"""Section D, answer level: does the final answer depend on the COMBINED evidence, not on one passage?

Brief: "Demonstrate that the final answer depends on the combined evidence rather than a single retrieved passage."
Earlier evidence was by construction (unit test) and retrieval coverage only. This measures it on the writer's ANSWER.

For every checked question with 2+ evidence items (the reference names several source quotes):
  ALL       the writer gets the chunks of every evidence item, plus distractor chunks up to N passages
  DROP e    the same, but evidence item e's chunks are replaced by further distractors (same N)
  ONLY e    only evidence item e's chunks, plus distractors (same N)
N = number of distinct evidence chunks + 2, the same in all conditions, so only the evidence changes.
Distractors = the router's top results for the question that are not evidence chunks and do not contain any
evidence quote verbatim (a verbatim copy in another document is the same evidence, as in the retrieval metrics).
Passage order: router rank (evidence chunks keep their rank among the distractors).
Writer: the production prompt (generate_answer), temperature 0, seed 0. One run per condition.

Metric: key-fact recall = share of the reference answer's numbers found in the answer (years excluded), or, for a
reference without numbers, share of its content words (term recall). Declines count 0.
The answer DEPENDS on the combined evidence for a question if ALL scores higher than every ONLY e, i.e. no single
evidence item is enough. Nothing is tuned on these results.

--strict (added after the first run, which showed that filler passages often repeat a fact from another document):
distractors may also not contain any number of the reference answer, so taking an evidence item away removes the
INFORMATION, not only that passage. Normal = "is one passage enough?"; strict = "is one piece of information enough?".

Usage: python experiments/d_combined_evidence.py --split dev --llm gemma3:12b [--strict]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from h_end_to_end_eval import declined, nums, recall, terms  # noqa: E402

from ttwo.evaluation import stats  # noqa: E402
from ttwo.generation.answer import generate_answer  # noqa: E402
from ttwo.generation.llm import OllamaLLM  # noqa: E402
from ttwo.retrieval.search import Searcher  # noqa: E402

CF = "chunks_w200_o40.jsonl"


def key_recall(ref: str, ans: str) -> tuple[float, str]:
    if nums(ref):
        return recall(nums(ref), nums(ans)), "numbers"
    return recall(terms(ref), terms(ans)) or 0.0, "terms"


def passage(s: Searcher, cid: str) -> dict:
    c = s.by_id[cid]
    return {"chunk_id": cid, "title": c["title"], "publisher": c["publisher"], "published": c["published"],
            "doc_type": c.get("doc_type"), "text": c["text"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--llm", required=True)
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    qs = [q for q in map(json.loads, open("eval/drafts/queries_draft.jsonl"))
          if q["split"] == a.split and q["status"] == "checked" and len(q["evidence"]) >= 2]
    s = Searcher()
    llm = OllamaLLM(a.llm)
    rows = []
    for q in qs:
        items = [list(dict.fromkeys(e["chunks"][CF])) for e in q["evidence"]]
        items = [it for it in items if it]
        gold = list(dict.fromkeys(c for it in items for c in it))
        quotes = [" ".join(e["quote"].split()).lower() for e in q["evidence"] if len(e["quote"].split()) >= 8]
        ranked = [r["chunk_id"] for r in s.search(q["query"], "auto", 60)["results"]]
        order = {c: i for i, c in enumerate(ranked)}
        distract = [c for c in ranked if c not in gold and not any(x in " ".join(s.by_id[c]["text"].split()).lower() for x in quotes)]
        if a.strict:
            refn = nums(q["reference_answer"])
            distract = [c for c in distract if not (refn & nums(s.by_id[c]["text"]))]
        n = len(gold) + 2

        def build(keep: list[str]) -> list[dict]:
            fill = distract[:n - len(keep)]
            ids = sorted(keep + fill, key=lambda c: order.get(c, len(ranked)))
            return [passage(s, c) for c in ids]

        conds = {"ALL": gold}
        for i, it in enumerate(items):
            conds[f"DROP{i + 1}"] = [c for c in gold if c not in it]
            conds[f"ONLY{i + 1}"] = list(it)
        out = {}
        for name, keep in conds.items():
            g = generate_answer(llm, q["query"], build(keep))
            d = declined(g["text"])
            r, basis = key_recall(q["reference_answer"], g["text"])
            out[name] = {"recall": 0.0 if d else r, "declined": d, "answer": g["text"], "n_passages": n,
                         "evidence_chunks": len(keep)}
        only_best = max(v["recall"] for k, v in out.items() if k.startswith("ONLY"))
        drop_mean = sum(v["recall"] for k, v in out.items() if k.startswith("DROP")) / len(items)
        row = {"id": q["id"], "type": q["type"], "n_items": len(items), "basis": basis, "conditions": out,
               "all": out["ALL"]["recall"], "best_single": only_best, "mean_drop_one": round(drop_mean, 3),
               "depends": out["ALL"]["recall"] > only_best}
        rows.append(row)
        print(f"{q['id']} {q['type']:<13} ALL {row['all']:.2f} | best single {only_best:.2f} | mean drop-one {drop_mean:.2f}"
              f" | depends: {row['depends']}", flush=True)
    summ = {"n_questions": len(rows),
            "all": stats.bootstrap_ci([r["all"] for r in rows]),
            "best_single": stats.bootstrap_ci([r["best_single"] for r in rows]),
            "mean_drop_one": stats.bootstrap_ci([r["mean_drop_one"] for r in rows]),
            "all_minus_best_single": stats.paired_bootstrap([r["all"] for r in rows], [r["best_single"] for r in rows]),
            "depends_on_combined": f"{sum(r['depends'] for r in rows)}/{len(rows)}"}
    print(json.dumps(summ, indent=1))
    tag = a.llm.replace(":", "")
    Path(f"experiments/results/d_combined_evidence_{a.split}_{tag}{'_strict' if a.strict else ''}.json").write_text(json.dumps(
        {"run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "split": a.split, "llm": a.llm,
         "snapshot": s.snapshot_id, "strict": a.strict, "chunks": CF, "temperature": 0, "seed": 0, "summary": summ, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()

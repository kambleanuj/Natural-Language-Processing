"""End-to-end answer evaluation on the checked questions: is the full system better than an LLM
alone and better than a basic RAG pipeline? (brief: "a basic RAG pipeline alone is insufficient";
evaluation: answer-quality metrics, baselines, runtime.)

Systems (same LLM, temperature 0, seed 0):
  llm_only    the question alone, no documents (does the model know / admit it does not know?)
  basic_rag   dense retrieval (bge-small) top 6 -> grounded answer prompt; no verification, no retry
  full        the real pipeline (src/ttwo/pipeline.py): router + decomposition + generation +
              claim verification + one targeted retry + partial answer or abstention
  full_round1 ablation, free from the same run: the full system's first draft BEFORE verification
              (isolates what verify/retry/abstain adds on top of better retrieval)

Automatic metrics (proxies, stated as such in the report):
  number_recall   share of the reference answer's numbers (years excluded) that appear in the answer
  term_recall     share of the reference answer's content words (4+ letters, no stop words) in the answer
  supported_share the verifier's share of supported claims, applied AFTER the fact to every system's
                  answer for measurement only (a hallucination proxy; the verifier is evaluated on its
                  own in f_verifier_eval.py)
  answered / declined; on not-answerable questions a decline is correct; on answerable ones it is a
  false abstention.  Latency per question.
Every answer is saved, and a grading sheet is written for an optional manual check.

Usage:  .venv/bin/python experiments/h_end_to_end_eval.py --split test --llm gemma3:4b
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import time
from pathlib import Path

from ttwo.generation.answer import generate_answer
from ttwo.generation.llm import OllamaLLM
from ttwo.nlu.nli import NLIModel
from ttwo.pipeline import Pipeline
from ttwo.retrieval.search import Searcher
from ttwo.verify.verifier import Verifier

STOP = set("that this with from were was have has been their they which about after before would could should "
           "than then also into over under between while there where when what does only most more less same "
           "both each other such because".split())
LLM_ONLY_SYSTEM = ("Answer the question about Take-Two Interactive in at most 3 sentences. If you do not know the "
                   "answer, reply exactly: INSUFFICIENT EVIDENCE: <what is missing>.")


def nums(t: str) -> set[str]:
    return {n.replace(",", "").rstrip("0").rstrip(".") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", t)
            if not re.fullmatch(r"20\d\d", n)}


def terms(t: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", t.lower()) if w not in STOP}


def recall(ref: set, ans: set):
    return round(len(ref & ans) / len(ref), 3) if ref else None


def declined(text: str, status: str | None = None) -> bool:
    return status == "abstained" or text.strip().upper().startswith("INSUFFICIENT EVIDENCE") or \
        text.startswith("I cannot answer this from the documents")


def score(q: dict, text: str, status: str | None, ver: dict | None, seconds: float) -> dict:
    d = declined(text, status)
    return {"declined": d, "seconds": round(seconds, 2),
            "number_recall": None if d or not q["answerable"] else recall(nums(q["reference_answer"]), nums(text)),
            "term_recall": None if d or not q["answerable"] else recall(terms(q["reference_answer"]), terms(text)),
            "supported_share": round(ver["n_supported"] / ver["n_claims"], 3) if ver and ver["n_claims"] else None,
            "verdict": ver["verdict"] if ver else None, "answer": text}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 3) if xs else None


def summary(rows: list[dict], qs: dict) -> dict:
    ans = [r for r in rows if qs[r["id"]]["answerable"]]
    non = [r for r in rows if not qs[r["id"]]["answerable"]]
    return {"n": len(rows), "n_answerable": len(ans), "n_not_answerable": len(non),
            "number_recall": mean(r["number_recall"] for r in ans),
            "term_recall": mean(r["term_recall"] for r in ans),
            # same metrics over ALL answerable questions, a decline counting as 0 (comparable across systems
            # that decline at different rates); the two above are over answered questions only
            "number_recall_all": mean(0.0 if r["declined"] else r["number_recall"] for r in ans
                                      if r["declined"] or r["number_recall"] is not None),
            "term_recall_all": mean(0.0 if r["declined"] else r["term_recall"] for r in ans
                                    if r["declined"] or r["term_recall"] is not None),
            "all_numbers_right": mean([(not r["declined"]) and r["number_recall"] == 1.0 for r in ans
                                       if r["declined"] or r["number_recall"] is not None]),
            "supported_share": mean(r["supported_share"] for r in rows if not r["declined"]),
            "verifier_pass_rate_answered": mean([r["verdict"] == "pass" for r in rows if not r["declined"]]),
            "false_abstention_rate": mean([r["declined"] for r in ans]),
            "correct_declines": f"{sum(r['declined'] for r in non)}/{len(non)}",
            "median_seconds": round(statistics.median(r["seconds"] for r in rows), 2),
            "p90_seconds": round(sorted(r["seconds"] for r in rows)[int(0.9 * (len(rows) - 1))], 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--llm", default="gemma3:4b")
    ap.add_argument("--limit", type=int, default=0, help="smoke test on the first N questions (not saved)")
    ap.add_argument("--systems", nargs="*", default=["llm_only", "basic_rag", "full"])
    a = ap.parse_args()
    allq = [json.loads(l) for l in Path("eval/drafts/queries_draft.jsonl").read_text().splitlines()]
    if any(q.get("status") != "checked" for q in allq):
        print("REFUSED: unchecked queries present")
        return 1
    qs = [q for q in allq if q["split"] == a.split]
    if a.limit:
        qs = qs[:a.limit]
    by_id = {q["id"]: q for q in qs}
    s, nli = Searcher(), NLIModel()
    llm = OllamaLLM(a.llm)
    llm.generate("warm up", max_tokens=1)
    ver = Verifier(s.matcher, nli)
    pipe = Pipeline(s, llm, nli)
    res = {sys_: [] for sys_ in a.systems + (["full_round1"] if "full" in a.systems else [])}
    for i, q in enumerate(qs, 1):
        if "llm_only" in a.systems:
            r = llm.generate(f"Question: {q['query']}\nAnswer:", system=LLM_ONLY_SYSTEM)
            # verifier against the gold evidence passages' chunks is not possible without passages; use top-6 auto
            ps = s.search(q["query"], "auto", 6)["results"]
            v = None if declined(r["text"]) else ver.check_answer(r["text"], ps)
            res["llm_only"].append({"id": q["id"], **score(q, r["text"], None, v, r["seconds"])})
        if "basic_rag" in a.systems:
            t0 = time.perf_counter()
            ps = s.search(q["query"], "dense", 6)["results"]
            g = generate_answer(llm, q["query"], ps)
            v = None if g["insufficient"] else ver.check_answer(g["text"], ps)
            res["basic_rag"].append({"id": q["id"], **score(q, g["text"], None, v, time.perf_counter() - t0)})
        if "full" in a.systems:
            out = pipe.answer(q["query"])
            claims = out["claims"]
            v = {"n_claims": len(claims), "n_supported": sum(c["label"].startswith("supported") for c in claims),
                 "verdict": "pass" if claims and all(c["label"].startswith("supported") for c in claims) else
                 ("no_claims" if not claims else "fail")}
            if out["status"] == "partial":
                v["verdict"] = "pass"   # a partial answer keeps only verified claims
                v["n_claims"] = v["n_supported"]
            row = score(q, out["answer"], out["status"], v, out["seconds"])
            row.update(status=out["status"], rounds=len(out["rounds"]), passages=[p["chunk_id"] for p in out["passages"]])
            res["full"].append({"id": q["id"], **row})
            r1 = out["rounds"][0]
            r1v = {"verdict": r1["verdict"]} if r1["verdict"] in ("pass", "fail", "no_claims") else None
            row1 = score(q, r1["answer"], None, None, r1["llm_seconds"])
            row1["verdict"] = r1v["verdict"] if r1v else None
            res["full_round1"].append({"id": q["id"], **row1})
        print(f"{i}/{len(qs)} {q['id']} " + " | ".join(
            f"{k}: {'DECLINED' if v[-1]['declined'] else v[-1]['number_recall']}" for k, v in res.items() if v), flush=True)
    out = {"label": "result", "split": a.split, "llm": f"{llm.model}@{llm.digest}",
           "snapshot": qs[0].get("snapshot_id"), "options": llm.options,
           "summary": {k: summary(v, by_id) for k, v in res.items()}, "rows": res}
    if a.limit:
        print(json.dumps(out["summary"], indent=1)); return 0
    tag = a.llm.replace(":", "")
    Path(f"experiments/results/h_end_to_end_{a.split}_{tag}.json").write_text(json.dumps(out, indent=1, default=str))
    # grading sheet (optional manual check of answer correctness)
    with open(f"experiments/results/h_grading_sheet_{a.split}_{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "reference_answer", "system", "answer", "correct? (yes/partly/no)"])
        for k, rows in res.items():
            for r in rows:
                w.writerow([r["id"], by_id[r["id"]]["query"], by_id[r["id"]]["reference_answer"], k, r["answer"], ""])
    print(json.dumps(out["summary"], indent=1))
    return 0


def resummarise(path: str) -> None:
    """Recompute the summary of a saved run from its rows (no new generation)."""
    out = json.loads(Path(path).read_text())
    qs = {json.loads(l)["id"]: json.loads(l) for l in Path("eval/drafts/queries_draft.jsonl").read_text().splitlines()}
    out["summary"] = {k: summary(v, qs) for k, v in out["rows"].items()}
    Path(path).write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "--resummarise":
        resummarise(sys.argv[2])
        raise SystemExit(0)
    raise SystemExit(main())

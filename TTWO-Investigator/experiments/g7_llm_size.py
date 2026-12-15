"""Section G7: LLM size (gemma3 1B / 4B / 12B, same family, 4-bit) - answer quality vs speed vs memory.

Same setting as the chosen G4 configuration: 200-word chunks, 6 full passages from the router, one
generation round, temperature 0, seed 0. Per model: median seconds per answer, tokens/s, memory as
reported by `ollama ps`, INSUFFICIENT rate on answerable questions, verifier pass rate, supported
claim share, number recall; plus whether the one not-answerable dev question was declined.
DRAFT: 19 dev questions, unchecked. Mac mini only; run alone on the GPU.
"""
from __future__ import annotations

import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

from ttwo.generation.answer import generate_answer
from ttwo.generation.llm import OllamaLLM
from ttwo.nlu.nli import NLIModel
from ttwo.retrieval.search import Searcher
from ttwo.verify.verifier import Verifier

MODELS = ["gemma3:1b", "gemma3:4b", "gemma3:12b"]


def nums(t: str) -> set[str]:
    return {n.replace(",", "").rstrip("0").rstrip(".") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", t) if not re.fullmatch(r"20\d\d", n)}


def main() -> int:
    qs = [json.loads(l) for l in Path("eval/drafts/queries_draft.jsonl").read_text().splitlines()]
    dev = [q for q in qs if q["split"] == "dev"]
    s, nli = Searcher(), NLIModel()
    ver = Verifier(s.matcher, nli)
    passages = {q["id"]: s.search(q["query"], "auto", 6)["results"] for q in dev}   # same evidence for every model
    out = {}
    for name in MODELS:
        llm = OllamaLLM(name)
        llm.generate("warm up", max_tokens=1)
        mem = subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout
        mem_line = next((l for l in mem.splitlines() if l.startswith(name)), "")
        rows = []
        for q in dev:
            ps = passages[q["id"]]
            g = generate_answer(llm, q["query"], ps)
            v = ver.check_answer(g["text"], ps) if not g["insufficient"] else None
            ref = nums(q["reference_answer"])
            rows.append({"id": q["id"], "answerable": q["answerable"], "seconds": g["seconds"], "output_tokens": g["output_tokens"],
                         "insufficient": g["insufficient"], "pass": bool(v and v["verdict"] == "pass"),
                         "supported_share": (v["n_supported"] / v["n_claims"]) if v and v["n_claims"] else None,
                         "number_recall": (len(ref & nums(g["text"])) / len(ref)) if ref and q["answerable"] else None,
                         "answer": g["text"]})
        ans = [r for r in rows if r["answerable"]]
        nonans = [r for r in rows if not r["answerable"]]
        tps = statistics.median((r["output_tokens"] or 0) / r["seconds"] for r in rows if r["seconds"])
        o = {"digest": llm.digest, "ollama_ps": mem_line.split()[2:4] if mem_line else None,
             "median_seconds": statistics.median(r["seconds"] for r in rows), "tokens_per_s_median": round(tps, 1),
             "insufficient_rate_answerable": round(statistics.mean(r["insufficient"] for r in ans), 3),
             "verifier_pass_rate_answerable": round(statistics.mean(r["pass"] for r in ans), 3),
             "supported_share_mean": round(statistics.mean(x["supported_share"] for x in ans if x["supported_share"] is not None), 3)
             if any(x["supported_share"] is not None for x in ans) else None,
             "number_recall_mean": round(statistics.mean(x["number_recall"] for x in ans if x["number_recall"] is not None), 3),
             "declined_not_answerable": f"{sum(r['insufficient'] for r in nonans)}/{len(nonans)}", "rows": rows}
        out[name] = o
        print(f"{name:<11} mem {o['ollama_ps']} | {o['median_seconds']:5.1f}s/answer {o['tokens_per_s_median']:5.1f} tok/s | insufficient "
              f"{o['insufficient_rate_answerable']:.2f} | verified {o['verifier_pass_rate_answerable']:.2f} | supported {o['supported_share_mean']} "
              f"| numbers {o['number_recall_mean']:.2f} | declined unanswerable {o['declined_not_answerable']}", flush=True)
    Path("experiments/results/DRAFT_g7_llm_size.json").write_text(json.dumps({"label": "DRAFT dev only", "models": out}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

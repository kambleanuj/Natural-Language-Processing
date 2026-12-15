"""Section G4: context length (number of passages x chunk size) vs LLM latency and answer quality.

Single generation round (no retry) so the effect of the context itself is visible. For every dev
question (DRAFT, dev only): passages from the router; measure LLM seconds, prompt/output tokens,
"INSUFFICIENT EVIDENCE" rate, verifier pass rate and supported-claim share, and number recall
(share of the reference answer's numbers that appear in the answer: a rough correctness proxy).
Run alone: latency must not share the GPU with other jobs. Mac mini numbers; laptop not measured.
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

from ttwo.generation.answer import generate_answer
from ttwo.generation.llm import OllamaLLM
from ttwo.nlu.nli import NLIModel
from ttwo.retrieval.search import Searcher
from ttwo.verify.verifier import Verifier

SETTINGS = [("chunks_w200_o40", 3), ("chunks_w200_o40", 6), ("chunks_w200_o40", 10), ("chunks_w400_o60", 3), ("chunks_w400_o60", 5)]


def nums(t: str) -> set[str]:
    return {n.replace(",", "").rstrip("0").rstrip(".") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", t) if not re.fullmatch(r"20\d\d", n)}


def main() -> int:
    qs = [json.loads(l) for l in Path("eval/drafts/queries_draft.jsonl").read_text().splitlines()]
    dev = [q for q in qs if q["split"] == "dev"]
    llm, nli = OllamaLLM(), NLIModel()
    llm.generate("warm up", max_tokens=1)                    # load the model before timing
    out = {}
    for cf, n in SETTINGS:
        s = Searcher(chunk_file=cf + ".jsonl")
        ver = Verifier(s.matcher, nli)
        rows = []
        for q in dev:
            ps = s.search(q["query"], "auto", n)["results"]
            g = generate_answer(llm, q["query"], ps)
            v = ver.check_answer(g["text"], ps) if not g["insufficient"] else None
            ref = nums(q["reference_answer"])
            rows.append({"id": q["id"], "answerable": q["answerable"], "seconds": g["seconds"], "prompt_tokens": g["prompt_tokens"],
                         "output_tokens": g["output_tokens"], "insufficient": g["insufficient"],
                         "pass": bool(v and v["verdict"] == "pass"),
                         "supported_share": (v["n_supported"] / v["n_claims"]) if v and v["n_claims"] else None,
                         "number_recall": (len(ref & nums(g["text"])) / len(ref)) if ref and q["answerable"] else None})
        ans = [r for r in rows if r["answerable"]]
        key = f"{cf}|{n}"
        out[key] = {"median_seconds": statistics.median(r["seconds"] for r in rows),
                    "median_prompt_tokens": statistics.median(r["prompt_tokens"] for r in rows),
                    "insufficient_rate_answerable": round(statistics.mean(r["insufficient"] for r in ans), 3),
                    "verifier_pass_rate_answerable": round(statistics.mean(r["pass"] for r in ans), 3),
                    "supported_share_mean": round(statistics.mean(r["supported_share"] for r in ans if r["supported_share"] is not None), 3),
                    "number_recall_mean": round(statistics.mean(r["number_recall"] for r in ans if r["number_recall"] is not None), 3),
                    "rows": rows}
        o = out[key]
        print(f"{key:<20} {o['median_seconds']:5.1f}s  prompt {o['median_prompt_tokens']:>5} tok | insufficient {o['insufficient_rate_answerable']:.2f} "
              f"| pass {o['verifier_pass_rate_answerable']:.2f} | supported {o['supported_share_mean']:.2f} | number recall {o['number_recall_mean']:.2f}", flush=True)
    Path("experiments/results/DRAFT_g4_context_latency.json").write_text(json.dumps(
        {"label": "DRAFT dev only", "llm": f"{llm.model}@{llm.digest}", "settings": out}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

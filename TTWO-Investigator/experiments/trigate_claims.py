"""TriGate claim scorer data: true and deliberately wrong claims, from corpus sentences that are NOT evaluation
evidence (the 69 questions stay untouched). Labels are known by construction:
  true   the sentence itself; a paraphrase by the LLM (kept only if every number survives)
  wrong  one change: number +20%, period, entity, direction (same functions as experiments/f_verifier_eval.py);
         or a true claim judged against the same-looking chunk of ANOTHER period (wrong-period twin)
Passages: the source chunk + 2 distractors found by the router. Usage: python experiments/trigate_claims.py --llm gemma3:4b
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from f_verifier_eval import perturb_direction, perturb_entity, perturb_number, perturb_period  # noqa: E402

from ttwo.gate.bank import load_eval  # noqa: E402
from ttwo.gate.grading import parse_values  # noqa: E402
from ttwo.gate.signals import claim_signals  # noqa: E402
from ttwo.generation.llm import OllamaLLM  # noqa: E402
from ttwo.nlu.nli import NLIModel  # noqa: E402
from ttwo.retrieval.search import Searcher  # noqa: E402
from ttwo.train.periodtwin_data import find_twins  # noqa: E402
from ttwo.verify.verifier import Verifier  # noqa: E402

OUT = Path("data/train/trigate")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True)
    ap.add_argument("--n", type=int, default=170)
    a = ap.parse_args()
    rng = random.Random(20261213)
    s, llm = Searcher(), OllamaLLM(a.llm)
    ver = Verifier(s.matcher, NLIModel())
    _, nums, bad = load_eval()
    twins, _ = find_twins(s.chunks)
    pool = []
    for c in s.chunks:
        if c["chunk_id"] in bad:
            continue
        for t in re.split(r"(?<=[.!?])\s+(?=[A-Z])", " ".join(c["text"].split())):
            v = parse_values(t)
            if 9 <= len(t.split()) <= 38 and t[0].isupper() and t.endswith(".") and len(v) <= 4 and not any(x["value"] in nums and x["value"] > 50 for x in v) \
                    and (v or s.matcher.find(t)):
                pool.append((t, c, bool(v)))
    rng.shuffle(pool)
    with_v, no_v = [p for p in pool if p[2]], [p for p in pool if not p[2]]
    picked, per_doc, seen = [], {}, set()
    for t, c, _ in with_v[:] + no_v[:]:
        lim = int(a.n * 0.7) if _ else a.n
        if len(picked) >= lim or per_doc.get(c["doc_id"], 0) >= 4 or t[:60] in seen:
            continue
        seen.add(t[:60]); per_doc[c["doc_id"]] = per_doc.get(c["doc_id"], 0) + 1; picked.append((t, c))
    path = OUT / f"claims_{a.llm.replace(':', '')}.jsonl"
    n = 0
    with path.open("w") as f:
        for t, c in picked:
            para = llm.generate(f"Rewrite this sentence in different words. Keep every number, name, date and fact exactly. Output only the sentence.\n\n{t}", max_tokens=90)["text"].strip().split("\n")[0]
            keep = lambda x: sorted(re.findall(r"\d[\d,.]*\d|\d", x))
            items = [("original", t, 1)]
            if keep(para) == keep(t) and 5 <= len(para.split()) <= 50:
                items.append(("paraphrase", para, 1))
            base = items[-1][1]
            for kind, fn in (("number", perturb_number), ("period", perturb_period), ("entity", perturb_entity), ("direction", perturb_direction)):
                src = base if rng.random() < 0.5 else t
                p = fn(src, rng)
                if p and p != src:
                    items.append((kind, p, 0))
            dis = [r for r in s.search(t, "auto", 4)["results"] if r["chunk_id"] != c["chunk_id"]][:2]
            ps = [c] + dis
            for kind, claim, y in items:
                sig = claim_signals(ver, llm, "", claim, [], ps)
                f.write(json.dumps({"doc": c["doc_id"], "kind": kind, "y": y, "chunk": c["chunk_id"], **sig}, default=float) + "\n"); n += 1
            tw = [x for x in twins.get(c["chunk_id"], []) if x not in bad and t[:50] not in " ".join(s.by_id[x]["text"].split())]
            if tw and keep(t):
                x = s.by_id[rng.choice(tw)]
                if any(k not in x["text"] for k in keep(t)):
                    sig = claim_signals(ver, llm, "", t, [], [x])
                    f.write(json.dumps({"doc": c["doc_id"], "kind": "wrong_period_twin", "y": 0, "chunk": x["chunk_id"], **sig}, default=float) + "\n"); n += 1
            f.flush()
    print("CLAIMS_DONE", n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

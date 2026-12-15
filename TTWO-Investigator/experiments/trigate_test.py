"""TriGate step 4: the frozen gate on the checked questions (dev or test), against the systems measured earlier.

HONESTY NOTE: this is a SECOND LOOK at the test questions. TriGate was motivated by failures seen in the first test
run (too many rejections). Its weights and thresholds come only from the calibration bank, but the design choice
was informed by test results, so these numbers are less independent than the first evaluation.
Metrics are the automatic proxies of h_end_to_end_eval.py (a decline counts 0). Both LLM stages are replayed from
trigate_collect.py. Usage: python experiments/trigate_test.py --llm gemma3:4b --split test
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from h_end_to_end_eval import score, summary  # noqa: E402
from trigate_eval import add_positions, chunk_map  # noqa: E402

from ttwo.gate.trigate import TriGate, stage_row  # noqa: E402

REFUSE = "I cannot answer this from the documents."


def boot(a, b, n=10000):
    d = np.asarray(a, float) - np.asarray(b, float)
    r = np.random.default_rng(0)
    m = d[r.integers(0, len(d), (n, len(d)))].mean(1)
    return [round(float(d.mean()), 3), round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True); ap.add_argument("--split", choices=["dev", "test"], required=True)
    a = ap.parse_args()
    tag = a.llm.replace(":", "")
    qs = {q["id"]: q for q in map(json.loads, Path("eval/drafts/queries_draft.jsonl").read_text().splitlines()) if q["split"] == a.split}
    runs = [json.loads(l) for l in Path(f"data/train/trigate/runs_{a.split}_{tag}.jsonl").read_text().splitlines()]
    gate = TriGate.load(Path(f"models/trigate/gate_{tag}.json"))
    res = {k: [] for k in ("trigate", "trigate_fixed_0.5", "old_rule+short_fix", "draft_no_gate")}
    detail = []
    chunks = chunk_map()
    for r in runs:
        q, (s1, s2) = qs[r["id"]], r["stages"]
        add_positions(q["query"], r["stages"], chunks)
        t1, t2 = s1["draft_seconds"] + s1["check_seconds"], s2["draft_seconds"] + s2["check_seconds"]

        def put(name, shown, text, sec, extra=None):
            res[name].append({"id": r["id"], **score(q, text if shown else REFUSE, None if shown else "abstained", None, sec), **(extra or {})})
        for name, hi in (("trigate", (gate.hi1, gate.hi2)), ("trigate_fixed_0.5", (0.5, 0.5))):
            g = TriGate(gate.claim, gate.ans1, gate.ans2, *hi, min(gate.lo, hi[0]), {})
            d, sec, st = g.decide(s1), t1, 1
            sc1 = d["score"]
            if d["action"] == "retry":
                d, sec, st = g.decide(s2), t1 + t2, 2
            put(name, d["action"] == "accept", d.get("text", ""), sec, {"stage": st, "gate_score": round(d["score"], 3), "score1": round(sc1, 3)})
            if name == "trigate":
                detail.append({"id": r["id"], "question": q["query"], "answerable": q["answerable"], "reference": q["reference_answer"], "action": d["action"], "stage": st,
                               "score": round(d["score"], 3), "shown": d.get("text", ""), "draft1": s1["answer"], "draft2": s2["answer"], "dropped": d.get("dropped", [])})
        rule = lambda s: (x := stage_row(s, None)) is not None and x["rule_frac"] == 1          # noqa: E731
        if rule(s1):
            put("old_rule+short_fix", True, s1["answer"], t1)
        else:
            put("old_rule+short_fix", rule(s2), s2["answer"], t1 + t2)
        put("draft_no_gate", not s1["insufficient"], s1["answer"], s1["draft_seconds"])
    old = Path(f"experiments/results/h_end_to_end_test_{tag}.json")
    if a.split == "test" and old.exists():
        for k, v in json.loads(old.read_text())["rows"].items():
            res[f"first run: {k}"] = v
    S = {k: summary(v, qs) for k, v in res.items()}
    def vec(k, m):
        d = {x["id"]: x for x in res[k]}
        return [0.0 if d[i]["declined"] else float(d[i][m]) for i in sorted(qs) if qs[i]["answerable"] and (
            all(({x["id"]: x for x in res[j]}[i]["declined"] or {x["id"]: x for x in res[j]}[i][m] is not None) for j in res))]
    pairs = {f"trigate - {k}": {m: boot(vec("trigate", m), vec(k, m)) for m in ("number_recall", "term_recall")} for k in res if k != "trigate"}
    out = {"label": "SECOND LOOK at the test set (see module docstring)" if a.split == "test" else "dev", "llm": runs[0]["llm"], "gate": {"hi1": gate.hi1, "hi2": gate.hi2, "lo": gate.lo, **gate.meta},
           "summary": S, "paired_diff_mean_lo_hi": pairs, "rows": res, "detail": detail}
    Path(f"experiments/results/trigate_{a.split}_{tag}.json").write_text(json.dumps(out, indent=1, default=str))
    with open(f"experiments/results/trigate_grading_sheet_{a.split}_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["id", "question", "answerable", "reference", "action", "stage", "score", "shown", "draft1", "draft2", "dropped", "correct? (yes/partly/no)"])
        w.writeheader(); w.writerows([{**d, "correct? (yes/partly/no)": ""} for d in detail])
    for k, v in S.items():
        print(f"{k:26s}", {x: v[x] for x in ("number_recall_all", "all_numbers_right", "term_recall_all", "false_abstention_rate", "correct_declines", "median_seconds")})
    print(json.dumps(pairs, indent=0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

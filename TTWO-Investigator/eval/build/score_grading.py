"""Score Anuj's blind grades (eval/grading/grade_answers.csv) per system, using grading_key.json.
Per system over the 45 answerable test questions: correct = y, partial = p (counted 0.5 in 'score'), declines count 0.
Unanswerable questions: correct decline = right. Bootstrap CIs (seed 0) from ttwo.evaluation.stats."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from ttwo.evaluation import stats


def main() -> None:
    g = {int(r["row"]): r["grade (y / p / n)"].strip().lower()[:1] for r in csv.DictReader(open("eval/grading/grade_answers_all_graded.csv", encoding="utf-8-sig"))}
    if not all(g.values()):
        raise SystemExit(f"{sum(not v for v in g.values())} rows not graded yet")
    key = json.load(open("eval/grading/grading_key.json"))
    qs = {q["id"]: q for q in map(json.loads, open("eval/drafts/queries_draft.jsonl")) if q["split"] == "test"}
    per = defaultdict(dict)
    for k in key["rows"]:
        for s in k["systems"]:
            per[s][k["id"]] = {"y": 1.0, "p": 0.5, "n": 0.0}[g[k["row"]]]
    unans = defaultdict(lambda: [0, 0])
    for a in key["auto"]:
        if qs[a["id"]]["answerable"]:
            per[a["system"]][a["id"]] = 0.0
        else:
            unans[a["system"]][0] += a["auto"] == "declined"
            unans[a["system"]][1] += 1
    out = {}
    for s, d in sorted(per.items()):
        ids = sorted(i for i in qs if qs[i]["answerable"])
        vals = [d.get(i, 0.0) for i in ids]
        out[s] = {"score": stats.bootstrap_ci(vals), "fully_correct": stats.bootstrap_ci([v == 1.0 for v in vals]),
                  "unanswerable_declined": f"{unans[s][0]}/{unans[s][1]}"}
        print(s, out[s]["score"], out[s]["unanswerable_declined"])
    Path("experiments/results/h_manual_grading_test.json").write_text(json.dumps(
        {"grader": "Anuj (blind to system)", "n_rows": len(g), "systems": out}, indent=1))


if __name__ == "__main__":
    main()

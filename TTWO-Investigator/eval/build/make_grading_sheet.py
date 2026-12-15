"""Blind answer-grading sheet for Anuj (requirement 5: answer quality beyond automatic proxies).

Collects the final answers of the main systems on the 50 TEST questions, removes declines (scored
automatically as "declined") and answers to the 5 unanswerable questions (scored automatically: an
answer there is wrong), merges identical answers to the same question, shuffles with a fixed seed and
HIDES which system wrote each answer, so the grader cannot favour one. The key is kept in a separate file.
Run: python eval/build/make_grading_sheet.py   ->  eval/grading/grade_answers.csv + grading_key.json
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

R = Path("experiments/results")
OUT = Path("eval/grading")
SEED = 20261214


def declined(a: str) -> bool:
    a = (a or "").strip()
    return not a or a.upper().startswith("INSUFFICIENT") or "cannot answer" in a.lower()


def collect() -> list[tuple[str, str, str]]:
    src = []
    for t in ("gemma312b", "gemma34b"):
        for r in csv.DictReader(open(R / f"h_grading_sheet_test_{t}.csv")):
            if r["system"] in ("full", "basic_rag"):
                src.append((r["id"], f"old_full_system_{t}" if r["system"] == "full" else f"basic_rag_{t}", r["answer"]))
        for r in csv.DictReader(open(R / f"trigate_grading_sheet_test_{t}.csv")):
            src.append((r["id"], f"pipeline_trigate_{t}", r["shown"]))
        rows = json.load(open(R / f"agent_test_{t}_warm.json"))["rows"]
        rows = rows[next(iter(rows))] if isinstance(rows, dict) else rows
        src += [(r["id"], f"agent_warm_{t}", r["answer"]) for r in rows]
    return src


def main() -> None:
    qs = {q["id"]: q for q in map(json.loads, open("eval/drafts/queries_draft.jsonl")) if q["split"] == "test"}
    groups: dict[tuple[str, str], list[str]] = {}
    auto = []
    for qid, system, ans in collect():
        if declined(ans):
            auto.append({"id": qid, "system": system, "auto": "declined"})
        elif not qs[qid]["answerable"]:
            auto.append({"id": qid, "system": system, "auto": "answered_unanswerable"})
        else:
            groups.setdefault((qid, " ".join(ans.split())), []).append(system)
    items = sorted(groups.items())
    random.Random(SEED).shuffle(items)
    OUT.mkdir(parents=True, exist_ok=True)
    key = []
    with open(OUT / "grade_answers.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "question", "reference_answer", "system_answer", "grade (y / p / n)", "note (optional)"])
        for n, ((qid, ans), systems) in enumerate(items, 1):
            w.writerow([n, qs[qid]["query"], qs[qid]["reference_answer"], ans, "", ""])
            key.append({"row": n, "id": qid, "systems": systems})
    (OUT / "grading_key.json").write_text(json.dumps({"seed": SEED, "rows": key, "auto": auto}, indent=1))
    print(f"{len(items)} answers to grade; {len(auto)} scored automatically")


if __name__ == "__main__":
    main()

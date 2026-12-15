"""Section C/E: zero-shot NLI on the draft claim pairs (DRAFT labels; a first look, not a result).

Binary question: is the pair a GENUINE contradiction (label6 == contradiction) or not?
Systems: majority ("never a contradiction"), number-mismatch heuristic (any differing number ->
contradiction), NLI with threshold 0.5 on the symmetric contradiction probability.
The interesting number is the false-alarm rate on look-alike pairs (different period / scope /
entity / terminology), which a contradiction detector must NOT flag.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

from ttwo.nlu.nli import NLI_ID, NLI_REVISION, NLIModel

LOOKALIKE = {"different_period", "different_scope", "different_entity", "terminology"}


def numbers(s: str) -> set[str]:
    body = re.sub(r"^\([^)]*\)\s*", "", s)                      # ignore the (source, date) prefix
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", body)}


def evaluate(name, pred, pairs):
    gold = [p["label6"] == "contradiction" for p in pairs]
    tp = sum(g and q for g, q in zip(gold, pred)); fp = sum((not g) and q for g, q in zip(gold, pred))
    fn = sum(g and not q for g, q in zip(gold, pred))
    look = [q for p, q in zip(pairs, pred) if p["label6"] in LOOKALIKE]
    cons = [q for p, q in zip(pairs, pred) if p["label6"] == "consistent"]
    r = {"tp": tp, "fp": fp, "fn": fn, "precision": round(tp / (tp + fp), 3) if tp + fp else None,
         "recall": round(tp / (tp + fn), 3) if tp + fn else None,
         "false_alarms_on_lookalikes": f"{sum(look)}/{len(look)}", "false_alarms_on_consistent": f"{sum(cons)}/{len(cons)}"}
    print(f"{name:<26} P {r['precision']}  R {r['recall']}  TP/FP/FN {tp}/{fp}/{fn}  "
          f"flags look-alikes {r['false_alarms_on_lookalikes']}  flags consistent {r['false_alarms_on_consistent']}")
    return r


def main() -> int:
    pairs = [json.loads(l) for l in Path("eval/drafts/claim_pairs_draft.jsonl").read_text().splitlines()]
    nli = NLIModel()
    # Input format matters (found 2026-12-11): with a "(source, date)" prefix NLI treats the two
    # different dates as a conflict and flags almost every pair; the claim text alone is used.
    strip = lambda s: re.sub(r"^\([^)]*\)\s*", "", s)
    sc_prefix = nli.pair_scores([p["a"] for p in pairs], [p["b"] for p in pairs])
    sc = nli.pair_scores([strip(p["a"]) for p in pairs], [strip(p["b"]) for p in pairs])
    print(f"DRAFT zero-shot check on {len(pairs)} pairs {dict(Counter(p['label6'] for p in pairs))}")
    res = {"label": "DRAFT - labels not verified", "model": f"{NLI_ID}@{NLI_REVISION}", "n": len(pairs), "systems": {}}
    res["systems"]["majority_never"] = evaluate("majority (never)", [False] * len(pairs), pairs)
    res["systems"]["number_mismatch"] = evaluate("number mismatch heuristic", [numbers(p["a"]) != numbers(p["b"]) for p in pairs], pairs)
    res["systems"]["nli_0.5_with_prefix"] = evaluate("NLI >0.5, with prefix", [s["contradiction"] > 0.5 for s in sc_prefix], pairs)
    res["systems"]["nli_0.5"] = evaluate("NLI >0.5, claim only", [s["contradiction"] > 0.5 for s in sc], pairs)
    res["per_pair"] = [{"pair_id": p["pair_id"], "label6": p["label6"], "p_contradiction": round(s["contradiction"], 3),
                        "p_entailment": round(s["entailment"], 3)} for p, s in zip(pairs, sc)]
    print("\nper pair (sorted by NLI contradiction probability):")
    for r, p in sorted(zip(res["per_pair"], pairs), key=lambda x: -x[0]["p_contradiction"]):
        print(f"  {r['p_contradiction']:.2f}  {r['label6']:<16} {p['a'][:55]:<57} | {p['b'][:55]}")
    Path("experiments/results/DRAFT_c_nli_zeroshot.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

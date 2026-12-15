"""Section F: evaluate the claim verifier INDEPENDENTLY of the generator.

Test items (labels correct by construction, from the drafted reference answers and their gold
evidence passages): the reference answer = SUPPORTED claim; four perturbations = UNSUPPORTED:
  number      a stated number changed by +20%
  period      a quarter / fiscal year / month changed (Q2->Q3, 2027->2026, May->March)
  entity      a game / company / person / metric swapped for another of the same type
  direction   increase <-> decrease words swapped (grew/declined, above/below, beat/missed)
Systems: verifier (numbers + entities + periods + NLI), NLI only (entailment > 0.5), numbers only,
and an LLM self-check (gemma3:12b asked YES/NO: "Is the claim fully supported by the evidence?"),
the method the brief says is not sufficient on its own.
Draft safeguard as elsewhere: dev split only until the queries are checked.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from ttwo.evaluation import stats
from ttwo.generation.llm import OllamaLLM
from ttwo.ingest import entities as E
from ttwo.nlu.nli import NLIModel
from ttwo.verify.verifier import Verifier, _values

SWAP = {"Grand Theft Auto VI": "Red Dead Redemption 2", "GTA VI": "Red Dead Redemption 2", "GTA 6": "NBA 2K27",
        "Grand Theft Auto V": "Borderlands 4", "GTA V": "Borderlands 4", "NBA 2K27": "WWE 2K25", "Take-Two": "Ubisoft",
        "Lainie Goldstein": "Karl Slatoff", "Strauss Zelnick": "Karl Slatoff", "Net Bookings": "GAAP net revenue",
        "GAAP net revenue": "Net Bookings", "Rockstar Games": "Gearbox", "Sensor Tower": "Circana", "Embracer": "Tencent",
        "retail sales": "net revenue", "Delaware": "Texas"}
DIRECTION = [("increased", "decreased"), ("decreased", "increased"), ("grew", "declined"), ("declined", "grew"), ("rose", "fell"),
             ("fell", "rose"), ("up", "down"), ("down", "up"), ("above", "below"), ("below", "above"), ("beat", "missed"),
             ("higher", "lower"), ("lower", "higher"), ("growth", "decline"), ("slightly above", "slightly below")]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


def perturb_number(c, rng):
    nums = list(re.finditer(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?![\d])", c))
    nums = [m for m in nums if not re.fullmatch(r"20\d\d", m.group(1))]
    if not nums:
        return None
    m = rng.choice(nums)
    raw = m.group(1).replace(",", "")
    v = float(raw) * 1.2
    dec = len(raw.split(".")[1]) if "." in raw else 0
    new = f"{v:,.{dec}f}" if "," in m.group(1) else f"{v:.{dec}f}"
    return c[:m.start(1)] + new + c[m.end(1):] if new != m.group(1) else None


def perturb_period(c, rng):
    for pat, f in [(r"\bQ([1-4])\b", lambda m: f"Q{m.group(1) % 4 + 1 if False else (int(m.group(1)) % 4) + 1}"),
                   (r"\b(first|second|third|fourth)( fiscal)? quarter", lambda m: {"first": "second", "second": "third", "third": "fourth",
                                                                                   "fourth": "first"}[m.group(1)] + (m.group(2) or "") + " quarter"),
                   (r"\b(FY|fiscal (?:year )?)(20\d\d)\b", lambda m: m.group(1) + str(int(m.group(2)) - 1)),
                   (r"\b(" + "|".join(MONTHS) + r")\b", lambda m: MONTHS[(MONTHS.index(m.group(1)) + 2) % 12]),
                   (r"\b(202[4-7])\b", lambda m: str(int(m.group(1)) - 1))]:
        if re.search(pat, c):
            return re.sub(pat, f, c, count=1)
    return None


def perturb_entity(c, rng):
    for k in sorted(SWAP, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(k)}(?!\w)", c):
            return re.sub(rf"(?<!\w){re.escape(k)}(?!\w)", SWAP[k], c, count=1)
    return None


def perturb_direction(c, rng):
    for a, b in DIRECTION:
        if re.search(rf"\b{a}\b", c, re.I):
            return re.sub(rf"\b{a}\b", b, c, count=1, flags=re.I)
    return None


def llm_selfcheck(llm, claim, evidence):
    prompt = (f"Evidence:\n{evidence[:3500]}\n\nClaim: {claim}\n\nIs the claim fully supported by the evidence? "
              f"Answer with exactly one word: YES or NO.")
    r = llm.generate(prompt, max_tokens=3)
    return r["text"].strip().upper().startswith("YES"), r["seconds"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--allow-draft", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    a = ap.parse_args()
    qs = [json.loads(l) for l in Path("eval/drafts/queries_draft.jsonl").read_text().splitlines()]
    draft = any(q.get("status") != "checked" for q in qs)
    if draft and (not a.allow_draft or a.split == "test"):
        print("REFUSED: draft queries only with --allow-draft and only on the dev split")
        return 2
    rng = random.Random(0)
    chunks = {json.loads(l)["chunk_id"]: json.loads(l) for l in
              Path("data/snapshots/snap_2026-12-11b/processed/chunks_w200_o40.jsonl").read_text().splitlines()}
    items = []
    for q in qs:
        if q["split"] != a.split or not q["answerable"] or not q["evidence"]:
            continue
        ids = list(dict.fromkeys(c for e in q["evidence"] for c in e["chunks"]["chunks_w200_o40.jsonl"][:1]))
        passages = [chunks[c] for c in ids]
        # set A: the drafted reference answer (often a short note) and its perturbations
        # set B: the verbatim evidence quotes (real document sentences) and their perturbations
        claim_a = " ".join(q["reference_answer"].split(". ")[0:2]).rstrip(".") + "."
        sources = [("A", claim_a)] + [("B", " ".join(e["quote"].split())) for e in q["evidence"]
                                      if len(e["quote"].split()) >= 6][:2]
        for set_name, claim in sources:
            items.append({"qid": q["id"], "set": set_name, "kind": "original", "gold": "supported", "claim": claim, "passages": passages})
            for kind, fn in (("number", perturb_number), ("period", perturb_period), ("entity", perturb_entity), ("direction", perturb_direction)):
                p = fn(claim, rng)
                if p and p != claim:
                    items.append({"qid": q["id"], "set": set_name, "kind": kind, "gold": "unsupported", "claim": p, "passages": passages})
    matcher = E.GazetteerMatcher(E.load_gazetteer())
    nli = NLIModel()
    ver = Verifier(matcher, nli)
    llm = None if a.no_llm else OllamaLLM()
    preds = defaultdict(list)
    llm_secs = []
    for it in items:
        ev_texts = [ver.evidence_text(p) for p in it["passages"]]
        r = ver.check_claim(it["claim"], ev_texts)
        preds["verifier"].append(r.label.startswith("supported"))
        preds["nli_only"].append(r.entailment > 0.5)
        cv = _values(it["claim"])
        preds["numbers_only"].append(r.numbers_ok and bool(cv) or (not cv and r.entailment > 0.5))
        if llm:
            ok, sec = llm_selfcheck(llm, it["claim"], "\n".join(ev_texts))
            preds["llm_selfcheck"].append(ok)
            llm_secs.append(sec)
        it["verifier_detail"] = {"label": r.label, "missing": r.missing_numbers, "missing_entities": r.missing_entities,
                                 "entailment": r.entailment, "contradiction": r.contradiction}
    gold_bad = [it["gold"] == "unsupported" for it in items]
    label = "DRAFT (reference answers not yet checked by Anuj)" if draft else "result"
    print(f"{label} | split={a.split} | items {len(items)}: {dict(Counter((it['set'], it['kind']) for it in items))}")
    res = {"label": label, "n": len(items), "kinds": dict(Counter(it["kind"] for it in items)), "systems": {}}
    for set_filter in ("A", "B", "all"):
      print(f"--- set {set_filter} ({'reference-answer notes' if set_filter == 'A' else 'verbatim document sentences' if set_filter == 'B' else 'both'})")
      idx = [i for i, it in enumerate(items) if set_filter == "all" or it["set"] == set_filter]
      for name, p_all in preds.items():
        p = [p_all[i] for i in idx]
        sub = [items[i] for i in idx]
        gb = [gold_bad[i] for i in idx]
        flagged = [not x for x in p]
        tp = sum(f and g for f, g in zip(flagged, gb)); fp = sum(f and not g for f, g in zip(flagged, gb))
        fn = sum((not f) and g for f, g in zip(flagged, gb))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        by_kind = {k: f"{sum(fl for fl, it in zip(flagged, sub) if it['kind'] == k)}/{sum(it['kind'] == k for it in sub)}"
                   for k in ("number", "period", "entity", "direction")}
        false_alarm = f"{sum(fl for fl, it in zip(flagged, sub) if it['kind'] == 'original')}/{sum(it['kind'] == 'original' for it in sub)}"
        acc = stats.bootstrap_ci([float(fl == g) for fl, g in zip(flagged, gb)])
        res["systems"][f"{name}_{set_filter}"] = {"precision_flag": round(prec, 3), "recall_flag": round(rec, 3), "f1_flag": round(f1, 3),
                                                  "accuracy": acc, "caught_by_kind": by_kind, "false_alarms_on_correct": false_alarm}
        print(f"{name:<15} P {prec:.2f} R {rec:.2f} F1 {f1:.2f} | acc {acc['mean']:.2f} [{acc['lo']:.2f},{acc['hi']:.2f}]"
              f" | caught {by_kind} | false alarms {false_alarm}")
    for name, p in []:
        flagged = [not x for x in p]                         # flagged = judged NOT supported
        tp = sum(f and g for f, g in zip(flagged, gold_bad)); fp = sum(f and not g for f, g in zip(flagged, gold_bad))
        fn = sum((not f) and g for f, g in zip(flagged, gold_bad))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        by_kind = {k: f"{sum(fl for fl, it in zip(flagged, items) if it['kind'] == k)}/{sum(it['kind'] == k for it in items)}"
                   for k in ("number", "period", "entity", "direction")}
        false_alarm = f"{sum(fl for fl, it in zip(flagged, items) if it['kind'] == 'original')}/{sum(it['kind'] == 'original' for it in items)}"
        acc = stats.bootstrap_ci([float(fl == g) for fl, g in zip(flagged, gold_bad)])
        res["systems"][name] = {"precision_flag": round(prec, 3), "recall_flag": round(rec, 3), "f1_flag": round(f1, 3),
                                "accuracy": acc, "caught_by_kind": by_kind, "false_alarms_on_correct": false_alarm}
        print(f"{name:<15} flag-unsupported P {prec:.2f} R {rec:.2f} F1 {f1:.2f} | accuracy {acc['mean']:.2f} [{acc['lo']:.2f},{acc['hi']:.2f}]"
              f" | caught {by_kind} | false alarms on correct {false_alarm}")
    if llm_secs:
        res["llm_selfcheck_seconds_median"] = sorted(llm_secs)[len(llm_secs) // 2]
    res["items"] = [{k: v for k, v in it.items() if k != "passages"} for it in items]
    Path(f"experiments/results/{'DRAFT_' if draft else ''}f_verifier_{a.split}.json").write_text(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

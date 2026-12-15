"""Bank v2 = bank v1 + gold repairs + more questions (run once, after reading the 4B model's most confident 'errors').

Repairs (recorded in bank_v2_changes.json): the grader rejected right answers to a few text questions. ALIASES adds
other spellings of the same answer; DROPPED removes questions whose gold turned out vague or wrong. They were found by looking at
high-scoring answers graded wrong, so they can only raise measured accuracy a little; results without them are
reproducible from bank_v1.jsonl.
New items: all remaining xbrl facts (answerable, 1 in 8 with the evidence hidden) and more unanswerable questions.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter

from ttwo.gate import bank as B

ALIASES = {"Weta Workshop": ["Wētā Workshop", "Wētā"], "NASDAQ:TTWO": ["TTWO"], "NBA 2K series": ["NBA 2K"], "CSR Racing 3": ["CSR 3"], "NASDAQ Global Select Market": ["NASDAQ"]}
DROPPED = ["call its outlook", "'ZMC' refer to", "gaming franchise is Take-Two Interactive dependent", "How many colleagues does Take-Two", "cash and cash equivalents at March 31, 2025"]


def main():
    items = [json.loads(l) for l in (B.OUT / "bank_v1.jsonl").read_text().splitlines()]
    ch = {"aliases": [], "dropped": []}
    out = []
    for i in items:
        if i.get("source_chunk") and any(d in i["query"] for d in DROPPED):
            ch["dropped"].append([i["id"], i["query"]]); continue
        if i.get("source_chunk") and i["gold"]["text"] in ALIASES:
            i["gold"]["aliases"] = ALIASES[i["gold"]["text"]]; ch["aliases"].append([i["id"], i["gold"]])
        out.append(i)
    rng = random.Random(B.SEED + 1)
    chunks = [json.loads(l) for l in (B.SNAP / "chunks_w200_o40.jsonl").read_text().splitlines()]
    blob = "\n".join(c["text"] for c in chunks)
    ev, nums, _ = B.load_eval()
    evw = [B.words(q["query"]) | set(re.findall(r"\d+", q["query"])) for q in ev]
    have = {(i["group"], json.dumps(i["gold"])) for i in out}
    asked = {i["query"].lower() for i in out}
    new = [i for i in B.xbrl_items(chunks, rng) if not B.leaks(i, evw, nums) and (i["group"], json.dumps(i["gold"])) not in have]
    rng.shuffle(new)
    for i in new[: len(new) // 8]:
        i.update(removed=True, stratum="un_removed")
    new += [i for i in B.unanswerable(rng, 20, blob) if not B.leaks(i, evw, nums)]
    rng.shuffle(new)
    n = 1000
    for i in new:
        if i["query"].lower() in asked:
            continue
        asked.add(i["query"].lower()); i["id"] = f"B{n:04d}"; n += 1; out.append(i)
    (B.OUT / "bank.jsonl").write_text("\n".join(json.dumps(i, ensure_ascii=False) for i in out) + "\n")
    (B.OUT / "bank_v2_changes.json").write_text(json.dumps(ch, indent=1, ensure_ascii=False))
    st = {"n": len(out), "strata": dict(Counter(i["stratum"] for i in out)), "new": n - 1000, "repaired": len(ch["aliases"]), "dropped": len(ch["dropped"])}
    (B.OUT / "bank_stats.json").write_text(json.dumps(st, indent=1)); print(st)


if __name__ == "__main__":
    main()

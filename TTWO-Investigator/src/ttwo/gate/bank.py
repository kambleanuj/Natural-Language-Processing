"""TriGate calibration bank: questions with known answers, built WITHOUT any evaluation question.

Strata
  xbrl     GAAP figures from the SEC company-facts file (machine-readable, independent of our own
           extraction); kept only if the figure is printed somewhere in the corpus
  fact     non-GAAP figures (net bookings etc.) from our fact table, kept only if 2+ documents agree
  qa       question + verbatim answer span written by gemma3:12b from one passage (silver), kept only if
           the model finds the same answer again from that passage
  un_*     not answerable: future period, period before the corpus, other company, or gold_removed (a
           normal question, but every chunk that contains the answer is hidden from the retriever)
Leakage guard: an item is dropped if its gold number occurs in an evaluation answer or quote, if its source
chunk is evaluation evidence, or if its question is close to an evaluation question.
Split by group (measure / document / company), never by single question.
Run: python -m ttwo.gate.bank
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import requests

from ttwo.generation.llm import OLLAMA_URL
from ttwo.gate.grading import grade, parse_values, words
from ttwo.train.periodtwin_data import METRIC_NAMES, ORD, parse_period, period_phrasings

SNAP = Path("data/snapshots/snap_2026-12-11b/processed")
FACTS = Path("data/raw/sec/companyfacts_2026-12-10.json")
RELS = Path("data/processed/clean_v3/relations.jsonl")
OUT = Path("data/train/trigate")
EVAL = Path("eval/drafts/queries_draft.jsonl")
SEED = 20261213
LLM, URL = "gemma3:12b", OLLAMA_URL + "/api/generate"

CONCEPTS = {  # us-gaap concept -> wording
    "RevenueFromContractWithCustomerExcludingAssessedTax": "GAAP net revenue", "NetIncomeLoss": "GAAP net loss",
    "CostOfRevenue": "total cost of revenue", "GrossProfit": "gross profit", "OperatingExpenses": "total operating expenses",
    "OperatingIncomeLoss": "loss from operations", "ResearchAndDevelopmentExpenseSoftwareExcludingAcquiredInProcessCost": "research and development expense",
    "SellingAndMarketingExpense": "selling and marketing expense", "GeneralAndAdministrativeExpense": "general and administrative expense",
    "IncomeTaxExpenseBenefit": "income tax provision or benefit", "InterestExpenseDebt": "interest expense on debt",
    "ComprehensiveIncomeNetOfTax": "comprehensive loss", "DepreciationDepletionAndAmortization": "depreciation and amortization expense",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest": "loss before income taxes",
    "Assets": "total assets", "AssetsCurrent": "total current assets", "Liabilities": "total liabilities", "LiabilitiesCurrent": "total current liabilities",
    "StockholdersEquity": "total stockholders' equity", "CashAndCashEquivalentsAtCarryingValue": "cash and cash equivalents",
    "ShortTermInvestments": "short-term investments", "Goodwill": "goodwill", "AccountsReceivableNetCurrent": "accounts receivable, net",
    "AccountsPayableCurrent": "accounts payable", "LongTermDebtNoncurrent": "long-term debt, net", "PropertyPlantAndEquipmentNet": "fixed assets, net",
    "AccruedRoyaltiesCurrent": "accrued software development royalties", "ContractWithCustomerLiabilityCurrent": "current deferred revenue",
    "OperatingLeaseRightOfUseAsset": "right-of-use assets", "PrepaidExpenseAndOtherAssetsCurrent": "prepaid expenses and other current assets",
}
OTHER = ["Electronic Arts", "Ubisoft", "Capcom", "Square Enix", "CD Projekt", "Bandai Namco", "Konami", "Sega Sammy", "Krafton", "Nexon", "NCSoft", "Paradox Interactive"]


def fmt_m(v: float) -> str:
    return f"{abs(v) / 1e6:,.1f}"


def ask_templates(name: str, per: str, rng) -> str:
    return rng.choice([f"What was Take-Two's {name} in {per}?", f"How much {name} did Take-Two report for {per}?",
                       f"{name[0].upper() + name[1:]} of Take-Two for {per}?", f"Can you tell me Take-Two's {name} for {per}?"])


def xbrl_items(chunks, rng):
    from datetime import date
    G = json.loads(FACTS.read_text())["facts"]["us-gaap"]
    blob = "\n".join(c["text"] for c in chunks)
    items = []
    for con, name in CONCEPTS.items():
        vals = defaultdict(set)
        for x in G.get(con, {}).get("units", {}).get("USD", []):
            e = date.fromisoformat(x["end"])
            if x["end"] < "2023-06-01" or abs(x["val"]) < 1e7:
                continue
            fy = e.year + (1 if e.month > 3 else 0)
            q = {6: 1, 9: 2, 12: 3, 3: 4}.get(e.month)
            if "start" in x:
                days = (e - date.fromisoformat(x["start"])).days
                if 80 <= days <= 100 and q:
                    vals[("q", q, fy)].add(x["val"])
                elif 355 <= days <= 375 and e.month == 3:
                    vals[("y", None, fy)].add(x["val"])
            else:
                vals[("i", x["end"], None)].add(x["val"])
        for key, vs in vals.items():
            if not any(fmt_m(v) in blob for v in vs):
                continue
            nm = name
            if "loss" in name and max(vs) > 0:          # the sign changed in that period: use neutral wording
                nm = name.replace("GAAP net loss", "GAAP net income").replace("loss", "income")
            if key[0] == "i":
                d = date.fromisoformat(key[1])
                per = f"{d:%B} {d.day}, {d.year}"
                q = rng.choice([f"What was Take-Two's {nm} as of {per}?", f"How much {nm} did Take-Two have on {per}?"])
            else:
                per = rng.choice(period_phrasings(key[1], key[2]))
                q = ask_templates(nm, per, rng)
            items.append({"stratum": "xbrl", "query": q, "group": f"xbrl:{con}", "gold": {"type": "value", "unit": "USD", "values": sorted(vs)},
                          "hide": sorted({fmt_m(v) for v in vs})})
    return items


def fact_items(rng):
    g = defaultdict(list)
    for l in RELS.read_text().splitlines():
        r = json.loads(l)
        if r["relation"] != "metric_value" or r["kind"] not in ("level", "change_up", "change_down"):
            continue
        if r["subject"] != "org:take_two_interactive_software_inc" or r["metric"] in ("metric:gaap_net_revenue", "metric:net_loss", "metric:revenue_unspecified"):
            continue
        p = parse_period(r["period"])
        v = parse_values(r["value"])
        if not p or not v or r["metric"] not in METRIC_NAMES or (r["kind"] == "level" and not (v[0]["scaled"])):
            continue
        g[(r["metric"], p, r["kind"])].append((v[0]["value"], r["doc_id"], r["value"]))
    items = []
    for (m, p, kind), xs in g.items():
        votes = defaultdict(set)
        for v, d, _ in xs:
            votes[round(v, -7) if v > 1e8 else v].add(d)
        best = max(votes, key=lambda k: len(votes[k]))
        if len(votes[best]) < 2 or len(votes[best]) < 0.6 * len({d for _, d, _ in xs}):
            continue
        if kind != "level" and m == "metric:recurrent_consumer_spending":
            continue                # its change differs between the GAAP and the Net Bookings basis: ambiguous
        name, per = METRIC_NAMES[m][0], rng.choice(period_phrasings(*p))
        gold = sorted({v for v, _, _ in xs if (round(v, -7) if v > 1e8 else v) == best})
        q = ask_templates(name, per, rng) if kind == "level" else f"By what percentage did Take-Two's {name} change in {per}?"
        if kind != "level" and not any(parse_values(raw)[0]["kind"] == "PCT" for _, _, raw in xs):
            continue
        items.append({"stratum": "fact", "query": q, "group": f"fact:{m}:{p[1]}", "gold": {"type": "value", "unit": "USD" if kind == "level" else "PCT", "values": gold},
                      "hide": sorted({raw for _, _, raw in xs})})
    return items


QA_SCHEMA = {"type": "object", "properties": {"question": {"type": "string"}, "answer": {"type": "string"}}, "required": ["question", "answer"]}


def gen(prompt, fmt=None, temperature=0.0, n=160):
    r = requests.post(URL, timeout=300, json={"model": LLM, "prompt": prompt, "stream": False, **({"format": fmt} if fmt else {}),
                                              "options": {"temperature": temperature, "seed": 0, "num_ctx": 4096, "num_predict": n}})
    return r.json().get("response", "").strip()


def qa_items(chunks, rng, target, bad_chunks):
    cache = OUT / "qa_raw.jsonl"
    done = {json.loads(l)["chunk_id"]: json.loads(l) for l in cache.read_text().splitlines()} if cache.exists() else {}
    def prose(c):
        t = c["text"]
        return len(re.findall(r"\d", t)) < 0.06 * len(t) and len(t.split()) > 120 and c["chunk_id"] not in bad_chunks
    pools = defaultdict(list)
    for c in chunks:
        if prose(c):
            pools["news" if c.get("source_family") not in ("sec", "company_ir") else c["source_family"]].append(c)
    for p in pools.values():
        rng.shuffle(p)
    share = {"news": 0.5, "company_ir": 0.4, "sec": 0.4}
    items, per_doc = [], Counter()
    print("qa pools", {k: len(v) for k, v in pools.items()}, flush=True)
    with cache.open("a") as f:
        for fam, pool in pools.items():
            got = 0
            for c in pool:
                if got >= share.get(fam, 0) * target:
                    break
                if per_doc[c["doc_id"]] >= 6:
                    continue
                d = done.get(c["chunk_id"])
                if d is None:
                    head = f"{c['publisher']}, {c['published'][:10]}, {c['title']}"
                    raw = gen(f"Passage ({head}):\n\"\"\"\n{c['text']}\n\"\"\"\n\nWrite one question that a business analyst could ask WITHOUT seeing this passage, "
                              "and whose answer is a short phrase (1 to 10 words) copied exactly from the passage. The question must name the company, game, person or "
                              "period it is about, must have only one correct answer, and must not mention 'the passage', 'the article' or 'the text'.", QA_SCHEMA, 0.3)
                    try:
                        j = json.loads(raw)
                    except json.JSONDecodeError:
                        j = {"question": "", "answer": ""}
                    d = {"chunk_id": c["chunk_id"], **j, "again": ""}
                    if j.get("question") and j.get("answer", "").strip() and " ".join(j["answer"].split()).lower() in " ".join(c["text"].split()).lower():
                        d["again"] = gen(f"Passage ({head}):\n{c['text']}\n\nQuestion: {j['question']}\nAnswer with the shortest possible phrase:", n=40)
                    f.write(json.dumps(d, ensure_ascii=False) + "\n"); f.flush()
                q, ans = d.get("question", ""), d.get("answer", "").strip(" .\"'")
                if not d.get("again") or not 5 <= len(q.split()) <= 35 or not 1 <= len(ans.split()) <= 10 or re.search(r"(?i)passage|article|the text|according to the (document|author)", q):
                    continue
                it = {"stratum": "qa", "query": q, "group": f"doc:{c['doc_id']}", "gold": {"type": "text", "text": ans}, "hide": [ans], "source_chunk": c["chunk_id"], "family": fam}
                if (not words(ans) and not re.search(r"\d", ans)) or words(ans) and words(ans) <= words(q) or not grade(it, d["again"])["correct"]:
                    continue
                items.append(it); per_doc[c["doc_id"]] += 1; got += 1
    return items


def unanswerable(rng, n_each, blob):
    out = []
    names = list(CONCEPTS.values())[:14] + ["Net Bookings", "recurrent consumer spending"]
    fut = [(q, 2027) for q in (3, 4)] + [(q, 2028) for q in (1, 2, 3, 4)] + [(None, 2029), (None, 2030), (None, 2027)]
    past = [(q, y) for y in range(2012, 2020) for q in (1, 2, 3, 4, None)]
    for kind, pers in (("un_future", fut), ("un_past", past)):
        combos = [(n, p) for n in names for p in pers]
        for n, p in rng.sample(combos, n_each):
            out.append({"stratum": kind, "query": ask_templates(n, rng.choice(period_phrasings(*p)), rng), "group": f"{kind}:{n}", "gold": None})
    comps = [c for c in OTHER if len(re.findall(re.escape(c), blob)) <= 40]
    combos = [(c, n, p) for c in comps for n in ("net revenue", "operating income", "net bookings", "number of employees") for p in [(1, 2026), (2, 2026), (None, 2025), (None, 2026), (2, 2027)]]
    for c, n, p in rng.sample(combos, n_each):
        out.append({"stratum": "un_company", "query": f"What was {c}'s {n} in {rng.choice(period_phrasings(*p))}?", "group": f"un_company:{c}", "gold": None})
    return out


# Dropped after Claude read every generated question, BEFORE any system answered them: (a) still about a fact an
# evaluation question asks, (b) vague, i.e. several answers would be right.
CURATED_OUT = """expected release date for Grand Theft Auto VI|scheduled release date for Grand Theft Auto VI|fiscal year will Grand Theft Auto 6|
fiscal period will the Grand Theft Auto VI|development cost of GTA 6|declaring success regarding GTA 6|What is Take-Two's combination with|
refer to as its future business|data informs Take-Two|What products does Take-Two Interactive depend on|What date is referenced|
type of revenue does Take-Two Interactive recognize|financial measure does Take-Two Interactive's management believe|strategy for employee compensation|
presentation of Non-GAAP measures provides|totals of financial outlook|franchises saw a decrease|game significantly outperformed|non-GAAP measure does|
series is expected to see declines|scheduled for the end-year|call its own company|For what period did Take-Two|reception for Borderlands|
expected growth for NBA 2K|What is Rockstar continuing to support|What is expected to be a major|For what period will final data|convertible notes at December 31, 2025|
expectation for operating cash flow this Fiscal Year|expected Non-GAAP Adjusted|franchises drove Take-Two Interactive's Q2|FY27-29 release estimates|
increase in Take-Two Interactive's mobile revenue|What city will the Miami Heat|What date must be before|What is the conference call ID|conference ID is used|
What date is the offering|drove the increase in full game|developed NBA 2K27|console will Borderlands 4""".replace("\n", "").split("|")


def load_eval():
    qs = [json.loads(l) for l in EVAL.read_text().splitlines()]
    nums, chunks = set(), set()
    for q in qs:
        for t in [q["reference_answer"]] + [e["quote"] for e in q["evidence"]]:
            for v in parse_values(t):
                nums.add(round(v["value"], 4)); nums.add(float(v["raw"].replace(",", "")))
        for e in q["evidence"]:
            chunks |= set(e["chunks"]["chunks_w200_o40.jsonl"])
    return qs, nums, chunks


def leaks(it, qs, nums):
    if it["gold"] and it["gold"]["type"] == "value":
        for v in it["gold"]["values"]:
            if any(abs(abs(v) - n) <= 0.004 * abs(v) or (n >= 100 and abs(abs(v) / 1e6 - n) < 0.06) for n in nums if n > 100 or it["gold"]["unit"] == "PCT"):
                return True
    elif it["gold"]:
        gn = [float(v["raw"].replace(",", "")) for v in parse_values(it["gold"]["text"])]
        if any(x in nums and x > 10 for x in gn):
            return True
    w = words(it["query"]) | set(re.findall(r"\d+", it["query"]))
    return any(len(w & e) / len(w | e) >= 0.6 for e in qs)


def norm(t: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9.%]+", " ", t.lower()).split())


def text_leaks(it, ev) -> bool:
    """A text answer that also occurs in an evaluation answer or quote (same fact under other words), or a question
    that shares 60% of its content words with an evaluation question (in either direction)."""
    if it["gold"] and it["gold"]["type"] == "text":
        g = norm(it["gold"]["text"])
        g2 = " ".join(sorted(re.findall(r"\d[\d.]*", g)))
        for q in ev:
            t = norm(" ".join([q["reference_answer"]] + [e["quote"] for e in q["evidence"]]))
            if f" {g} " in f" {t} " or (g2 and set(g2.split()) <= set(re.findall(r"\d[\d.]*", t)) and len(g2) >= 3):
                return True
    w = words(it["query"]) - {"take-two", "take-two's", "interactive", "interactive's", "what", "how", "much", "did", "which", "when", "who"}
    for q in ev:
        e = words(q["query"]) - {"take-two", "take-two's", "interactive", "interactive's", "what", "how", "much", "did", "which", "when", "who"}
        if it["stratum"] == "qa" and w and e and len(w & e) / min(len(w), len(e)) >= 0.6 and len(w & e) >= 2:
            return True
    return False


def main():
    rng = random.Random(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    chunks = [json.loads(l) for l in (SNAP / "chunks_w200_o40.jsonl").read_text().splitlines()]
    blob = "\n".join(c["text"] for c in chunks)
    ev, nums, bad_chunks = load_eval()
    evw = [words(q["query"]) | set(re.findall(r"\d+", q["query"])) for q in ev]
    x, f = xbrl_items(chunks, rng), fact_items(rng)
    print("raw xbrl", len(x), "fact", len(f), flush=True)
    by = defaultdict(list)
    for i in x:
        if not leaks(i, evw, nums):
            by[i["group"]].append(i)
    x = [i for g in by.values() for i in rng.sample(g, min(len(g), 8))]
    f = [i for i in f if not leaks(i, evw, nums)]
    rng.shuffle(x)
    x = x[:250]
    qa, same = [], Counter()
    for i in qa_items(chunks, rng, 270, bad_chunks):
        if leaks(i, evw, nums) or text_leaks(i, ev) or same[norm(i["gold"]["text"])] >= 1:
            continue                                    # (also: one question per answer, e.g. the ticker symbol)
        if any(c.lower() in i["query"].lower() for c in CURATED_OUT):
            continue
        same[norm(i["gold"]["text"])] += 1
        qa.append(i)
    un = [i for i in unanswerable(rng, 32, blob) if not leaks(i, evw, nums)]
    # gold_removed: ordinary questions whose evidence is hidden; taken OUT of the answerable set (no duplicates)
    for pool, n in ((x, 25), (qa, 25)):
        for i in rng.sample(range(len(pool)), min(n, len(pool) // 5)):
            pool[i].update(removed=True, stratum="un_removed")
    items = x + f + qa + un
    rng.shuffle(items)
    seen, final = set(), []
    for i in items:
        if i["query"].lower() not in seen:
            seen.add(i["query"].lower()); final.append(i)
    for n, i in enumerate(final):
        i["id"] = f"B{n:04d}"
    (OUT / "bank.jsonl").write_text("\n".join(json.dumps(i, ensure_ascii=False) for i in final) + "\n")
    st = {"n": len(final), "strata": dict(Counter(i["stratum"] for i in final)), "groups": len({i["group"] for i in final}), "seed": SEED,
          "llm": LLM, "excluded_eval_questions": len(ev)}
    (OUT / "bank_stats.json").write_text(json.dumps(st, indent=1))
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()

"""PeriodTwin training data: (query, positive chunk, wrong-period twin chunks) built from our own corpus.

Idea (see reports/Improving TTWO Investigator beyond RAG.md, Proposal 1)
Take-Two re-issues the same documents every quarter with new periods and numbers, so almost every
chunk of a quarterly release has a "twin": the same paragraph in another quarter's release. For a
question that names a period, the twin is a guaranteed wrong answer (label known by construction),
which makes it the hardest possible negative for teaching the encoder to look at the period.

Steps
1. Metadata prefix: "Take-Two Interactive | 10-Q | Q2 FY2027 (Jul-Sep 2026) | published 2026-11-06".
2. Twin alignment: chunks of other periods whose text, with numbers and dates masked, has TF-IDF
   cosine >= TWIN_SIM. Chunks of the SAME period with that similarity are copies (an 8-K exhibit and
   the press release on the IR site) and count as additional positives, never as negatives.
3. Queries: deterministic templates from the extracted fact table (metric_value relations whose
   period is a fiscal quarter or year): several phrasings of the period, so the model cannot just
   match the string "Q2 FY2027". A claim variant names the value; only for those, a copy of the
   chunk with that value scaled (x1000 / x0.001) or shifted is used as an extra negative.
4. Pseudo-queries (inverse cloze: a sentence from a chunk -> its chunk) without a period, used only
   for the forgetting guard (distillation from the frozen model).
5. Split by fiscal period: HOLDOUT_PERIODS never appear in training (as query period or positive), so
   the held-out evaluation tests generalisation to a quarter the model never trained on.

No evaluation question is used anywhere here (rule: test questions never train or tune anything).
"""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

SNAP = Path("data/snapshots/snap_2026-12-11b/processed")
DERIVED = Path("data/processed/clean_v3")
OUT = Path("data/train/periodtwin")
TWIN_SIM = 0.85
HOLDOUT_PERIODS = {"Q3 FY2025"}
SEED = 20261211

QUARTER_MONTHS = {1: ("Apr", "Jun"), 2: ("Jul", "Sep"), 3: ("Oct", "Dec"), 4: ("Jan", "Mar")}
QUARTER_END = {1: "June 30", 2: "September 30", 3: "December 31", 4: "March 31"}
ORD = {1: "first", 2: "second", 3: "third", 4: "fourth"}
ANNUAL = {"10-K", "10-K/EX-21.1"}

METRIC_NAMES = {
    "metric:net_bookings": ["Net Bookings", "net bookings"],
    "metric:gaap_net_revenue": ["GAAP net revenue", "net revenue"],
    "metric:recurrent_consumer_spending": ["recurrent consumer spending", "RCS"],
    "metric:net_loss": ["GAAP net loss", "net loss"],
    "metric:net_income": ["net income"],
    "metric:earnings_per_share": ["earnings per share", "EPS"],
    "metric:operating_cash_flow": ["operating cash flow", "cash from operations"],
    "metric:adjusted_ebitda": ["adjusted EBITDA"],
    "metric:goodwill_impairment": ["goodwill impairment"],
    "metric:capital_expenditures": ["capital expenditures"],
}
USE_KINDS = {"level", "table_row", "guidance", "change_up", "change_down", "share"}


# ----------------------------------------------------------------------------- fiscal periods
def parse_period(text: str | None) -> tuple[int | None, int] | None:
    """Canonical (quarter or None, fiscal year) from the many ways filings write a period.

    Fiscal year ends March 31: 'three months ended September 30, 2026' -> (2, 2027);
    'fiscal year ending March 31, 2025' -> (None, 2025); 'Q2 FY2027' -> (2, 2027); 'FY25' -> (None, 2025).
    Six/nine-month periods are not single quarters and return None (skipped)."""
    if not text:
        return None
    t = text.lower()
    if re.search(r"\b(six|nine) months\b", t):
        return None
    m = re.search(r"\bq([1-4])\s*(?:fy|fiscal(?: year)?)?\s*'?(\d{2,4})\b", t)
    if m:
        y = int(m.group(2))
        return int(m.group(1)), 2000 + y if y < 100 else y
    m = re.search(r"\b(first|second|third|fourth)\b[^.]{0,25}quarter[^.]{0,15}?(?:fy|fiscal(?: year)?)\s*'?(\d{2,4})", t)
    if m:
        y = int(m.group(2))
        return {"first": 1, "second": 2, "third": 3, "fourth": 4}[m.group(1)], 2000 + y if y < 100 else y
    m = re.search(r"three months ended (june|september|december|march) 3[01],? (\d{4})", t)
    if m:
        q = {"june": 1, "september": 2, "december": 3, "march": 4}[m.group(1)]
        y = int(m.group(2))
        return q, y + 1 if q in (1, 2, 3) else y
    m = re.search(r"(?:fiscal )?year end(?:ed|ing) march 31,? (\d{4})", t)
    if m:
        return None, int(m.group(1))
    m = re.search(r"\b(?:fy|fiscal(?: year)?)\s*'?(\d{2,4})\b", t)
    if m:
        y = int(m.group(1))
        return None, 2000 + y if y < 100 else y
    return None


def period_label(q: int | None, fy: int) -> str:
    return f"Q{q} FY{fy}" if q else f"FY{fy}"


def period_span(q: int | None, fy: int) -> str:
    if q is None:
        return f"Apr {fy - 1}-Mar {fy}"
    a, b = QUARTER_MONTHS[q]
    y = fy if q == 4 else fy - 1
    return f"{a}-{b} {y}"


def period_phrasings(q: int | None, fy: int) -> list[str]:
    """Several surface forms, so the encoder learns the period, not one string."""
    if q is None:
        return [f"fiscal {fy}", f"FY{fy}", f"fiscal year {fy}", f"the fiscal year ended March 31, {fy}"]
    y_end = fy if q == 4 else fy - 1
    return [f"Q{q} FY{fy}", f"Q{q} fiscal {fy}", f"the {ORD[q]} quarter of fiscal {fy}",
            f"fiscal {ORD[q]} quarter {fy}", f"the three months ended {QUARTER_END[q]}, {y_end}"]


def chunk_period(c: dict) -> tuple[int | None, int] | None:
    rp = c.get("reported_period")
    if not rp:
        return None
    p = parse_period(rp)
    if p and c.get("doc_type") in ANNUAL and p[0] == 4:
        return None, p[1]                    # a 10-K reports the whole fiscal year
    return p


def meta_prefix(c: dict) -> str:
    """Metadata header put in front of the chunk text before embedding (Yousuf et al., ECIR 2026)."""
    parts = ["Take-Two Interactive", c.get("doc_type") or c.get("source_type") or "document"]
    p = chunk_period(c)
    if p:
        parts.append(f"{period_label(*p)} ({period_span(*p)})")
    if c.get("published"):
        parts.append(f"published {c['published'][:10]}")
    return " | ".join(parts) + "\n"


# ----------------------------------------------------------------------------- twins
_NUM = re.compile(r"[$€£]?\d[\d,.]*%?")
_DATE = re.compile(r"\b(january|february|march|april|may|june|july|august|september|october|november|december|"
                   r"first|second|third|fourth|fiscal|q[1-4]|fy\d*)\b", re.I)


def mask(text: str) -> str:
    return _DATE.sub(" ", _NUM.sub(" ", text.lower()))


def find_twins(chunks: list[dict]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """twins[cid]: same text, other period (negatives). copies[cid]: same text, same period (positives)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    idx = [i for i, c in enumerate(chunks) if chunk_period(c)]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    X = vec.fit_transform([mask(chunks[i]["text"]) for i in idx])
    S = (X @ X.T).tocsr()
    twins, copies = defaultdict(list), defaultdict(list)
    for a, i in enumerate(idx):
        row = S.getrow(a)
        for b, s in zip(row.indices, row.data):
            if b == a or s < TWIN_SIM:
                continue
            ci, cj = chunks[i], chunks[idx[b]]
            if chunk_period(ci) == chunk_period(cj):
                copies[ci["chunk_id"]].append(cj["chunk_id"])
            else:
                twins[ci["chunk_id"]].append(cj["chunk_id"])
    return dict(twins), dict(copies)


# ----------------------------------------------------------------------------- number perturbation
def perturb_value(text: str, value: str, rng: random.Random) -> str | None:
    """Copy of text with `value` changed: scale swap (billion<->million) or a shifted figure."""
    if value not in text:
        return None
    if re.search(r"billion", value, re.I):
        new = value.replace("billion", "million")
    elif re.search(r"million", value, re.I):
        new = value.replace("million", "billion")
    else:
        m = re.search(r"\d+(?:\.\d+)?", value.replace(",", ""))
        if not m:
            return None
        x = float(m.group(0))
        y = x * rng.choice([0.5, 0.8, 1.25, 2.0, 10.0])
        fmt = f"{y:.{len(m.group(0).split('.')[1]) if '.' in m.group(0) else 0}f}"
        new = value.replace(m.group(0), fmt) if m.group(0) in value else None
        if not new or new == value:
            return None
    return text.replace(value, new, 1)


# ----------------------------------------------------------------------------- queries
def fact_queries(rel: dict, rng: random.Random) -> list[tuple[str, bool]]:
    """(query, names_value) pairs for one fact."""
    p = parse_period(rel["period"])
    names = METRIC_NAMES.get(rel["metric"])
    if not p or not names:
        return []
    phr = period_phrasings(*p)
    out = []
    for per in rng.sample(phr, min(2, len(phr))):
        name = rng.choice(names)
        if rel["kind"] == "guidance":
            out.append((rng.choice([f"What {name} outlook did Take-Two give for {per}?",
                                    f"Take-Two {name} guidance for {per}"]), False))
        elif rel["kind"] in ("change_up", "change_down"):
            out.append((rng.choice([f"How did {name} change in {per}?",
                                    f"By how much did Take-Two's {name} grow or decline in {per}?"]), False))
        elif rel["kind"] == "share":
            out.append((f"What share of Take-Two's results did {name} represent in {per}?", False))
        else:
            out.append((rng.choice([f"What was Take-Two's {name} in {per}?",
                                    f"{name} reported for {per}",
                                    f"How much {name} did Take-Two report for {per}?"]), False))
    if rel["kind"] in ("level", "table_row") and re.fullmatch(r"\$\s?\d[\d,.]*(?: (?:million|billion))?", rel["value"].strip()):
        out.append((f"Was Take-Two's {rng.choice(names)} {rel['value']} in {rng.choice(phr)}?", True))
    return out


def chunk_for_span(chunks_by_doc: dict[str, list[dict]], doc_id: str, start: int) -> dict | None:
    for c in chunks_by_doc.get(doc_id, []):
        if c["char_start"] <= start < c["char_end"]:
            return c
    return None


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if 12 <= len(s.split()) <= 40]


def build(chunk_file: str = "chunks_w200_o40.jsonl", max_per_chunk: int = 6) -> dict:
    rng = random.Random(SEED)
    chunks = [json.loads(l) for l in (SNAP / chunk_file).read_text(encoding="utf-8").splitlines()]
    by_id = {c["chunk_id"]: c for c in chunks}
    by_doc = defaultdict(list)
    for c in chunks:
        by_doc[c["doc_id"]].append(c)
    twins, copies = find_twins(chunks)
    rels = [json.loads(l) for l in (DERIVED / "relations.jsonl").read_text(encoding="utf-8").splitlines()]

    per_chunk = defaultdict(int)
    examples = []
    for r in rels:
        if r["relation"] != "metric_value" or r["kind"] not in USE_KINDS:
            continue
        if r["kind"] == "table_row" and re.search(r"six months|nine months|outlook|guidance", r["evidence"], re.I):
            continue                          # multi-quarter or forecast tables: period of the row is unclear
        c = chunk_for_span(by_doc, r["doc_id"], r["sentence"][0])
        if c is None or not chunk_period(c) or c["chunk_id"] not in twins:
            continue                          # only chunks that HAVE a wrong-period twin
        fp = parse_period(r["period"])
        cp = chunk_period(c)
        # the fact's own period must be the chunk's reporting period (a Q2 release also states the
        # prior-year quarter; those facts would make the twin a correct answer)
        if fp is None or (fp != cp and not (r["kind"] == "guidance")):
            continue
        if per_chunk[c["chunk_id"]] >= max_per_chunk:
            continue
        qper = period_label(*fp)
        for q, names_value in fact_queries(r, rng):
            pos = [c["chunk_id"]] + copies.get(c["chunk_id"], [])
            # a LATER release repeats this figure as its prior-year comparison column, so a twin that
            # contains the value is (partly) a correct answer: drop it as a negative
            val = r["value"].strip()
            neg = [t for t in twins[c["chunk_id"]] if period_label(*chunk_period(by_id[t])) != qper
                   and not (len(val) >= 3 and val in by_id[t]["text"])]
            if not neg:
                continue
            ex = {"query": q, "query_period": qper, "chunk_period": period_label(*cp), "kind": r["kind"],
                  "pos": pos, "twin_negs": neg, "num_neg_text": None, "source_fact": r["evidence"][:200]}
            if names_value:
                ex["num_neg_text"] = perturb_value(c["text"], r["value"], rng)
                if ex["num_neg_text"] is None:
                    continue
            examples.append(ex)
            per_chunk[c["chunk_id"]] += 1

    # pseudo-queries for the forgetting guard: sentences from any chunk, no period named
    pseudo = []
    for c in rng.sample(chunks, len(chunks)):
        ss = [s for s in sentences(c["text"]) if not parse_period(s)]
        if ss:
            pseudo.append({"query": rng.choice(ss), "pos": [c["chunk_id"]], "period": c.get("reported_period")})

    def held(ex_period: str | None, pos: list[str]) -> bool:
        return ex_period in HOLDOUT_PERIODS or any(by_id[p].get("reported_period") in HOLDOUT_PERIODS for p in pos)

    train = [e for e in examples if not held(e["query_period"], e["pos"])]
    test = [e for e in examples if e["query_period"] in HOLDOUT_PERIODS]
    ptrain = [e for e in pseudo if e["period"] not in HOLDOUT_PERIODS]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in [("train", train), ("heldout", test), ("pseudo", ptrain)]:
        (OUT / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    stats = {"chunks": len(chunks), "chunks_with_period": sum(1 for c in chunks if chunk_period(c)),
             "chunks_with_twin": len(twins), "chunks_with_copy": len(copies), "twin_sim": TWIN_SIM,
             "examples": len(examples), "train": len(train), "heldout": len(test), "pseudo_train": len(ptrain),
             "claim_queries_train": sum(1 for e in train if e["num_neg_text"]),
             "holdout_periods": sorted(HOLDOUT_PERIODS), "seed": SEED,
             "mean_twins_per_chunk": round(float(np.mean([len(v) for v in twins.values()])), 2)}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))
    return stats


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))

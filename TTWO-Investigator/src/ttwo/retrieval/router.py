"""Query router: decides, per query, which retrievers to use and how much to trust each.

Brief, section B: "a mechanism that automatically selects or combines approaches according to
query characteristics". This first version is RULE-BASED and fully explainable: it reads
features of the query and returns weights plus the reasons, shown in the UI. Section C trains a
query-intent classifier to replace the hand-made rules (compared against them).

Query features -> effect
  exact      quoted phrase, form/exhibit code (10-Q, EX-99.1), dollar amount, product code
             -> BM25 weight up, LSA down (exact words matter, paraphrases do not)
  semantic   why / how / explain / impact / reason / strategy, or no named entity at all
             -> LSA weight up
  relation   who is / CEO / subsidiary / owns / develops / studio / label, or 2+ entities
             -> structured (entity/relation) retriever weight up
  metric     a known metric (net bookings, revenue, EPS) -> structured retriever up
  temporal   a period or date -> filter chunks by time (soft: falls back if too few remain);
             "latest" -> newest first; "over time / changed / delays" -> keep all periods

Fusion: reciprocal rank fusion (Cormack et al. 2009):
    RRF(d) = Σ_r  w_r / (60 + rank_r(d))
Ranks, not raw scores, are combined, because BM25 scores (unbounded) and cosines (−1..1) are
not on the same scale. 60 is the standard constant: it damps the difference between rank 1
and rank 2 so that one retriever cannot dominate.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ttwo.ingest import entities as E
from ttwo.retrieval.temporal import TimeConstraint, parse_query_time

RRF_K = 60

_EXACT = re.compile(r"\"[^\"]+\"|“[^”]+”|\b(?:10-k|10-q|8-k|ex-\d+(?:\.\d+)?|item \d\.\d\d)\b|\$\s?\d", re.I)
_SEMANTIC = re.compile(r"(?i)\b(why|how|explain\w*|impact\w*|reason\w*|strateg\w*|effect\w*|cause\w*|risk\w*|"
                       r"compare\w*|difference|mean\w*|affect\w*)\b")
_RELATION = re.compile(r"(?i)\b(who|ceo|cfo|president|chairman|founder|subsidiar\w*|owns?|owned|acquir\w*|"
                       r"develop\w*|studio\w*|label\w*|publish\w*|relationship|parent|belongs?)\b")
_ROLE = re.compile(r"(?i)\b(who|ceo|cfo|president|chairman|founder)\b")
_RELEASE = re.compile(r"(?i)\b(release\w*|launch\w*|delay\w*|come out|coming out|ship\w*|date)\b")


@dataclass
class Plan:
    weights: dict[str, float]
    entities: set[str] = field(default_factory=set)
    metrics: set[str] = field(default_factory=set)
    time: TimeConstraint = field(default_factory=TimeConstraint)
    want_relation: str | None = None
    period_text: str | None = None
    expanded_query: str = ""
    role: str | None = None
    reasons: list[str] = field(default_factory=list)
    features: dict = field(default_factory=dict)


def plan(query: str, matcher: E.GazetteerMatcher) -> Plan:
    ents = matcher.find(query)
    ent_ids = {e.entity_id for e in ents if e.type != "METRIC"}
    metrics = {e.entity_id for e in ents if e.type == "METRIC"}
    t = parse_query_time(query)
    feats = {"exact": bool(_EXACT.search(query)), "semantic": bool(_SEMANTIC.search(query)),
             "relation": bool(_RELATION.search(query)) or len(ent_ids) >= 2, "metric": bool(metrics),
             "temporal": not t.empty(), "n_entities": len(ent_ids)}
    # Starting weights: NOT tuned yet (to be tuned on a dev split of the evaluation queries,
    # never on the test split). Dense embeddings are the main semantic signal; LSA is kept as
    # a weaker, fully explainable second one.
    w = {"bm25": 1.0, "dense": 1.0, "lsa": 0.5, "structured": 1.0 if (ent_ids or metrics) else 0.0}
    reasons = []
    if feats["exact"]:
        w["bm25"] += 1.0
        w["dense"] -= 0.25
        w["lsa"] -= 0.5
        reasons.append("exact terms/codes/amounts in the query -> lexical BM25 weighted up")
    if feats["semantic"] or not ent_ids:
        w["dense"] += 0.5
        w["lsa"] += 0.25
        reasons.append("explanatory wording or no known entity -> semantic retrievers (dense, LSA) weighted up")
    want = None
    if feats["relation"]:
        w["structured"] += 1.0
        want = "has_role" if _ROLE.search(query) else None
        reasons.append("relationship wording or several entities -> entity/relation retriever weighted up")
    if _RELEASE.search(query) and any(i.startswith("game:") for i in ent_ids):
        want = "release_date"
        w["structured"] += 0.5
        reasons.append("release/delay question about a game -> release_date facts used")
    if feats["metric"]:
        w["structured"] += 1.0
        reasons.append("a financial metric is named -> metric facts used")
    if feats["temporal"]:
        reasons.append(f"time constraint {t.text or ''}{' latest' if t.latest else ''}"
                       f"{' timeline' if t.timeline else ''} -> time filter / ordering")
    period_text = f"Q{t.quarter}" if t.quarter else (f"FY{t.fiscal_year}" if t.fiscal_year else None)
    # Query expansion for the word-based retrievers: documents write periods out in words
    # ("second quarter of fiscal year 2027"), questions often use codes ("Q2 FY2027").
    extra = []
    if t.quarter:
        extra.append(f"{['first', 'second', 'third', 'fourth'][t.quarter - 1]} quarter")
    if t.fiscal_year:
        extra.append(f"fiscal {t.fiscal_year} fiscal year {t.fiscal_year}")
    role = normalise_role(query)
    if role:
        extra.append(ROLE_WORDS[role])
    if extra:
        reasons.append(f"query expanded with: {'; '.join(extra)}")
    return Plan({k: max(0.0, v) for k, v in w.items()}, ent_ids, metrics, t, want, period_text,
                (query + " " + " ".join(extra)).strip(), role, reasons, feats)


ROLE_WORDS = {"ceo": "chief executive officer", "cfo": "chief financial officer", "president": "president",
              "chairman": "chairman", "founder": "founder co-founder", "coo": "chief operating officer"}


def normalise_role(text: str) -> str | None:
    tl = text.lower()
    for key, pat in (("cfo", r"\bcfo\b|chief financial officer"), ("ceo", r"\bceo\b|chief executive officer"),
                     ("coo", r"\bcoo\b|chief operating officer"), ("founder", r"founder"),
                     ("chairman", r"chairman"), ("president", r"\bpresident\b")):
        if re.search(pat, tl):
            return key
    return None


_ORD_Q = {"first": "Q1", "second": "Q2", "third": "Q3", "fourth": "Q4"}


def normalise_period(text: str | None) -> set[str]:
    """{"Q2", "FY2027"} from "Q2 FY2027", "Fiscal second quarter", "second quarter of fiscal 2027"."""
    if not text:
        return set()
    tl = text.lower()
    out = set()
    m = re.search(r"\bq([1-4])\b", tl) or re.search(r"\b(first|second|third|fourth)\b[^.]{0,20}quarter", tl)
    if m:
        out.add(f"Q{m.group(1)}" if m.group(1).isdigit() else _ORD_Q[m.group(1)])
    m = re.search(r"(?:fy|fiscal(?: year)?)\s*'?(\d{2,4})", tl)
    if m:
        y = int(m.group(1))
        out.add(f"FY{2000 + y if y < 100 else y}")
    return out


def rrf(rankings: dict[str, list[str]], weights: dict[str, float], k: int = RRF_K) -> list[tuple[str, float]]:
    score: dict[str, float] = {}
    for name, ids in rankings.items():
        w = weights.get(name, 0.0)
        if w <= 0:
            continue
        for rank, cid in enumerate(ids, 1):
            score[cid] = score.get(cid, 0.0) + w / (k + rank)
    return sorted(score.items(), key=lambda x: -x[1])

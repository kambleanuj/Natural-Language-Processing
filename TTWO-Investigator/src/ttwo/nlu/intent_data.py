"""Silver training data for the query-intent classifier (section C, task "intent classification").

Why a classifier: the router (section B) needs to know what KIND of question it gets, to weight
lexical / semantic / structured retrieval and to decide whether several retrieval steps are
needed. Hand-written rules miss paraphrases ("When will it come out?" has no "release" word);
a fine-tuned encoder generalises from examples.

Intents (7):
  exact_lookup        a specific fact or document detail (address, score, code, count)
  numeric_metric      a financial metric for a period ("net bookings in Q2 FY27")
  temporal            when / how something changed over time / timeline
  relationship        who / owns / subsidiary / develops / role
  semantic_explain    why / how / what explains / what drove
  comparison_multi    compare two things, a gap, "did X meet Y" (needs several pieces of evidence)
  contradiction_check do sources agree / which figure is right / conflicting reports

Data: SILVER (CLAUDE.md rule 4). Generated from templates written by Claude, with slots filled
from the gazetteer (games, metrics, people) and period/date variants. Labels come from the
template, so they are correct by construction but the WORDING is narrower than real questions;
that is why the model is also tested on the real evaluation questions (out-of-distribution).
The evaluation questions are NEVER used for training; near-duplicates of them are removed
(`leakage_filter`). Ten templates that Claude had (unintentionally) phrased almost like
evaluation questions were rewritten on 2026-12-11 before any training run.
"""
from __future__ import annotations

import random
import re

INTENTS = ["exact_lookup", "numeric_metric", "temporal", "relationship", "semantic_explain",
           "comparison_multi", "contradiction_check"]

SLOTS = {
    "GAME": ["GTA VI", "Grand Theft Auto VI", "GTA 6", "Red Dead Redemption 2", "NBA 2K26", "NBA 2K27", "Borderlands 4",
             "Mafia: The Old Country", "Civilization VII", "WWE 2K25", "Toon Blast", "Match Factory!", "Color Block Jam",
             "Judas", "TopSpin 2K25", "Grand Theft Auto V", "Empires & Puzzles", "Words With Friends"],
    "METRIC": ["net bookings", "Net Bookings", "GAAP net revenue", "net revenue", "revenue", "recurrent consumer spending",
               "RCS", "net loss", "GAAP net loss", "earnings per share", "EPS", "operating cash flow", "adjusted EBITDA",
               "goodwill impairment", "mobile net bookings", "digital net bookings"],
    "PERIOD": ["Q1 FY2025", "Q2 FY2025", "Q3 FY2025", "Q4 FY2025", "Q1 FY2026", "Q2 FY2026", "Q3 FY2026", "Q4 FY2026",
               "Q1 FY2027", "Q2 FY2027", "Q2 FY27", "Q3 FY26", "the second quarter of fiscal 2027",
               "the first quarter of fiscal year 2026", "fiscal 2025", "fiscal year 2026", "FY2027", "the fourth quarter of fiscal 2026",
               "last quarter", "the most recent quarter", "fiscal 2024"],
    "LABEL": ["Rockstar Games", "2K", "Zynga", "Gearbox", "Firaxis", "Ghost Story Games", "Hangar 13", "Visual Concepts",
              "Nordeus", "Socialpoint", "Rollic", "Cat Daddy Games"],
    "ROLE": ["CEO", "CFO", "President", "Chairman", "chief financial officer", "chief executive officer", "co-founder"],
    "PERSON": ["Strauss Zelnick", "Karl Slatoff", "Lainie Goldstein", "Sam Houser", "Dan Houser"],
    "COMPANY": ["Take-Two", "Take-Two Interactive", "TTWO", "Rockstar", "Zynga"],
    "SOURCE": ["Sensor Tower", "Circana", "Newzoo", "analysts", "Reuters", "a news outlet", "the press", "Wall Street",
               "GamesIndustry.biz", "Variety", "a crypto news site", "Bloomberg"],
    "DATE": ["May 2025", "November 2025", "November 2026", "2024", "2025", "August 2026", "early 2026", "December 2026"],
    "CODE": ["10-K", "10-Q", "8-K", "Exhibit 99.1", "Exhibit 21.1", "Item 2.02", "the earnings release", "the proxy statement"],
    "PLATFORM": ["PS5", "PlayStation 5", "Xbox Series X|S", "PC", "Nintendo Switch 2", "mobile"],
    "PLACE": ["Delaware", "the United Kingdom", "Serbia", "Turkey", "Finland", "Canada"],
}

TEMPLATES = {
    "exact_lookup": [
        "Which review site rated {GAME} highest?", "In which city is {COMPANY} based?",
        "How many people work in {COMPANY}'s development studios?", "What does {CODE} say about {GAME}?",
        "Which platforms is {GAME} available on?", "What is the ticker symbol of {COMPANY}?",
        "When does {COMPANY}'s fiscal year end?", "Find the {CODE} filed in {DATE}.",
        "What is the price of {GAME} Standard Edition?", "Show me the exact wording about {GAME} in {CODE}.",
        "Who audits {COMPANY}'s financial statements?", "What time was the {PERIOD} earnings call?",
        "How many units did {GAME} sell in its first week?", "Quote the risk factor about {GAME} delays.",
        "Which exchange is {COMPANY} listed on?", "What is the file number on {COMPANY}'s {CODE}?",
        "List the {PLATFORM} games {LABEL} released in {DATE}.", "What frame rate does {GAME} run at on {PLATFORM}?",
        "How big is the {GAME} download on {PLATFORM}?", "What was the opening sentence of {CODE} for {PERIOD}?",
    ],
    "numeric_metric": [
        "What were {COMPANY}'s {METRIC} in {PERIOD}?", "How much {METRIC} did {COMPANY} report for {PERIOD}?",
        "{METRIC} {PERIOD}?", "Give me {PERIOD} {METRIC}.", "What was {METRIC} for {PERIOD} in dollars?",
        "By what percentage did {METRIC} change in {PERIOD}?", "What {METRIC} guidance was given for {PERIOD}?",
        "How large was the {METRIC} in {PERIOD}?", "Report the {METRIC} figure for {PERIOD}.",
        "What did {COMPANY} expect {METRIC} to be in {PERIOD}?", "How much did {LABEL} contribute to {METRIC} in {PERIOD}?",
        "What share of {METRIC} came from {PLATFORM} in {PERIOD}?", "What was {COMPANY}'s {METRIC} per share in {PERIOD}?",
        "Did {METRIC} grow or decline in {PERIOD}, and by how much?", "{COMPANY} {METRIC} {PERIOD} number",
        "What was the year-over-year growth of {METRIC} in {PERIOD}?", "How much capital expenditure is planned for {PERIOD}?",
        "What was the {METRIC} outlook for {PERIOD}?", "Tell me the {METRIC} result for {PERIOD}.",
        "What was the total {METRIC} for {PERIOD}?",
    ],
    "temporal": [
        "When will {GAME} be released?", "When was {GAME} delayed?", "Trace the history of {GAME}'s launch plans.",
        "When did {COMPANY} first announce {GAME}?", "What is the timeline of {GAME} delays?",
        "When did {LABEL} release {GAME}?", "How many times has {GAME} been postponed?",
        "When is {GAME} coming out on {PLATFORM}?", "What happened to {GAME} in {DATE}?",
        "How has {METRIC} evolved over the last few years?", "When did {COMPANY} report results for {PERIOD}?",
        "What was the latest news about {GAME}?", "Since {DATE}, how has {GAME}'s launch date moved?",
        "When did development of {GAME} start?", "What changed for {GAME} between {DATE} and {DATE}?",
        "When did {COMPANY} complete the acquisition of {LABEL}?", "In which month did {GAME} launch?",
        "What is the current release date of {GAME}?", "How did headcount at {COMPANY} develop over time?",
        "When was the {GAME} release window first given?",
    ],
    "relationship": [
        "Who is the {ROLE} of {COMPANY}?", "Who runs {LABEL}?", "Which company owns {LABEL}?",
        "Which label publishes {GAME}?", "Who developed {GAME}?", "Is {LABEL} a subsidiary of {COMPANY}?",
        "List the {COMPANY} companies registered in {PLACE}.", "What is {PERSON}'s role at {COMPANY}?",
        "Which studio is behind {GAME}?", "Who is {PERSON}?", "What is the relationship between {LABEL} and {COMPANY}?",
        "From whom did {COMPANY} buy {LABEL}?", "Which games does {LABEL} make?", "Who leads {COMPANY}'s finance team?",
        "Where is {LABEL} incorporated?", "Which parent company does {LABEL} belong to?",
        "Who founded {LABEL}?", "Which {COMPANY} label handles mobile games?", "Who signs {COMPANY}'s {CODE}?",
        "What companies has {COMPANY} acquired?",
    ],
    "semantic_explain": [
        "Why was {GAME} delayed?", "What explains the drop in {METRIC} in {PERIOD}?", "Why did {GAME} miss expectations?",
        "How does {COMPANY} explain the change in {METRIC}?", "What drove {METRIC} growth in {PERIOD}?",
        "Why did {COMPANY}'s stock fall after the {GAME} news?", "What are the main risks for {GAME}'s launch?",
        "How does {SOURCE} estimate game sales?", "What strategy does {COMPANY} have for {PLATFORM}?",
        "Why does {COMPANY} use net bookings instead of revenue?", "What reasons did {PERSON} give for the delay?",
        "How did the {GAME} delay affect other publishers?", "What is the impact of {GAME} on {COMPANY}'s outlook?",
        "Explain why {METRIC} declined.", "What caused the goodwill impairment?", "How does {LABEL} make money?",
        "What does recurrent consumer spending mean?", "Why was {PERIOD} weaker than the year before?",
        "How did players react to {GAME}?", "What effect did a crowded release window have on {GAME}?",
    ],
    "comparison_multi": [
        "How does {GAME}'s launch compare with {GAME}'s?", "Was the {PERIOD} {METRIC} inside the range {COMPANY} had forecast?",
        "What is the gap between {COMPANY}'s figure and {SOURCE}'s estimate for {GAME}?",
        "Compare {METRIC} in {PERIOD} with {PERIOD}.", "How much higher was {METRIC} in {PERIOD} than in {PERIOD}?",
        "Which sold more, {GAME} or {GAME}?", "How did the final {METRIC} compare with the earlier outlook for {PERIOD}?",
        "Was {GAME} bigger than {GAME} on day one?", "By how much did {SOURCE}'s number differ from {COMPANY}'s?",
        "How do {LABEL} and {LABEL} compare in {METRIC}?", "Is {METRIC} in {PERIOD} above or below the prior year?",
        "What is the difference between {PLATFORM} and {PLATFORM} sales of {GAME}?",
        "Did the {PERIOD} result beat the {PERIOD} guidance range?", "Rank {GAME}, {GAME} and {GAME} by sales.",
        "How many times larger is {GAME}'s first day than {GAME}'s?", "Combine the {CODE} and news reports to estimate {GAME} sales.",
        "Compare the stock reaction to the {DATE} and {DATE} delays.", "How did headcount differ between {PERIOD} and {PERIOD}?",
        "Which quarter had higher {METRIC}, {PERIOD} or {PERIOD}?", "What changed between the {PERIOD} and {PERIOD} outlooks?",
    ],
    "contradiction_check": [
        "Do sources agree on {GAME}'s day-one sales?", "Is the {METRIC} figure reported by {SOURCE} correct?",
        "Why do {SOURCE} and {COMPANY} report different numbers for {GAME}?", "Which is right about {METRIC} in {PERIOD}: {SOURCE} or {COMPANY}?",
        "Two articles give different {METRIC} changes for {PERIOD}; which is it?", "Are there conflicting reports about {GAME}'s release date?",
        "{SOURCE} says one thing and {COMPANY} another about {METRIC} — who is right?", "Is the sales total {SOURCE} quoted for {GAME} accurate?",
        "Check whether {SOURCE}'s claim about {GAME} matches the filing.", "Do the news reports contradict the {CODE}?",
        "Was the date of the {PERIOD} earnings call reported correctly by {SOURCE}?", "Is {SOURCE}'s {METRIC} number a mistake?",
        "One headline says {COMPANY} beat, another says it missed in {PERIOD}; explain.", "Which outlets got the {GAME} delay date wrong?",
        "Does {SOURCE} confuse retail sales with revenue for {GAME}?", "Are {SOURCE} and {SOURCE} consistent about {METRIC}?",
        "Do the reported {METRIC} percentages for {PERIOD} conflict?", "Verify {SOURCE}'s statement about {GAME} pre-orders.",
        "Is the {METRIC} in the press release the same as in {SOURCE}'s article?", "Reports disagree on the share price move after {PERIOD}; why?",
    ],
}


def fill(template: str, rng: random.Random) -> str:
    def rep(m):
        return rng.choice(SLOTS[m.group(1)])
    return re.sub(r"\{(\w+)\}", rep, template)


def generate(n_per_intent: int = 250, seed: int = 0) -> list[dict]:
    """n_per_intent unique questions per intent; each records its template id (for a split by
    template, so the test set has templates the model never saw)."""
    rng = random.Random(seed)
    out = []
    for intent in INTENTS:
        seen = set()
        tries = 0
        while len(seen) < n_per_intent and tries < n_per_intent * 50:
            tries += 1
            t_id = rng.randrange(len(TEMPLATES[intent]))
            q = fill(TEMPLATES[intent][t_id], rng)
            if q in seen:
                continue
            seen.add(q)
            out.append({"text": q, "label": intent, "template": f"{intent}:{t_id}"})
    return out


def _char_ngrams(s: str, n: int = 4) -> set[str]:
    s = re.sub(r"\s+", " ", s.lower())
    return {s[i:i + n] for i in range(max(1, len(s) - n + 1))}


def leakage_filter(train: list[dict], eval_queries: list[str], threshold: float = 0.6) -> tuple[list[dict], list[dict]]:
    """Drop training questions whose character-4-gram Jaccard with ANY evaluation question is
    >= threshold (near-copies would let the model memorise test wording)."""
    eval_grams = [_char_ngrams(q) for q in eval_queries]
    kept, dropped = [], []
    for r in train:
        g = _char_ngrams(r["text"])
        sim = max((len(g & e) / len(g | e) for e in eval_grams), default=0.0)
        (dropped if sim >= threshold else kept).append({**r, "max_eval_sim": round(sim, 3)})
    return kept, dropped


EVAL_TYPE_TO_INTENT = {"numeric": "numeric_metric", "exact": "exact_lookup", "relationship": "relationship",
                       "temporal": "temporal", "semantic": "semantic_explain", "multi_hop": "comparison_multi",
                       "contradiction": "contradiction_check"}


# ---------------------------------------------------------------- rule baseline (from the router)
_R = {
    "contradiction_check": r"\b(agree|conflict\w*|contradict\w*|correct|right|true|mistake|wrong|consistent|verify|"
                           r"disagree|accurate|confus\w*)\b|\bor\b.*\?",
    "comparison_multi": r"\b(compare\w*|comparison|gap|difference|differ|higher|lower|more than|bigger|larger|versus|vs\.?|"
                        r"rank|meet|beat|above or below|inside the range|combine)\b",
    "relationship": r"\b(who|owns?|owned|subsidiar\w*|parent|label|studio|develop\w*|publish\w*|founded|acquired|"
                    r"registered|incorporated|belong\w*|role)\b",
    "temporal": r"\b(when|timeline|history|over time|delay\w*|postpon\w*|release date|launch date|since|month|latest|current)\b",
    "semantic_explain": r"\b(why|explain\w*|reason\w*|cause\w*|drove|impact|effect|how does|how did|mean|strategy|risk\w*)\b",
    "numeric_metric": r"\b(net bookings|revenue|rcs|recurrent consumer spending|net loss|eps|earnings per share|ebitda|"
                      r"cash flow|impairment|capital expenditure|guidance|outlook|percentage|how much)\b",
}


def rule_intent(q: str) -> str:
    """Keyword rules in priority order; the baseline the fine-tuned model must beat."""
    ql = q.lower()
    for intent in ("contradiction_check", "comparison_multi", "relationship", "semantic_explain", "temporal", "numeric_metric"):
        if re.search(_R[intent], ql):
            return intent
    return "exact_lookup"

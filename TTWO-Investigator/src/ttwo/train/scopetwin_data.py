"""ScopeTwin-NLI training data: statement pairs labelled with WHY they differ (silver labels).

Proposal 2 of `reports/Improving TTWO Investigator beyond RAG.md`, reduced to what our corpus supports.

Idea in one line: two financial statements whose numbers differ are usually NOT a contradiction;
the model should say which slot differs (period, source/entity, scope, metric name) and call
"contradiction" only when everything lines up and the value still disagrees.

Anchors are REAL corpus sentences (not table rows) that contain a known metric (gazetteer) and a
$ or % value. For each anchor we make pairs of two kinds:
  natural pairs  (two real sentences)       different_period: same metric, another fiscal period, same
                                            wording up to 2 words ("For the three months ended ..., net
                                            revenue increased by $X ...")
                 Natural consistent / terminology / scope pairs were tried and DROPPED after reading
                 samples: matching by metric + value or magnitude paired unrelated sentences.
  edited pairs   (real sentence vs an edited copy of itself = a "counterfactual twin")
                                            consistent: value rewritten without changing it ($1.35 billion -> $1,350 million)
                                            contradiction: value changed beyond rounding, x1000 scale slip, or direction flipped
                                            different_period: period phrase swapped (value usually changed too)
                                            terminology: Net Bookings <-> GAAP net revenue <-> revenue
                                            different_scope: a studio/series qualifier added, or an unrelated measure named
                                            different_entity: restated as a third-party/analyst estimate
                                            unrelated: paired with a random non-financial sentence
Edited pairs of one anchor form a GROUP; the training loss compares group members
(counterfactual-consistency term).

Leakage rules: sentences used by the blind pairs (eval/blind/claim_pairs_blind_meta.jsonl: only
doc ids and character spans are read, never the text or labels) and by the draft pairs' evidence
are excluded. Split by fiscal period: anchors from Q3 FY2025 form the held-out set and no training
pair touches a Q3 FY2025 sentence.

Slot tags come from the symbolic fact extractor (`ttwo.evidence.claims.build_fact`), i.e. exactly
what is available at inference time, never from the gold label.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from ttwo.evidence.claims import REVENUE_FAMILY, build_fact
from ttwo.ingest import entities as E
from ttwo.train.periodtwin_data import ORD, parse_period, period_label, period_phrasings

SNAP_DOCS = Path("data/snapshots/snap_2026-12-11b/processed/docs.jsonl")
OUT = Path("data/train/scopetwin")
HOLDOUT = {"Q3 FY2025"}
SEED = 20261212
LABELS = ["consistent", "contradiction", "different_period", "different_entity", "different_scope", "terminology", "unrelated"]

METRIC_SURFACE = {"metric:net_bookings": ["Net Bookings", "net bookings"],
                  "metric:gaap_net_revenue": ["GAAP net revenue", "net revenue"],
                  "metric:revenue_unspecified": ["revenue"]}
METRIC_RX = re.compile(r"\b(GAAP net revenues?|[Nn]et [Bb]ookings|[Nn]et revenues?|[Rr]evenues?)\b")
UNRELATED_MEASURES = ["operating cash flow", "capital expenditures", "net loss", "adjusted EBITDA"]
SCOPE_QUALIFIERS = ["Zynga's ", "Rockstar Games' ", "the Grand Theft Auto series' ", "2K's ", "NBA 2K's "]
ESTIMATE_FRAMES = ["Analysts had estimated that {s}", "According to Sensor Tower estimates, {s}",
                   "Wall Street analysts expected that {s}", "Third-party trackers estimate that {s}"]
DIRECTION_FLIPS = [("increased", "decreased"), ("decreased", "increased"), ("grew", "declined"), ("declined", "grew"),
                   ("rose", "fell"), ("fell", "rose"), ("up", "down"), ("down", "up"), ("higher", "lower"), ("lower", "higher")]
NUM_RX = re.compile(r"\d[\d,]*(?:\.\d+)?")


# ----------------------------------------------------------------------------- helpers
def sentences_with_spans(text: str):
    # a sentence ends at . ! ? followed by whitespace and an upper-case letter / bullet, or at a line
    # blank line / bullet (PDF text breaks lines mid-sentence); a decimal point ("$1.35") is not followed by whitespace, so it does not end a sentence
    start = 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z\"“•●(])|\n\s*\n|\n(?=\s*[•●▪])", text):
        raw = text[start:m.start()]
        s = " ".join(raw.split()).lstrip("•●▪- ")
        if 8 <= len(s.split()) <= 60:
            yield start + (len(raw) - len(raw.lstrip())), m.start(), s
        start = m.end()


def masked_tokens(s: str) -> set[str]:
    """Word set with numbers, dates and period words removed: 'same sentence shape' test for natural pairs."""
    s = re.sub(r"\d[\d,]*(?:\.\d+)?", " ", s.lower())
    s = re.sub(r"\b(first|second|third|fourth|quarter|fiscal|fy\w*|q[1-4]|three|six|nine|twelve|months|ended|ending|"
               r"january|february|march|april|may|june|july|august|september|october|november|december)\b", " ", s)
    s = re.sub(r"\b(increased|decreased|increase|decrease|grew|declined|rose|fell|up|down|higher|lower)\b", " ", s)
    return {w for w in re.findall(r"[a-z]{2,}", s)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def fmt_like(orig: str, value: float) -> str:
    """Write `value` with the same decimals and thousands separator as the number string `orig`."""
    dec = len(orig.split(".")[1]) if "." in orig else 0
    s = f"{value:,.{dec}f}" if "," in orig or value >= 10000 and "," in orig else f"{value:.{dec}f}"
    return s


def tolerance(numstr: str) -> float:
    return 0.5 * 10 ** -(len(numstr.split(".")[1]) if "." in numstr else 0)


def doc_meta(d: dict, family: str | None = None) -> dict:
    return {"published": d["published"], "publisher": d["publisher"],
            "source_family": family or d["norm"]["source_family"], "reported_period": d["norm"].get("reported_period")}


def sentence_period(s: str, d: dict) -> tuple | None:
    for v in E.find_values(s):
        if v.type == "FISCAL_PERIOD" and (p := parse_period(v.text)):
            return p
    return parse_period(d["norm"].get("reported_period")) if d["norm"].get("reported_period") else None


def other_period(p: tuple, rng: random.Random) -> tuple:
    q, fy = p
    while True:
        cand = (None if q is None else rng.randint(1, 4), rng.choice([2024, 2025, 2026, 2027]))
        if cand != p and period_label(*cand) not in HOLDOUT:
            return cand


# ----------------------------------------------------------------------------- edits
def edit_value(s: str, rng: random.Random, mode: str) -> str | None:
    """mode: 'same' (rewrite without changing the value) or 'change' (beyond rounding)."""
    vals = [v for v in E.find_values(s) if v.type in ("MONEY", "PERCENT")]
    if not vals:
        return None
    v = rng.choice(vals)
    m = NUM_RX.search(v.text)
    if not m:
        return None
    numstr = m.group(0)
    x = float(numstr.replace(",", ""))
    a, b = v.start + m.start(), v.start + m.end()
    if mode == "same":
        low = v.text.lower()
        if v.type == "MONEY" and "billion" in low and x < 100:
            new = f"{x * 1000:,.{max(0, len(numstr.split('.')[1]) - 3 if '.' in numstr else 0)}f}"
            return s[:v.start] + v.text.replace(numstr, new).replace("billion", "million") + s[v.end:]
        if v.type == "PERCENT" and "%" in v.text:
            return s[:v.start] + v.text.replace("%", " percent").replace("  ", " ") + s[v.end:]
        if v.type == "MONEY" and "million" in low and x >= 1000:
            return s[:v.start] + v.text.replace(numstr, f"{x / 1000:g}").replace("million", "billion") + s[v.end:]
        return None
    # change: x1000 scale slip (only where a scale word exists) or a relative change >> rounding
    if v.type == "MONEY" and rng.random() < 0.2 and re.search(r"billion|million", v.text, re.I):
        swap = {"billion": "million", "million": "billion"}
        word = re.search(r"billion|million", v.text, re.I).group(0)
        return s[:v.start] + v.text.replace(word, swap[word.lower()]) + s[v.end:]
    for _ in range(20):
        f = rng.choice([rng.uniform(0.6, 0.92), rng.uniform(1.08, 1.5)])
        nx = x * f
        if abs(nx - x) > 3 * tolerance(numstr) and fmt_like(numstr, nx) != numstr:
            return s[:a] + fmt_like(numstr, nx) + s[b:]
    return None


def flip_direction(s: str, rng: random.Random) -> str | None:
    opts = [(w, r) for w, r in DIRECTION_FLIPS if re.search(rf"\b{w}\b", s)]
    if not opts or not re.search(r"%|percent", s):
        return None
    w, r = rng.choice(opts)
    return re.sub(rf"\b{w}\b", r, s, count=1)


def edit_period(s: str, p: tuple, rng: random.Random) -> str:
    q = other_period(p, rng)
    phrase = rng.choice(period_phrasings(*q))
    for v in E.find_values(s):
        if v.type == "FISCAL_PERIOD" and parse_period(v.text):
            pre = s[:v.start]
            if pre.lower().endswith("the ") and phrase.startswith("the "):
                phrase = phrase[4:]
            return pre + phrase + s[v.end:]
    return f"In {phrase}, {s[0].lower()}{s[1:]}" if not s[:2].isupper() else f"In {phrase}, {s}"


def edit_metric_name(s: str, metric: str, rng: random.Random) -> str | None:
    m = METRIC_RX.search(s)
    if not m or metric not in METRIC_SURFACE:
        return None
    sib = rng.choice([k for k in METRIC_SURFACE if k != metric])
    return s[:m.start()] + rng.choice(METRIC_SURFACE[sib]) + s[m.end():]


def edit_scope(s: str, rng: random.Random) -> str | None:
    m = METRIC_RX.search(s) or re.search(r"\b(recurrent consumer spending|RCS)\b", s)
    if not m:
        return None
    if rng.random() < 0.5:
        return s[:m.start()] + rng.choice(SCOPE_QUALIFIERS) + m.group(0)[0].lower() + m.group(0)[1:] + s[m.end():]
    return s[:m.start()] + rng.choice(UNRELATED_MEASURES) + s[m.end():]


def edit_entity(s: str, rng: random.Random) -> str:
    s2 = edit_value(s, rng, "change") if rng.random() < 0.7 else None
    s2 = s2 or s
    return rng.choice(ESTIMATE_FRAMES).format(s=s2[0].lower() + s2[1:] if not s2[:2].isupper() else s2)


# ----------------------------------------------------------------------------- claim-style restatements
FLIP_DIR = {"rose": "fell", "fell": "rose", "grew": "declined", "declined": "grew", "increased": "decreased",
            "decreased": "increased", "up": "down", "down": "up"}
DIR_NORMAL = {"increase": "increased", "increased": "increased", "grew": "grew", "growth": "grew", "rose": "rose", "up": "up",
              "higher": "rose", "decrease": "decreased", "decreased": "decreased", "declined": "declined", "decline": "declined",
              "fell": "fell", "down": "down", "lower": "fell"}
CLAIM_TEMPLATES = {
    "level": ["Take-Two's {m} was {v} in {p}.", "Take-Two reported {m} of {v} for {p}.", "{P}: {m} came in at {v}.",
              "{M} totaled {v} in {p}, the company said.", "In {p}, Take-Two posted {m} of {v}."],
    "change": ["Take-Two's {m} {d} {v} in {p}.", "{M} {d} {v} in {p}.", "{P}: {m} {d} {v}.",
               "In {p}, {m} {d} {v}, Take-Two said."],
}


def claim_slots(x: dict, rng: random.Random) -> dict | None:
    """Pick the anchor's metric mention and the value that follows it; None if unclear."""
    s = x["text"]
    m = METRIC_RX.search(s) or re.search(r"\b(recurrent consumer spending|RCS|net loss|GAAP net loss|net income|"
                                         r"earnings per share|operating cash flow|adjusted EBITDA|capital expenditures)\b", s, re.I)
    if not m:
        return None
    vals = [v for v in E.find_values(s[m.end():]) if v.type in ("MONEY", "PERCENT")]
    if not vals:
        return None
    v = vals[0]
    if re.search(r"(?i)(increase|decrease|change|offset|impact|effect) (?:in|of|on)\s+$", s[max(0, m.start() - 25):m.start()]) \
            or re.match(r"\s*(from|related|attributable|due)\b", s[m.end() + v.end:]):
        return None                      # a change amount or a component, not the metric's level
    between = s[m.end():m.end() + v.start].lower()
    if re.search(r"compared|prior|last year|guidance|outlook|expect", between) or len(between.split()) > 8:
        return None
    d = next((DIR_NORMAL[w] for w in re.findall(r"[a-z]+", between) if w in DIR_NORMAL), None)
    if v.type == "PERCENT" and not d:
        return None                      # a bare share ("84% of net revenue") is not a level claim
    if v.type == "MONEY" and d:
        d = None if rng.random() < 0.5 else d
    return {"metric": m.group(0), "value": v.text, "dir": d, "period": rng.choice(period_phrasings(*x["p"])),
            "qual": "", "frame": None, "tmpl": rng.randrange(5)}


def render_claim(sl: dict) -> str:
    kind = "change" if sl["dir"] else "level"
    tm = CLAIM_TEMPLATES[kind][sl["tmpl"] % len(CLAIM_TEMPLATES[kind])]
    metric = (sl["qual"] + sl["metric"][0].lower() + sl["metric"][1:]) if sl["qual"] else sl["metric"]
    v = sl["value"] if not sl["dir"] or sl["value"].startswith("$") else sl["value"]
    if sl["dir"] in ("up", "down"):
        tm = tm.replace("{d} {v}", "was {d} {v}")
    s = tm.format(m=metric, M=metric[0].upper() + metric[1:], v=v, d=sl["dir"] or "", p=sl["period"],
                  P=sl["period"][0].upper() + sl["period"][1:])
    if sl["frame"]:
        s = sl["frame"].format(s=s[0].lower() + s[1:] if not s[:2].isupper() else s)
    return s


# ----------------------------------------------------------------------------- build
def load_excluded() -> dict[str, list[tuple[int, int]]]:
    ex = defaultdict(list)
    for l in Path("eval/blind/claim_pairs_blind_meta.jsonl").read_text().splitlines():
        m = json.loads(l)
        for side in ("a", "b"):
            ex[m[side]["doc_id"]].append(tuple(m[side]["sentence"]))
    for l in Path("eval/drafts/queries_draft.jsonl").read_text().splitlines():
        for e in json.loads(l).get("evidence", []):
            if e.get("doc_id") and e.get("span"):
                ex[e["doc_id"]].append(tuple(e["span"]))
    return ex


def build(max_train_anchors: int = 2200) -> dict:
    rng = random.Random(SEED)
    docs = [json.loads(l) for l in SNAP_DOCS.read_text(encoding="utf-8").splitlines()]
    by_id = {d["doc_id"]: d for d in docs}
    matcher = E.GazetteerMatcher(E.load_gazetteer())
    excluded = load_excluded()
    overlaps = lambda did, a, b: any(a < y and x < b for x, y in excluded.get(did, []))

    anchors, plain = [], []          # plain: sentences without $/% (for 'unrelated')
    n_excl = 0
    for d in docs:
        for a, b, s in sentences_with_spans(d["text"]):
            if overlaps(d["doc_id"], a, b):
                n_excl += 1
                continue
            if not re.search(r"\$|%|percent", s):
                if 10 <= len(s.split()) <= 35 and not re.search(r"\d{2,}", s):
                    plain.append((d["doc_id"], s))
                continue
            ents = E.extract_entities(s, matcher)
            metrics = [e.entity_id for e in ents if e.type == "METRIC"]
            vals = [e for e in ents if e.type in ("MONEY", "PERCENT")]
            nums = len(re.findall(r"\d[\d,]*(?:\.\d+)?", s))
            if not metrics or not vals or len(s) > 400 or len(vals) > 4 or nums > 8:
                continue                      # table rows are not statements
            p = sentence_period(s, d)
            if not p:
                continue
            anchors.append({"doc_id": d["doc_id"], "span": [a, b], "text": s, "metric": metrics[0],
                            "period": period_label(*p), "p": p,
                            "values": {e.entity_id for e in vals}, "toks": masked_tokens(s),
                            "money": [float(e.entity_id.split()[1]) for e in vals if e.type == "MONEY"]})
    rng.shuffle(anchors)
    print(f"anchors {len(anchors)}, plain sentences {len(plain)}, excluded (blind/draft) sentences {n_excl}")

    idx_mp = defaultdict(list)       # (metric, period) -> anchors
    idx_m = defaultdict(list)
    idx_dp = defaultdict(list)       # (doc, period) -> anchors
    for x in anchors:
        idx_mp[(x["metric"], x["period"])].append(x)
        idx_m[x["metric"]].append(x)
        idx_dp[(x["doc_id"], x["period"])].append(x)

    fact_cache = {}

    def side(x_doc: str, span, text: str, family: str | None = None, standalone: bool = False) -> dict:
        d = by_id[x_doc]
        key = (x_doc, tuple(span), text, family, standalone)
        if key not in fact_cache:
            a, b = span
            ctx = text if standalone else d["text"][max(0, a - 300):a] + text + d["text"][b:b + 300]
            f = build_fact(text, ctx, doc_meta(d, family), matcher)
            fact_cache[key] = {"text": text, "doc_id": x_doc, "publisher": d["publisher"], "published": d["published"][:10],
                               "family": family or d["norm"]["source_family"], "fact": f.as_dict()}
        return fact_cache[key]

    def pair(label, x, b_side, group, kind):
        a_side = side(x["doc_id"], x["span"], x["text"])
        sides = [a_side, b_side] if rng.random() < 0.5 else [b_side, a_side]
        return {"label": label, "a": sides[0], "b": sides[1], "group": group, "kind": kind,
                "anchor_period": x["period"], "anchor_slot": "a" if sides[0] is a_side else "b"}

    train, heldout = [], []
    n_train_anchors = 0
    for gi, x in enumerate(anchors):
        held = x["period"] in HOLDOUT
        if not held:
            if n_train_anchors >= max_train_anchors:
                continue
            n_train_anchors += 1
        out = heldout if held else train
        ok = lambda y: (y["period"] in HOLDOUT) == held      # never mix held-out sentences into training
        g = f"g{gi}"
        # ---- edited twins (one group). 75%: anchor vs a short claim-style restatement of its fact,
        # with ONE slot edited (the model must compare slots, not spot a near-copy). 25%: anchor vs an
        # edited copy of itself. (Copy-only edits taught the model "different wording = not the same";
        # found on the dev pairs, 2026-12-12.)
        slots = claim_slots(x, rng) if rng.random() < 0.75 else None
        if slots:
            C = lambda **kw: side(x["doc_id"], x["span"], render_claim({**slots, **kw}), family=kw.pop("_fam", "news"), standalone=True)
            same = edit_value(slots["value"], rng, "same")
            out.append(pair("consistent", x, C(value=same or slots["value"]), g, "claim"))
            ch = edit_value(slots["value"], rng, "change")
            if slots["dir"] and rng.random() < 0.3:
                out.append(pair("contradiction", x, C(dir=FLIP_DIR[slots["dir"]]), g, "claim"))
            elif ch:
                out.append(pair("contradiction", x, C(value=ch), g, "claim"))
            vq = lambda pr: (edit_value(slots["value"], rng, "change") or slots["value"]) if rng.random() < pr else slots["value"]
            out.append(pair("different_period", x, C(period=rng.choice(period_phrasings(*other_period(x["p"], rng))), value=vq(0.7)), g, "claim"))
            if x["metric"] in METRIC_SURFACE:
                sib = rng.choice([k for k in METRIC_SURFACE if k != x["metric"]])
                out.append(pair("terminology", x, C(metric=rng.choice(METRIC_SURFACE[sib]), value=vq(0.6)), g, "claim"))
            if rng.random() < 0.5:
                out.append(pair("different_scope", x, C(qual=rng.choice(SCOPE_QUALIFIERS)), g, "claim"))
            else:
                out.append(pair("different_scope", x, C(metric=rng.choice(UNRELATED_MEASURES), value=vq(0.6)), g, "claim"))
            out.append(pair("different_entity", x, C(frame=rng.choice(ESTIMATE_FRAMES), value=vq(0.7)), g, "claim"))
        else:
            e = edit_value(x["text"], rng, "same")
            if e and e != x["text"]:
                out.append(pair("consistent", x, side(x["doc_id"], x["span"], e), g, "edit"))
            e = flip_direction(x["text"], rng) if rng.random() < 0.25 else None
            e = e or edit_value(x["text"], rng, "change")
            if e and e != x["text"]:
                out.append(pair("contradiction", x, side(x["doc_id"], x["span"], e), g, "edit"))
            e = edit_period(x["text"], x["p"], rng)
            if rng.random() < 0.7:
                e = edit_value(e, rng, "change") or e
            out.append(pair("different_period", x, side(x["doc_id"], x["span"], e), g, "edit"))
            e = edit_metric_name(x["text"], x["metric"], rng)
            if e and e != x["text"]:
                if rng.random() < 0.6:
                    e = edit_value(e, rng, "change") or e
                out.append(pair("terminology", x, side(x["doc_id"], x["span"], e), g, "edit"))
            e = edit_scope(x["text"], rng)
            if e and e != x["text"]:
                if rng.random() < 0.6:
                    e = edit_value(e, rng, "change") or e
                out.append(pair("different_scope", x, side(x["doc_id"], x["span"], e), g, "edit"))
            out.append(pair("different_entity", x, side(x["doc_id"], x["span"], edit_entity(x["text"], rng), family="news"), g, "edit"))
        pd, ps = rng.choice(plain)
        out.append(pair("unrelated", x, side(pd, [0, 0], ps), g, "edit"))
        # ---- natural partners (real sentence pairs)
        sim = lambda y, th: jaccard(x["toks"], y["toks"]) >= th
        per = [y for y in idx_m[x["metric"]] if y["period"] != x["period"] and not (y["values"] & x["values"]) and ok(y)
               and len(x["toks"] ^ y["toks"]) <= 2]           # same wording up to 2 words
        if per:
            y = rng.choice(per)
            out.append(pair("different_period", x, side(y["doc_id"], y["span"], y["text"]), g + "n", "natural"))

    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("heldout", heldout)):
        (OUT / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    stats = {"seed": SEED, "holdout_periods": sorted(HOLDOUT), "anchors": len(anchors), "train_anchors": n_train_anchors,
             "excluded_blind_or_draft_sentences": n_excl,
             "train": len(train), "heldout": len(heldout),
             "train_labels": Counter(r["label"] for r in train), "heldout_labels": Counter(r["label"] for r in heldout),
             "train_kinds": Counter(f"{r['label']}/{r['kind']}" for r in train)}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    return stats


if __name__ == "__main__":
    build()

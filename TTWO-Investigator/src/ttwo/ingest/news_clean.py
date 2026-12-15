"""Cleaning for news articles saved by hand (browser "print to PDF" or copied text).

A printed web page contains much more than the article: menus, ads, cookie banners,
"related stories" boxes, comment sections, and the browser's own print header/footer
("12/11/26, 4:05 PM <title> | <site>" and "<url> 2/8"). The print date in that header is the
day Anuj saved the page, NOT the publication date, so it must never reach retrieval.

Steps (each counted in the cleaning report):
  1. print_header / print_footer   browser print lines removed (print time kept in meta)
  2. article span                  keep the article: from its headline to its last block of
                                   real sentences. Drafted automatically (see `auto_span`);
                                   a human-checked override in configs/cleaning/news_spans.csv
                                   always wins.
  3. boilerplate_line              exact-match junk lines inside the span ("ADVERTISEMENT", ...)
  4. publisher_repeat              lines that appear in 2+ saved pages of the SAME outlet
                                   (menus, sidebars, newsletter boxes)

Why a human-checked override: rules cannot reliably separate article text from sidebars in
printed pages (tested 2026-12-11: a first rule kept 8 characters of one article and cut another
mid-sentence). The automatic span is deliberately generous (better some junk than lost facts);
Anuj reviews data/processed/<version>/news_review.md and fixes spans in the CSV.
"""
from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

SPANS_CSV = Path("configs/cleaning/news_spans.csv")
SPAN_FIELDS = ["original_name", "start_line", "end_line", "drop_lines", "status", "note"]

PRINT_HEADER = re.compile(r"^(\d{1,2}/\d{1,2}/\d{2}, \d{1,2}:\d{2} [AP]M) (.+)$")
PRINT_FOOTER = re.compile(r"^https?://\S+ \d+/\d+$")

# A line is "prose" if it has 6+ words and at least 20% are common function words. Menus,
# headlines of other articles and stock tickers rarely pass; article sentences almost always do.
_STOP = set("the a an and or of to in on for with as at by from that this is was are were be "
            "has have had it its their his her they he she will would could said says but not "
            "than more about after before over into which who".split())

# Only very strong "the article is over" signals end the automatic span. Weaker ones such as
# "Related Stories" appear in the middle of printed articles and must not cut them.
_STRONG_END = re.compile(
    r"(?i)^(©\s*(\(c\)\s*)?\d{4}|copyright\b|do you have a news tip|got a news tip|thanks for reading|"
    r"this article (was )?originally published|sign up for our newsletter|comments restacks|"
    r"share best newest|\d+ comments\b|leave a (comment|reply)|write a comment)")

BOILERPLATE = {s.lower() for s in [
    "ADVERTISEMENT", "ADVER", "Advertisement", "Follow", "Share", "Subscribe", "Sign In",
    "Subscribe Sign In", "Read More", "ADD US AS A GOOGLE PREFERRED SOURCE", "Add to favorites",
    "Privacy Policy", "Cookie Policy", "Terms of Use", "Contact Us", "About Us", "Navigation",
    "Latest News", "News", "Features", "More", "Image credit: Rockstar Games",
]}

LIGATURES = str.maketrans({"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"})


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def is_prose(line: str) -> bool:
    w = re.findall(r"[A-Za-z']+", line)
    return len(w) >= 6 and sum(x.lower() in _STOP for x in w) / len(w) >= 0.2


def strip_print_lines(lines: list[str], stats: Counter) -> tuple[list[int], str, str]:
    """Indices of lines to keep, plus the print time and printed title (from the first header)."""
    keep, printed_at, printed_title = [], "", ""
    for i, l in enumerate(lines):
        s = l.strip()
        m = PRINT_HEADER.match(s)
        if m:
            stats["print_header"] += 1
            if not printed_at:
                printed_at, printed_title = m.group(1), m.group(2)
            continue
        if PRINT_FOOTER.match(s):
            stats["print_footer"] += 1
            continue
        keep.append(i)
    return keep, printed_at, printed_title


def auto_span(lines: list[str], title: str, max_gap: int = 12) -> tuple[int, int]:
    """(first, last) line index of the article, drafted by rule.

    Start: the occurrence of the headline (first 4 words) followed by the most prose in the
    next 25 lines (headlines also appear in menus and "trending" boxes). End: the last prose
    line before a strong end marker or before more than `max_gap` non-prose lines in a row.
    """
    key = _norm(title).split()[:4]
    cands = [i for i, l in enumerate(lines) if key and _norm(l).split()[:len(key)] == key]
    if cands:
        start = max(cands, key=lambda i: (sum(is_prose(x) for x in lines[i:i + 25]), -i))
    else:
        start = next((i for i, l in enumerate(lines) if is_prose(l)), 0)
    last, gap, n_prose = start, 0, 0
    for i in range(start + 1, len(lines)):
        if _STRONG_END.match(lines[i].strip()) and n_prose >= 4:
            break
        if is_prose(lines[i]):
            last, gap, n_prose = i, 0, n_prose + 1
        else:
            gap += 1
            # A page break in a printed page often puts a sidebar between two halves of one
            # sentence. If the article text so far stops mid-sentence, allow a longer gap.
            limit = max_gap if _ends_sentence(lines[last]) else 4 * max_gap
            if gap > limit and n_prose >= 4:
                break
    # Line wrapping: the last line of a paragraph is often a short tail ("not yet announced.")
    # that is not "prose" on its own. Take up to 2 such tail lines.
    for _ in range(2):
        if not _continues(lines, last):
            break
        last += 1
    return start, last


def _continues(lines: list[str], i: int) -> bool:
    """True if line i stops mid-sentence and line i+1 looks like its wrapped continuation
    (starts with a lowercase letter or a digit, e.g. "not yet been announced.")."""
    if i + 1 >= len(lines) or _ends_sentence(lines[i]):
        return False
    nxt = lines[i + 1].strip()
    return bool(nxt) and (nxt[0].islower() or nxt[0].isdigit())


def _ends_sentence(line: str) -> bool:
    return bool(re.search(r"[.!?\"”’)\]:]\s*$", line.strip()))


def override_span(lines: list[str], row: dict) -> tuple[int, int] | None:
    """Span from a checked row: the first line starting with start_line ("2@text" = the 2nd
    such line, for headlines that also appear in a menu above the article), then the first
    line at/after it starting with end_line, plus up to 2 wrapped tail lines if that line
    stops mid-sentence. None if a marker is not found (then the rule is used and reported)."""
    raw_start = row.get("start_line", "")
    nth = 1
    if "@" in raw_start[:3] and raw_start.split("@", 1)[0].isdigit():
        nth, raw_start = int(raw_start.split("@", 1)[0]), raw_start.split("@", 1)[1]
    s_key, e_key = _norm(raw_start), _norm(row.get("end_line", ""))
    if not s_key or not e_key:
        return None
    hits = [i for i, l in enumerate(lines) if _norm(l).startswith(s_key)]
    if len(hits) < nth:
        return None
    start = hits[nth - 1]
    end = next((i for i in range(start, len(lines)) if _norm(lines[i]).startswith(e_key)), None)
    if end is None:
        return None
    for _ in range(2):
        if not _continues(lines, end):
            break
        end += 1
    return start, end


def load_spans(path: Path = SPANS_CSV) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as f:
        return {r["original_name"]: r for r in csv.DictReader(f) if r.get("original_name")}


def publisher_repeats(news_docs: list[dict], min_docs: int = 2) -> dict[str, set[str]]:
    """publisher -> lines that occur in at least `min_docs` saved pages of that publisher."""
    seen: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    for d in news_docs:
        for l in d["text"].translate(LIGATURES).split("\n"):
            s = l.strip()
            # 3+ words: sidebar headlines repeat across pages; short wrapped fragments such as
            # "quarter)" can repeat by chance and are real article text.
            if s and len(s) <= 120 and len(s.split()) >= 3:
                seen[d["publisher"]][s].add(d["doc_id"])
    return {p: {s for s, ids in lines.items() if len(ids) >= min_docs} for p, lines in seen.items()}


def select_news_lines(pages: list[tuple[int | None, str]], doc: dict, spans: dict,
                      repeats: set[str], stats: Counter) -> tuple[list[tuple[int | None, str]], dict]:
    """Apply steps 1-4 to the pages of one news document. Returns new pages and span info."""
    flat = [(num, l.translate(LIGATURES)) for num, ptxt in pages for l in ptxt.split("\n")]
    keep_idx, printed_at, printed_title = strip_print_lines([l for _, l in flat], stats)
    lines = [flat[i] for i in keep_idx]
    texts = [l for _, l in lines]

    name = doc.get("meta", {}).get("original_name", "")
    row = spans.get(name)
    span, method = None, "auto"
    # Only rows a human has checked or edited override the rule; "draft-auto" rows are just the
    # rule's own previous output written out for review.
    if row and row.get("status", "").strip() not in ("", "draft-auto"):
        span = override_span(texts, row)
        method = f"override ({row.get('status', '')})" if span else "auto (override markers not found)"
    if span is None:
        span = auto_span(texts, printed_title or doc.get("title", ""))
    s, e = span
    stats["outside_span_lines"] += len(texts) - (e - s + 1)

    # Lines inside the article that belong to something else (e.g. a "Read more:" link to a
    # later article, or another article's headline printed mid-page), listed in the checked row.
    drops = [_norm(x) for x in (row or {}).get("drop_lines", "").split("||") if _norm(x)] \
        if method.startswith("override") else []
    out: dict[int | None, list[str]] = defaultdict(list)
    order: list[int | None] = []
    for num, l in lines[s:e + 1]:
        st = l.strip()
        # Short drop entries must equal the whole line; entries of 3+ words may match its start.
        if drops and any(_norm(st) == k or (len(k.split()) >= 3 and _norm(st).startswith(k))
                         for k in drops):
            stats["dropped_inside_span"] += 1
            continue
        if st.lower() in BOILERPLATE:
            stats["boilerplate_line"] += 1
            continue
        if st in repeats:
            stats["publisher_repeat"] += 1
            continue
        if num not in out:
            order.append(num)
        out[num].append(l)
    new_pages = [(num, "\n".join(out[num])) for num in order]
    info = {"span_method": method, "span_first_line": texts[s][:120] if texts else "",
            "span_last_line": texts[e][:120] if texts else "", "printed_at": printed_at,
            "lines_total": len(texts), "lines_in_span": e - s + 1}
    return new_pages, info

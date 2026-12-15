"""Automatic grading of an answer against a known gold value (TriGate calibration bank).

The label must not come from the signals TriGate uses, so nothing here calls the verifier, NLI or an LLM:
only number parsing and word overlap against a gold answer known by construction.
  value gold : the FIRST value of the same unit in the answer must equal the gold (rounding tolerance).
               "First" matters: "$1.77 billion, up to $1.50 billion" must not pass just because the gold is
               somewhere in the text. Values that merely repeat the question are skipped.
  text gold  : every number of the gold span, and at least 70% of its content words, occur in the answer.
"""
from __future__ import annotations

import re
import unicodedata

_SCALE = {"thousand": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9, "b": 1e9}
_VAL = re.compile(r"(?P<cur>\$)?\s?\(?(?P<num>\d[\d,]*(?:\.\d+)?)\)?\s*(?P<unit>%|percent\b|billion\b|million\b|thousand\b|bn\b)?", re.I)
_CITE = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
STOP = set("the a an of in on to for and or with from by at as is was were be been are its their that this it has had have".split())


def strip_cites(t: str) -> str:
    return _CITE.sub(" ", t)


def parse_values(text: str) -> list[dict]:
    """Money, percent and plain numbers; years, quarters, dates and form names are skipped."""
    t = strip_cites(text)
    t = re.sub(r"(?i)\b(?:q[1-4]|fy\s?'?\d{2,4}|10-[kq]|8-k)\b", " ", t)
    t = re.sub(r"(?i)\b(january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}(,?\s*\d{4})?", " ", t)
    out = []
    for m in _VAL.finditer(t):
        raw, unit = m.group("num"), (m.group("unit") or "").lower()
        x = float(raw.replace(",", "").rstrip(".") or 0)
        if not m.group("cur") and not unit and re.fullmatch(r"(19|20)\d\d", raw):
            continue
        kind = "PCT" if unit in ("%", "percent") else "USD" if m.group("cur") else "NUM"
        out.append({"kind": kind, "value": x * _SCALE.get(unit, 1), "scaled": unit in _SCALE, "raw": raw})
    return out


def _close(a: float, b: float, raw: str, scale: float) -> bool:
    """Equal up to the rounding of the printed number ("$1.50 billion" = 1,497.0 million)."""
    dec = len(raw.split(".")[1]) if "." in raw else 0
    return abs(a - b) <= max(0.5 * 10 ** (-dec) * scale * 1.02, 1e-9)


def value_matches(v: dict, gold: float, unit: str) -> str | None:
    """'exact', 'unit_missing' (tables are in millions; the answer forgot to say so) or None."""
    g = abs(gold)
    if unit == "PCT":
        return "exact" if v["kind"] == "PCT" and _close(v["value"], g, v["raw"], 1) else None
    if v["kind"] == "PCT":
        return None
    num = float(v["raw"].replace(",", ""))
    scale = v["value"] / num if num else 1
    if _close(v["value"], g, v["raw"], scale):
        return "exact"
    if unit == "USD" and not v["scaled"] and g >= 1e6 and _close(num * 1e6, g, v["raw"], 1e6):
        return "unit_missing"
    return None


def words(t: str) -> set[str]:
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode() if not t.isascii() else t      # Wētā = Weta
    return {w for w in re.findall(r"[a-z][a-z'&-]+", strip_cites(t).lower()) if w not in STOP}


def grade(item: dict, answer: str) -> dict:
    """{'correct': bool, 'how': str}. Unanswerable items are never correct when answered."""
    g = item.get("gold")
    if not g:
        return {"correct": False, "how": "unanswerable"}
    if g["type"] == "value":
        asked = {v["raw"] for v in parse_values(item["query"])}
        vals = [v for v in parse_values(answer) if v["raw"] not in asked]
        want = [v for v in vals if (v["kind"] == "PCT") == (g["unit"] == "PCT") and (g["unit"] != "USD" or v["kind"] == "USD" or v["scaled"])]
        want = want or (vals if g["unit"] != "PCT" else [])
        if not want:
            return {"correct": False, "how": "no value"}
        for gold in g["values"]:
            how = value_matches(want[0], gold, g["unit"])
            if how:
                return {"correct": True, "how": how}
        return {"correct": False, "how": "wrong value"}
    if g.get("aliases"):
        for t in [g["text"]] + g["aliases"]:
            r = grade({**item, "gold": {"type": "text", "text": t}}, answer)
            if r["correct"]:
                return r
        return {"correct": False, "how": "no alias matches"}
    gn = {v["raw"].replace(",", "") for v in parse_values(g["text"])} | set(re.findall(r"\b(?:19|20)\d\d\b", g["text"]))
    an = {x.replace(",", "") for x in re.findall(r"\d[\d,]*(?:\.\d+)?", strip_cites(answer))}
    gw, aw = words(g["text"]), words(answer)
    rec = len(gw & aw) / len(gw) if gw else 1.0
    ok = gn <= an and rec >= 0.7
    return {"correct": bool(ok), "how": f"span words {rec:.2f}"}

"""Contradiction typing (section E): compare two facts and give one of six labels, with reasons.

Labels (the project taxonomy):
  contradiction     same thing, same scope, same period, same kind of source -> values disagree
  different_period  the statements refer to different times / windows (both can be true)
  different_entity  different kind of source: company-reported vs third-party estimate
  different_scope   different subject or measure (company vs one game series / one platform; EPS vs bookings)
  terminology       related but different metrics or bases (Net Bookings vs GAAP revenue; RCS on a
                    GAAP basis vs a bookings basis; retail sales called "revenue")
  consistent        the statements agree (within rounding)
  (insufficient)    nothing comparable was extracted; NLI could not decide either

Rule order is fixed and explainable: a difference is only called a CONTRADICTION after all
explanations (terminology, scope, source, period) have been ruled out. Values are compared with
a rounding tolerance (half a unit of the last stated digit: "16%" covers 15.5-16.5) and an
explicit order-of-magnitude check ($2.9 billion vs $290 million). NLI is only used when neither
statement contains a comparable number or date.

Known limits (reported in the evaluation): event dates that are only implicit in a document's
publication date (Fightful's "Friday, May 16" call vs a release dated May 15) are not compared;
non-numeric agreement relies on NLI.
"""
from __future__ import annotations

import math
import re

from ttwo.evidence.claims import REVENUE_FAMILY, Fact, days_between


PLAN_UPDATE_DAYS = 30
_FORWARD = re.compile(r"(?i)\b(outlook|guidance|forecast\w*|expect(?:s|ed|ing)?\b|plan(?:s|ned)?\b|will (?:now )?(?:release|launch)|"
                      r"(?:set|scheduled|slated|due) to (?:release|launch|arrive)|now (?:coming|launching|set))")


def _planned(f: Fact) -> bool:
    """A statement about the future: a planned release date or a forecast/outlook."""
    return f.measure == "release_date" or bool(_FORWARD.search(f.text or ""))


def _magnitude_error(a: float, b: float) -> bool:
    if a == 0 or b == 0:
        return False
    r = abs(math.log10(abs(a) / abs(b)))
    return r > 0.9 and abs(r - round(r)) < 0.02 and round(r) in (1, 2, 3)


def _derived_change(f: Fact) -> tuple[float, float] | None:
    """A fact with a current and a prior amount ("$1,497.0 ... $1,773.8") implies a % change."""
    money = [v for v in f.values if v[0] == "USD"]
    if len(money) >= 2 and money[1][1]:
        (_, cur, t1), (_, prev, t2) = money[0], money[1]
        ch = (cur / prev - 1) * 100
        tol = 100 * (t1 / abs(prev) + abs(cur) * t2 / prev ** 2)
        return ch, tol
    return None


def compare(a: Fact, b: Fact, nli=None) -> dict:
    reasons = []

    def out(label, conf="rule"):
        return {"label": label, "reasons": reasons, "method": conf, "a": a.as_dict(), "b": b.as_dict()}

    has_num = lambda f: bool(f.values or f.change or f.dates)
    # 1. terminology: related but different measures
    if a.metric and b.metric and a.metric != b.metric and {a.metric, b.metric} <= REVENUE_FAMILY:
        reasons.append(f"related but different metrics: {a.metric} vs {b.metric}")
        return out("terminology")
    if a.metric == b.metric and a.basis and b.basis and a.basis != b.basis:
        reasons.append(f"same metric on different bases: {a.basis} vs {b.basis}")
        return out("terminology")
    # 2. scope: different subject or unrelated measures
    # Scope only differs if BOTH sides state it (a news fragment without a subject is compatible
    # with anything); a scope qualifier (series / platform) on one side only also counts.
    qualifier = {"series", "platform"}
    one_sided_qualifier = (a.scope in qualifier) != (b.scope in qualifier) and (a.explicit or b.explicit) and \
        (a.scope in qualifier and b.explicit or b.scope in qualifier and a.explicit or
         (a.scope in qualifier and a.explicit) != (b.scope in qualifier and b.explicit))
    both_stated_differ = a.explicit and b.explicit and (a.scope != b.scope or (
        a.subject != b.subject and not (a.scope == b.scope == "series")))
    if one_sided_qualifier or both_stated_differ:
        reasons.append(f"different scope: {a.scope}/{a.subject} vs {b.scope}/{b.subject}")
        return out("different_scope")
    if a.metric and b.metric and a.metric != b.metric:
        reasons.append(f"different measures: {a.metric} vs {b.metric}")
        return out("different_scope")
    # 3. source: company report vs third-party estimate
    if "estimate" in (a.source_kind, b.source_kind) and a.source_kind != b.source_kind:
        reasons.append(f"different kind of source: {a.source_kind} ({a.publisher}) vs {b.source_kind} ({b.publisher})")
        return out("different_entity")
    # 4. period / time window
    if a.period and b.period and a.period != b.period and not (a.period <= b.period or b.period <= a.period):
        reasons.append(f"different periods: {sorted(a.period)} vs {sorted(b.period)}")
        return out("different_period")
    if a.window and b.window and a.window != b.window:
        reasons.append(f"different time windows: {a.window} vs {b.window}")
        return out("different_period")
    gap = days_between(a.published, b.published)
    if "stock_move" in (a.measure, b.measure) and gap:
        reasons.append(f"share price moves reported {gap} day(s) apart")
        return out("different_period")
    if a.measure == b.measure == "units_sold" and gap and gap > 30:
        reasons.append(f"cumulative unit sales reported {gap} days apart")
        return out("different_period")
    # A plan or forecast stated at two different times is an UPDATE, not a contradiction (2026-12-14: "GTA VI on
    # May 26, 2026" said in May 2025 vs "November 19, 2026" said in Nov 2025 was labelled a contradiction in the
    # laptop demo). Same-day statements that disagree (e.g. a typo in one article) still reach the value check.
    if gap and gap > PLAN_UPDATE_DAYS and (_planned(a) or _planned(b)):
        newer = a if (a.published or "") > (b.published or "") else b
        who = ", ".join(x for x in (newer.publisher, str(newer.published or "")[:10]) if x)   # no stray comma when empty
        reasons.append(f"plan or forecast stated {gap} days apart: the later statement ({who}) updates the earlier one")
        return out("different_period")
    # 5. values
    if has_num(a) and has_num(b):
        compared = 0
        if a.dates and b.dates and "release_date" in (a.measure, b.measure):
            compared += 1
            if set(a.dates) != set(b.dates):
                reasons.append(f"different dates for the same event: {a.dates} vs {b.dates}")
                return out("contradiction")
        for (ua, va, ta) in a.values:
            for (ub, vb, tb) in b.values:
                if ua != ub:
                    continue
                if _magnitude_error(va, vb):
                    reasons.append(f"order-of-magnitude difference: {va:g} vs {vb:g} {ua}")
                    return out("contradiction")
                if va and 0.5 <= vb / va <= 2:
                    compared += 1
                    if abs(va - vb) > max(ta, tb):
                        reasons.append(f"values differ beyond rounding: {va:g} vs {vb:g} {ua} (tolerance {max(ta, tb):g})")
                        return out("contradiction")
        ca = (a.change[1], a.change[2]) if a.change else _derived_change(a)
        cb = (b.change[1], b.change[2]) if b.change else _derived_change(b)
        if ca and cb:
            compared += 1
            if abs(ca[0] - cb[0]) > max(ca[1], cb[1]):
                reasons.append(f"changes differ beyond rounding: {ca[0]:+.2f}% vs {cb[0]:+.2f}% (tolerance {max(ca[1], cb[1]):.2f})")
                return out("contradiction")
        if compared:
            reasons.append(f"{compared} comparable value(s) agree within rounding")
            return out("consistent")
    # 6. fallback: NLI on the statement texts
    if nli is not None:
        s = nli.pair_scores([a.text], [b.text])[0]
        reasons.append(f"no comparable numbers; NLI contradiction {s['contradiction']:.2f}, entailment {s['entailment']:.2f}")
        if s["entailment"] > 0.5:
            return out("consistent", "nli")
        if s["contradiction"] > 0.5:
            return out("contradiction", "nli")
    reasons.append("nothing comparable extracted")
    return out("insufficient")

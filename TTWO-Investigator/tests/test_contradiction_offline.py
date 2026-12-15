"""Offline tests for fact extraction and contradiction typing (no models needed)."""
from ttwo.evidence.claims import build_fact
from ttwo.evidence.contradiction import compare
from ttwo.ingest import entities as E

ROWS = [
    {"entity_id": "metric:net_bookings", "type": "METRIC", "canonical": "Net Bookings", "aliases": "net bookings", "note": ""},
    {"entity_id": "metric:gaap_net_revenue", "type": "METRIC", "canonical": "GAAP net revenue", "aliases": "net revenue", "note": ""},
    {"entity_id": "metric:revenue_unspecified", "type": "METRIC", "canonical": "revenue", "aliases": "", "note": ""},
    {"entity_id": "metric:retail_sales", "type": "METRIC", "canonical": "retail sales", "aliases": "day one retail sales", "note": ""},
    {"entity_id": "metric:capital_expenditures", "type": "METRIC", "canonical": "capital expenditures", "aliases": "", "note": ""},
    {"entity_id": "game:gta_vi", "type": "GAME", "canonical": "Grand Theft Auto VI", "aliases": "GTA 6", "note": ""},
]
M = E.GazetteerMatcher(ROWS)
SEC = {"publisher": "SEC EDGAR", "published": "2026-11-09", "source_family": "sec", "reported_period": "Q2 FY2027"}
NEWS = {"publisher": "News", "published": "2026-11-09", "source_family": "news", "reported_period": None}


def fact(q, meta, ctx=None):
    return build_fact(q, ctx or q, meta, M)


def test_rounding_is_consistent_but_wrong_digit_is_contradiction():
    a = fact("Net revenue $ 1,497.0 100 % $ 1,773.8 100 %", SEC)
    assert compare(a, fact("net revenue down 16% to $1.50 billion", NEWS))["label"] == "consistent"     # -15.6 rounds to 16
    assert compare(a, fact("GAAP net revenue was down 15.4%", NEWS))["label"] == "contradiction"


def test_order_of_magnitude_error():
    a = fact("approximately $290 million of capital expenditures", SEC)
    b = fact("capital expenditures raised to approximately $2.9 billion", NEWS)
    r = compare(a, b)
    assert r["label"] == "contradiction" and "order-of-magnitude" in r["reasons"][-1]


def test_terminology_metrics_and_windows():
    a = fact("day one retail sales reached $3.79 billion", {**SEC, "published": "2026-11-20"})
    b = fact("$3.79 billion in revenue on day 1", {**NEWS, "published": "2026-11-24"})
    assert compare(a, b)["label"] == "terminology"
    c = fact("Take-Two said day one retail sales reached $3.79 billion", {**SEC, "published": "2026-11-20"})
    d = fact("GTA 6 made $5 billion by the time November ended", {**NEWS, "published": "2026-12-10"})
    assert compare(c, d)["label"] in ("different_period", "different_scope")


def test_estimate_vs_report_is_different_entity_but_consensus_beat_is_not():
    a = fact("GTA 6 sold 32.5 million units pre-release", {**SEC, "published": "2026-11-20"})
    b = fact("Sensor Tower estimates 10.31 million units net of returns", {**NEWS, "published": "2026-11-11"})
    assert compare(a, b)["label"] == "different_entity"
    z = fact("adjusted earnings of $1 per share, beating the Zacks Consensus Estimate", NEWS)
    assert z.source_kind == "press" and z.metric == "metric:earnings_per_share"


def test_stock_moves_on_different_days_and_release_dates():
    a = fact("During the regular session, Take-Two shares fell 3.5% to close at 207.40", NEWS)
    b = fact("shares rose 4.96% to $217.69 as of 9:53 a.m. ET", {**NEWS, "published": "2026-11-10"})
    assert compare(a, b)["label"] == "different_period"
    s1 = fact("The GTA 6 release date is now March 26, 2026", {**NEWS, "published": "2025-05-02"})
    s2 = fact("GTA 6 is now set to release on May 26, 2026", {**NEWS, "published": "2025-05-02"})
    assert compare(s1, s2)["label"] == "contradiction"


def test_whitespace_in_context_does_not_hide_cues():
    ctx = "Sensor Tower\nestimates that pre-orders reached\n10.31 million units net of returns."
    f = build_fact("10.31 million units net of returns", ctx, NEWS, M)
    assert f.source_kind == "estimate"

"""2026-12-14: a plan or forecast stated at two different times is an update (different_period), not a contradiction."""
from ttwo.evidence.claims import Fact
from ttwo.evidence.contradiction import compare


def _f(text, published, dates, measure="release_date"):
    return Fact(text=text, dates=dates, published=published, publisher="X", measure=measure, source_kind="press")


def test_release_date_moved_months_later_is_different_period():
    r = compare(_f("GTA VI is now set to release on May 26, 2026", "2025-05-02", ["May 26, 2026"]),
                _f("GTA VI will now release on November 19, 2026", "2025-11-06", ["November 19, 2026"]))
    assert r["label"] == "different_period" and "updates the earlier one" in r["reasons"][0]


def test_same_day_different_dates_stay_a_contradiction():
    r = compare(_f("The release date is now March 26, 2026", "2025-05-02", ["March 26, 2026"]),
                _f("is now set to release on May 26, 2026", "2025-05-02", ["May 26, 2026"]))
    assert r["label"] == "contradiction"


def test_reported_actuals_months_apart_still_compared():
    a = Fact(text="Net Bookings were $1.60 billion", values=[("USD", 1.6e9, 5e6)], published="2026-11-09", period={"Q2", "FY2027"})
    b = Fact(text="Net Bookings were $1.75 billion", values=[("USD", 1.75e9, 5e6)], published="2026-12-20", period={"Q2", "FY2027"})
    assert compare(a, b)["label"] == "contradiction"


def test_expectations_word_is_not_a_plan():
    from ttwo.evidence.contradiction import _planned
    assert not _planned(Fact(text="NBA 2K27 fell short of expectations"))
    assert _planned(Fact(text="We expect Net Bookings of $8.0 billion"))


def test_plan_update_reason_has_no_stray_comma_without_publisher():
    a = Fact(text="GTA VI is now set to release on May 26, 2026", dates=["May 26, 2026"], published="2025-05-02", measure="release_date")
    b = Fact(text="GTA VI will now release on November 19, 2026", dates=["November 19, 2026"], published="2025-11-06", measure="release_date")
    assert "(2025-11-06)" in compare(a, b)["reasons"][0]

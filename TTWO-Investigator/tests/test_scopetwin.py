"""Offline tests for ScopeTwin-NLI helpers (no model, no corpus)."""
import random

from ttwo.ingest import entities as E
from ttwo.train import scopetwin_data as D
from ttwo.train.scopetwin_train import canonical, combine, score


def _val(s):
    return [v.entity_id for v in E.find_values(s) if v.type in ("MONEY", "PERCENT")]


def test_edit_value_same_keeps_value_and_change_breaks_rounding():
    rng = random.Random(0)
    s = "Net Bookings grew to $1.35 billion in the quarter."
    same = D.edit_value(s, rng, "same")
    assert same != s and _val(same) == _val(s)                  # $1,350 million == $1.35 billion
    for seed in range(10):
        ch = D.edit_value(s, random.Random(seed), "change")
        assert ch and _val(ch) != _val(s)


def test_period_edit_changes_the_parsed_period():
    rng = random.Random(1)
    s = "For the three months ended December 31, 2025, net revenue increased by $339.2 as compared to the prior year period."
    e = D.edit_period(s, (3, 2026), rng)
    assert "the the" not in e
    got = [D.parse_period(v.text) for v in E.find_values(e) if v.type == "FISCAL_PERIOD"]
    assert got and got[0] != (3, 2026)


def test_claim_slots_and_render():
    x = {"text": "Net Bookings grew 17% to $1.35 billion.", "p": (2, 2026)}
    sl = D.claim_slots(x, random.Random(0))
    assert sl and sl["metric"] == "Net Bookings" and sl["value"] == "17%" and sl["dir"] == "grew"
    c = D.render_claim(sl)
    assert "17%" in c and "grew" in c
    flipped = D.render_claim({**sl, "dir": D.FLIP_DIR[sl["dir"]]})
    assert "declined" in flipped
    # a change amount is not the metric's level
    assert D.claim_slots({"text": "This was a decrease in net revenue of $58.0 from Tiny Tina's Wonderlands.", "p": (4, 2024)},
                         random.Random(0)) is None


def test_canonical_numbers():
    assert canonical("Net Bookings were $1.35 billion") == canonical("Net Bookings were $1,350 million")
    assert "1,350.0 million USD" in canonical("$1.35 billion")


def test_combine_and_score():
    rule = ["contradiction", "insufficient", "different_period", "consistent"]
    model = ["different_period", "terminology", "consistent", "contradiction"]
    assert combine(rule, model, "rules_then_model") == ["contradiction", "terminology", "different_period", "consistent"]
    assert combine(rule, model, "model_with_gate") == ["contradiction", "terminology", "consistent", "consistent"]
    s = score(["contradiction", "different_period"], ["contradiction", "contradiction"])
    assert s["accuracy"] == 0.5 and s["lookalike_called_contradiction"] == 1.0


def test_impossible_date_does_not_crash():
    from ttwo.reasoning.investigate import _date_of
    assert _date_of("June 31, 2026") is None
    assert str(_date_of("May 26, 2026")) == "2026-05-26"

"""TriGate: grading, short-answer splitting, conformal threshold, back-off and the three-way decision."""
import numpy as np

from ttwo.gate.grading import grade
from ttwo.gate.signals import ANSWER_FEATURES, CLAIM_FEATURES, split_units
from ttwo.gate.trigate import EXTRA, LR, TriGate, binom_cdf, ltt_threshold, shown_text

REV = {"query": "What was Take-Two's GAAP net revenue in Q2 FY2027?", "gold": {"type": "value", "unit": "USD", "values": [1497e6]}}


def test_grading_uses_the_first_value():
    assert grade(REV, "In Q2 FY2027 it was $1.50 billion [1].")["correct"]
    assert grade(REV, "$1,497.0 million, down from $1,773.8 million")["correct"]
    assert not grade(REV, "$1,773.8 million, later $1,497.0 million")["correct"]
    assert not grade(REV, "$1.60 billion")["correct"]
    assert grade(REV, "$1,497.0 [2]")["how"] == "unit_missing"
    assert not grade({"query": "x", "gold": None}, "anything")["correct"]


def test_short_answers_are_claims():
    assert split_units("$3.79 billion [1]") == [("$3.79 billion", [1])]
    assert split_units("INSUFFICIENT EVIDENCE: no data") == []


def test_binomial_and_threshold():
    assert abs(binom_cdf(0, 10, 0.1) - 0.9 ** 10) < 1e-12
    s = np.linspace(0, 1, 400)
    t = ltt_threshold(s, s > 0.5, 0.1, 0.05)                       # everything above .5 is right
    assert 0.4 < t <= 0.5
    assert ltt_threshold(s, np.zeros(400, bool), 0.1, 0.05) == float("inf")     # always wrong: never accept


def test_threshold_guarantee_holds_in_simulation():
    """Error among accepted answers may exceed alpha in at most ~delta of repeated calibrations."""
    rng, bad, R = np.random.default_rng(0), 0, 300
    grid = np.linspace(0, 1, 2001)
    for _ in range(R):
        s = rng.random(250)
        t = ltt_threshold(s, rng.random(250) < s, 0.2, 0.1)         # perfectly calibrated scores
        if np.isfinite(t):
            bad += (1 - grid[grid >= t]).mean() > 0.2
    assert bad / R <= 0.13


def _lr(names, weight_on, w=4.0):
    v = np.zeros(len(names)); v[names.index(weight_on)] = w
    return LR(names, np.zeros(len(names)), np.ones(len(names)), v, 0.0)


def _stage(stage, selfs, core_self):
    cl = [{**{k: 0 for k in CLAIM_FEATURES}, "self_yes": s, "claim": f"claim {i}", "cites": [1]} for i, s in enumerate(selfs)]
    return {"stage": stage, "features": {**{k: 0 for k in ANSWER_FEATURES}, "core_self": core_self, "claims": cl}}


def test_decision_zones_and_backoff(tmp_path):
    names = ANSWER_FEATURES + EXTRA
    g = TriGate(_lr(CLAIM_FEATURES, "self_yes"), _lr(names, "core_self"), _lr(names, "core_self"), 0.9, 0.95, 0.05, {})
    d = g.decide(_stage(1, [2, -2], 2))
    assert d["action"] == "accept" and "claim 0" in d["text"] and "claim 1" not in d["text"] and len(d["dropped"]) == 1
    assert g.decide(_stage(1, [0], 0))["action"] == "retry"
    assert g.decide(_stage(1, [-2], -2))["action"] == "abstain"
    assert g.decide({"stage": 1, "features": None})["action"] == "retry"
    assert g.decide({"stage": 2, "features": None})["action"] == "abstain"
    g.hi2 = float("inf"); g.save(tmp_path / "g.json")
    assert TriGate.load(tmp_path / "g.json").hi2 == float("inf")
    assert shown_text(_stage(1, [-2], -2), np.array([0.1]))[0].startswith("claim 0")       # the core claim is never dropped


def test_table_column_check():
    from ttwo.gate.signals import asked_period, column_of, expected_columns
    t = "Goodwill 1,060.2 1,057.3 Cash $ 1,149.4 $ 1,545.5"
    assert column_of(t, "1,060.2") == [1] and column_of(t, "1,057.3") == [2] and column_of(t, "1,545.5") == [2]
    assert asked_period("goodwill as of March 31, 2026?") == (4, 2026, True)
    assert expected_columns((4, 2026, True), (2, 2027)) == {2}          # 10-Q for Q2 FY2027: second column = last March 31
    assert expected_columns((2, 2026, False), (2, 2027)) == {2}         # same quarter last year
    assert expected_columns((1, 2027, False), (2, 2027)) == set()       # another quarter is not in this report
    assert expected_columns((None, 2024, False), (None, 2026)) == {3}

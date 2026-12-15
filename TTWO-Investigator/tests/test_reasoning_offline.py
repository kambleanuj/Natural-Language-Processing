"""Offline tests for query decomposition, interleaving and the ledger combine step."""
from ttwo.ingest import entities as E
from ttwo.reasoning.decompose import decompose
from ttwo.reasoning.investigate import Evidence, Investigator, StepResult, _date_of
from ttwo.reasoning.decompose import Decomposition, SubQuery

ROWS = [{"entity_id": "metric:net_bookings", "type": "METRIC", "canonical": "Net Bookings", "aliases": "net bookings", "note": ""},
        {"entity_id": "game:gta_vi", "type": "GAME", "canonical": "Grand Theft Auto VI", "aliases": "GTA VI", "note": ""},
        {"entity_id": "game:gta_v", "type": "GAME", "canonical": "Grand Theft Auto V", "aliases": "GTA V", "note": ""},
        {"entity_id": "label:2k", "type": "LABEL", "canonical": "2K", "aliases": "", "note": ""}]
M = E.GazetteerMatcher(ROWS)


def test_patterns():
    assert decompose("Did net bookings in Q1 FY2027 beat the guidance?", M).pattern == "guidance_check"
    d = decompose("How does GTA VI's first day compare with GTA V's first 24 hours?", M)
    assert d.pattern == "two_entities"
    assert "GTA VI" in d.subqueries[0].text and "GTA V's" not in d.subqueries[0].text.replace("GTA VI's", "")
    assert decompose("How did net bookings change from Q2 FY2026 to Q2 FY2027?", M).pattern == "two_periods"
    assert decompose("Who is the CFO of the company that owns 2K?", M).pattern == "owner_chain"
    assert decompose("Did the stock fall or rise after the report?", M).pattern == "conflicts"
    assert decompose("What is the fiscal 2027 outlook versus the actual result?", M).pattern == "outlook_vs_final"
    assert decompose("Why was GTA VI delayed?", M).pattern == "single"


def test_interleave_keeps_budget_and_alternates():
    import importlib.util
    spec = importlib.util.spec_from_file_location("d", "experiments/d_multistep_eval.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    assert mod.interleave([["a", "b", "c"], ["x", "b", "y"]], 4) == ["a", "x", "b", "c"]


def _ev(v, vn):
    return Evidence(f"stmt {v}", v, vn, "c1", "Src", "2026-01-01", "8-K")


def test_combine_change_range_and_dependence():
    inv = Investigator.__new__(Investigator)
    d = Decomposition("two_periods", "change", [SubQuery("p1", "side"), SubQuery("p2", "side")], "")
    led = inv._combine(d, [StepResult(d.subqueries[0], [], _ev("$1.96 billion", "USD 1960000000")),
                           StepResult(d.subqueries[1], [], _ev("$1.60 billion", "USD 1600000000"))])
    assert any(x["status"] == "inferred" and "-18.4%" in x["statement"] for x in led)
    # remove one side: the inferred answer disappears and the ledger says what is missing
    led2 = inv._combine(d, [StepResult(d.subqueries[0], [], _ev("$1.96 billion", "USD 1960000000")),
                            StepResult(d.subqueries[1], [], None)])
    assert not any(x["status"] == "inferred" for x in led2) and any(x["status"] == "missing" for x in led2)
    g = Decomposition("guidance_check", "compare_to_range", [SubQuery("a", "actual"), SubQuery("g", "guidance")], "")
    lo = _ev("$1.62", "USD 1.62"); hi = _ev("$1.67 billion", "USD 1670000000")
    led3 = inv._combine(g, [StepResult(g.subqueries[0], [], _ev("$1.60 billion", "USD 1600000000")),
                            StepResult(g.subqueries[1], [], hi, [lo])])
    assert any("below the guidance range 1,620,000,000-1,670,000,000" in x["statement"] for x in led3)


def test_date_parsing():
    assert str(_date_of("May 26, 2026")) == "2026-05-26" and str(_date_of("November 2026")) == "2026-11-30"
    assert str(_date_of("May 26th 2026")) == "2026-05-26" and _date_of("Fall 2025") is None

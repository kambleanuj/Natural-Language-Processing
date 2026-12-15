"""Offline tests for the "newest source wins" fix (2026-12-14): writer note and recency fusion."""
from ttwo.generation.answer import build_prompt, recency_note
from ttwo.retrieval.search import recency_fuse

PS = [{"publisher": "Old news", "published": "2025-05-02", "text": "now coming May 26, 2026"},
      {"publisher": "New news", "published": "2025-11-06", "text": "now coming November 19, 2026"}]


def test_note_for_question_without_period():
    note = recency_note("when was gta 6 released", PS)
    assert "newest first: [2] 2025-11-06, [1] 2025-05-02" in note
    assert "NEWEST passage gives the current value" in note


def test_no_note_when_question_names_a_period():
    assert recency_note("What new GTA VI release date did outlets report in May 2025?", PS) == ""
    assert recency_note("What were Net Bookings in Q2 FY2027?", PS) == ""


def test_timeline_question_gets_date_order_rule():
    note = recency_note("How did the planned release date of GTA VI change over time?", PS)
    assert "date order" in note and "NEWEST" not in note


def test_no_note_when_all_passages_share_a_date():
    assert recency_note("when was gta 6 released", [PS[0], dict(PS[0])]) == ""


def test_prompt_switch_and_numbering_unchanged():
    on = build_prompt("when was gta 6 released", PS)
    off = build_prompt("when was gta 6 released", PS, recency=False)
    assert "Passage dates" in on and "Passage dates" not in off
    assert on.index("[1] (Old news") < on.index("[2] (New news")       # passages are not renumbered


def test_recency_fuse_lifts_newer_relevant_candidate_but_keeps_tail():
    fused = [("a", 3.0), ("b", 2.0), ("c", 1.0), ("tail", 0.5)]
    pub = {"a": "2025-05-02", "b": "2025-05-02", "c": "2026-11-20"}
    out = [cid for cid, _ in recency_fuse(fused, pub, weight=1.0, pool_size=3)]
    assert out[-1] == "tail" and set(out[:3]) == {"a", "b", "c"}
    assert out.index("c") < 2                                            # newest moves up
    same = [cid for cid, _ in recency_fuse(fused, pub, weight=0.0001, pool_size=3)]
    assert same == ["a", "b", "c", "tail"]                               # tiny weight: relevance order kept

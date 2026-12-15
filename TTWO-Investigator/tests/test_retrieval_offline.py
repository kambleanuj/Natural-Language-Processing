"""Offline tests for BM25 (checked against a hand calculation), LSA, time parsing, router, RRF."""
import math
from datetime import date

from ttwo.retrieval import router, temporal
from ttwo.retrieval.bm25 import BM25Index, tokenize
from ttwo.retrieval.lsa import LSAIndex


def test_tokenizer_keeps_finance_tokens_and_drops_possessive():
    assert tokenize("Take-Two's Q2 FY2027 net bookings were $1.60 billion (10-Q)") == \
        ["take-two", "q2", "fy2027", "net", "bookings", "1.60", "billion", "10-q"]


def test_bm25_matches_hand_calculation():
    idx = BM25Index(k1=1.5, b=0.75)
    idx.add("d1", "impairment goodwill impairment")      # 3 tokens
    idx.add("d2", "net bookings grew")                   # 3 tokens
    idx.add("d3", "goodwill")                            # 1 token
    # query "impairment": df=1, N=3 -> idf = ln((3-1+0.5)/(1+0.5)+1) = ln(2.6667)
    idf = math.log((3 - 1 + 0.5) / (1 + 0.5) + 1)
    avgdl = 7 / 3
    tf, dl = 2, 3
    expected = idf * tf * 2.5 / (tf + 1.5 * (1 - 0.75 + 0.75 * dl / avgdl))
    got = dict(idx.search("impairment", 3))
    assert abs(got["d1"] - expected) < 1e-9 and "d2" not in got
    # rarer term outweighs a common one; shorter doc wins for equal tf
    g = dict(idx.search("goodwill", 3))
    assert g["d3"] > g["d1"]


def test_bm25_incremental_add_and_save_load(tmp_path):
    idx = BM25Index()
    idx.add("a", "gta vi delayed to november")
    before = idx.search("delayed", 5)
    idx.add("b", "gta vi delayed again delayed")
    assert idx.n == 2 and idx.search("delayed", 5)[0][0] == "b"
    idx.save(tmp_path / "i.json")
    again = BM25Index.load(tmp_path / "i.json")
    assert again.search("delayed", 5) == idx.search("delayed", 5) and before


def test_lsa_finds_related_wording():
    texts = ["net bookings declined in the quarter", "net bookings decreased sales fell",
             "sales fell and bookings declined", "the game launch was delayed", "launch delayed to november",
             "rockstar delayed the launch again"] * 3
    idx = LSAIndex(dims=2).fit([f"c{i}" for i in range(len(texts))], texts)
    top = [c for c, _ in idx.search("sales declined", 6)]
    assert all(int(c[1:]) % 6 in (0, 1, 2) for c in top[:3])


def test_time_parsing():
    t = temporal.parse_query_time("What were net bookings in Q2 FY27?")
    assert (t.quarter, t.fiscal_year) == (2, 2027)
    t = temporal.parse_query_time("second quarter of fiscal 2026 results")
    assert (t.quarter, t.fiscal_year) == (2, 2026)
    t = temporal.parse_query_time("news in November 2025 about the latest delay")
    assert t.start == date(2025, 11, 1) and t.end == date(2025, 11, 30) and t.latest and t.timeline
    assert temporal.quarter_end(2, 2027) == date(2026, 9, 30) and temporal.quarter_end(4, 2026) == date(2026, 3, 31)


def test_chunk_time_matching():
    t = temporal.parse_query_time("Q2 FY2027")
    assert temporal.chunk_matches({"reported_period": "Q2 FY2027", "published": "2026-11-09"}, t)
    assert not temporal.chunk_matches({"reported_period": "Q1 FY2027", "published": "2026-08-07"}, t)
    assert temporal.chunk_matches({"reported_period": None, "published": "2026-11-10"}, t)      # news after the quarter
    assert not temporal.chunk_matches({"reported_period": None, "published": "2026-06-01"}, t)


def test_period_and_role_normalisation():
    assert router.normalise_period("Fiscal second quarter") == {"Q2"}
    assert router.normalise_period("second quarter of fiscal year 2027") == {"Q2", "FY2027"}
    assert router.normalise_period("Q2 FY27") == {"Q2", "FY2027"}
    assert router.normalise_role("Who is the CFO?") == "cfo"
    assert router.normalise_role("Chief Executive Officer") == "ceo"


def test_rrf_combines_ranks_with_weights():
    fused = router.rrf({"a": ["x", "y"], "b": ["y", "z"]}, {"a": 1.0, "b": 1.0})
    assert fused[0][0] == "y"                          # ranked by both
    # agreement beats one strong vote: with weights 3:1, y = 3/62 + 1/61 > x = 3/61
    fused = dict(router.rrf({"a": ["x", "y"], "b": ["y", "z"]}, {"a": 3.0, "b": 1.0}))
    assert fused["y"] > fused["x"] and abs(fused["x"] - 3 / 61) < 1e-12
    fused = router.rrf({"a": ["x", "y"], "b": ["y", "z"]}, {"a": 1.0, "b": 0.0})
    assert [c for c, _ in fused] == ["x", "y"]          # weight 0 switches a retriever off


def test_dense_retriever_if_model_present():
    """Runs only where the pinned model was downloaded (skipped in a fresh checkout)."""
    import pytest
    from ttwo.retrieval import dense
    if not dense.MODEL_DIR.exists():
        pytest.skip("embedding model not downloaded")
    idx = dense.DenseIndex(device="cpu")
    idx.add(["a", "b", "c"], ["Net bookings fell 18% to $1.6 billion in the quarter.",
                              "Rockstar delayed the game to November 2026.",
                              "The company appointed a new chief financial officer."])
    assert idx.mat.shape == (3, 384)
    assert abs(float((idx.mat ** 2).sum(axis=1)[0]) - 1.0) < 1e-4          # unit vectors
    assert idx.search("Why was the game postponed?", 1)[0][0] == "b"        # no shared key word
    assert idx.search("How much did sales decline?", 1)[0][0] == "a"


def test_guidance_questions_include_the_previous_report():
    t = temporal.parse_query_time("What Net Bookings guidance did Take-Two give for Q3 fiscal 2027?")
    assert t.forward and (t.quarter, t.fiscal_year) == (3, 2027)
    assert temporal.chunk_matches({"reported_period": "Q2 FY2027", "published": "2026-11-09"}, t)
    assert not temporal.chunk_matches({"reported_period": "Q1 FY2027", "published": "2026-08-07"}, t)
    t2 = temporal.parse_query_time("What was the fiscal 2027 outlook?")
    assert temporal.chunk_matches({"reported_period": "Q4 FY2026", "published": "2026-05-21"}, t2)
    t3 = temporal.parse_query_time("Net bookings in Q3 fiscal 2027")          # not forward-looking
    assert not temporal.chunk_matches({"reported_period": "Q2 FY2027", "published": "2026-11-09"}, t3)


def test_nli_model_if_present():
    """Sanity check of label order on obvious pairs (skipped if the model is not downloaded)."""
    import pytest
    from ttwo.nlu import nli
    if not nli.NLI_DIR.exists():
        pytest.skip("NLI model not downloaded")
    m = nli.NLIModel(device="cpu")
    assert m.labels == ["contradiction", "entailment", "neutral"]
    s = m.pair_scores(["The stock rose 5% today.", "Capital expenditures will be about $290 million."],
                      ["The stock fell 5% today.", "Capital expenditures will be approximately $290 million."])
    assert s[0]["contradiction"] > 0.9 and s[1]["entailment"] > 0.9

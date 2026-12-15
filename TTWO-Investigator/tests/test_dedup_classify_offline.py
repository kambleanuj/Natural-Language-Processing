"""Offline tests for near-duplicate detection and document classification (synthetic text)."""
import numpy as np

from ttwo.ingest import classify, dedup

BASE = ("Take-Two Interactive reported net bookings of 1.60 billion for the second quarter, "
        "down 18 percent, while GAAP net revenue was 1.50 billion compared with 1.77 billion. ") * 6


def test_minhash_estimates_jaccard():
    a = dedup.shingles(BASE + " extra words about the launch of the game in november")
    b = dedup.shingles(BASE + " completely different ending with other words here")
    true_j = dedup.jaccard(a, b)
    est = dedup.estimated_jaccard(dedup.minhash(a), dedup.minhash(b))
    assert abs(est - true_j) < 0.15            # k=128: std error ~0.04


def test_index_finds_copy_and_ignores_unrelated():
    idx = dedup.DedupIndex()
    assert idx.add("a", BASE) == []
    hits = idx.add("b", BASE.replace("down 18 percent", "down eighteen percent"))
    assert hits and hits[0]["other"] == "a" and hits[0]["jaccard"] > 0.5
    assert idx.add("c", "A completely unrelated text about football scores and the weather " * 5) == []
    exact = idx.add("d", BASE.upper())          # same words after normalisation
    assert any(h["kind"] == "exact" for h in exact)


def test_pair_type_template_before_copy():
    pair = {"kind": "near", "jaccard": 0.86, "contain_new_in_old": 0.93, "contain_old_in_new": 0.93}
    a = {"publisher": "SEC", "published": "2025-02-06", "norm": {"doc_type": "8-K"}}
    b = {"publisher": "SEC", "published": "2024-11-06", "norm": {"doc_type": "8-K"}}
    assert dedup.pair_type(a, b, pair) == "template"
    c = {"publisher": "IR", "published": "2025-02-06", "norm": {"doc_type": "earnings_release"}}
    assert dedup.pair_type(a, c, {**pair, "jaccard": 0.99}) == "copy"


def test_edgar_wrapper_removed_and_rules():
    assert classify.model_text("EX-99.1 6 d818250dex991.htm EX-99.1 FOR IMMEDIATE RELEASE").startswith(" EX-99.1")
    assert classify.rule_baseline("UNITED STATES SECURITIES AND EXCHANGE COMMISSION FORM 10-Q") == "10-Q"
    deck = "Q2 FY2027 results ... " + "x " * 400 + "see our Annual Report on Form 10-K"
    assert classify.rule_baseline(deck) != "10-K"      # disclaimer far below the cover is ignored
    assert classify.gold_label({"source_type": "sec_filing", "published": "2025-09-10",
                                "norm": {"doc_type": "8-K/EX-99.1"}}) == "investor_presentation"

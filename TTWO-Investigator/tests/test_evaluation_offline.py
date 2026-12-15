"""Offline tests for retrieval metrics (hand-computed) and bootstrap statistics."""
import math

from ttwo.evaluation import stats
from ttwo.evaluation.retrieval_metrics import (all_evidence_at_k, evidence_coverage_at_k, hit_at_k, mrr,
                                               ndcg_at_k, query_metrics, recall_at_k)

RANKED = ["a", "x", "b", "y", "c"]


def test_basic_metrics_by_hand():
    rel = {"b", "c", "z"}
    assert hit_at_k(RANKED, rel, 2) == 0.0 and hit_at_k(RANKED, rel, 3) == 1.0
    assert recall_at_k(RANKED, rel, 5) == 2 / 3
    assert mrr(RANKED, rel) == 1 / 3
    # DCG@5 = 1/log2(4) + 1/log2(6); IDCG@5 (3 relevant) = 1/log2(2) + 1/log2(3) + 1/log2(4)
    dcg = 1 / math.log2(4) + 1 / math.log2(6)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert abs(ndcg_at_k(RANKED, rel, 5) - dcg / idcg) < 1e-12
    assert mrr(RANKED, {"q"}) == 0.0 and ndcg_at_k(RANKED, {"q"}, 5) == 0.0


def test_evidence_coverage_for_multi_source_questions():
    groups = [{"a", "a2"}, {"c"}, {"zz"}]          # 3 evidence items, the third never retrieved
    assert evidence_coverage_at_k(RANKED, groups, 5) == 2 / 3
    assert evidence_coverage_at_k(RANKED, groups, 1) == 1 / 3
    assert all_evidence_at_k(RANKED, groups, 5) == 0.0
    assert all_evidence_at_k(RANKED, groups[:2], 5) == 1.0


def test_query_metrics_keys():
    m = query_metrics(RANKED, [{"x"}], ks=(1, 5))
    assert m["MRR"] == 0.5 and m["Hit@1"] == 0.0 and m["Hit@5"] == 1.0 and "nDCG@5" in m


def test_bootstrap_ci_and_paired():
    ci = stats.bootstrap_ci([1, 0, 1, 1, 0, 1, 1, 1, 0, 1], b=2000, seed=1)
    assert ci["mean"] == 0.7 and ci["lo"] < 0.7 < ci["hi"] and ci["n"] == 10
    same = stats.paired_bootstrap([0.5] * 10, [0.5] * 10, b=500)
    assert same["diff"] == 0 and same["p_bootstrap"] == 1.0 and same["ties"] == 10
    better = stats.paired_bootstrap([1.0] * 20, [0.0] * 20, b=500)
    assert better["diff"] == 1.0 and better["p_bootstrap"] == 0.0 and better["wins"] == 20

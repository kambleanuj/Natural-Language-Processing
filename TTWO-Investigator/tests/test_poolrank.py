"""Offline tests for the PoolRank passage picker (synthetic data, no models)."""
import numpy as np

from ttwo.retrieval import poolrank as P


class FakeSearcher:
    def __init__(self):
        self.by_id = {
            "a": {"text": "Net revenue for the three months ended June 30, 2025 was 1,503.4 million", "doc_type": "10-Q",
                  "reported_period": "Q1 FY2026"},
            "b": {"text": "Net revenue for the three months ended June 30, 2024 was 1,340.2 million", "doc_type": "10-Q",
                  "reported_period": "Q1 FY2025"},
            "c": {"text": "Grand Theft Auto launched to strong reviews", "doc_type": "news_article", "reported_period": None},
        }
        self.hidden = {"c"}

    def search(self, q, strategy, k):
        order = {"bm25": ["b", "a", "c"], "dense": ["c", "a"]}.get(strategy, ["a"])
        return {"results": [{"chunk_id": c} for c in order[:k]]}


def test_pool_skips_hidden_and_keeps_stage1_first():
    cand, ranks = P.pool(FakeSearcher(), "q", ["b"])
    assert cand[0] == "b" and "c" not in cand and ranks["bm25"]["a"] == 2


def test_features_shape_and_period_fit():
    s = FakeSearcher()
    q = "What was Take-Two's net revenue in Q1 FY2026?"
    cand, ranks = P.pool(s, q, [])
    X = P.features(s, q, cand, ranks, [])
    assert X.shape == (len(cand), len(P.NAMES))
    i_same, i_other = P.NAMES.index("period_same"), P.NAMES.index("period_other")
    row = {c: X[j] for j, c in enumerate(cand)}
    assert row["a"][i_same] == 1 and row["b"][i_same] == 0
    assert row["a"][i_other] == 0


def test_fit_predict_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, len(P.NAMES)))
    y = (X[:, 0] + 0.1 * rng.normal(size=200) > 0).astype(int)
    m = P.PoolRank.fit(X, y)
    assert m.w[0] > 0 and (m.predict(X[y == 1]).mean() > m.predict(X[y == 0]).mean())
    m.save(tmp_path / "m.json")
    m2 = P.PoolRank.load(tmp_path / "m.json")
    assert np.allclose(m.predict(X), m2.predict(X))


def test_stage_runner_uses_picker_for_second_stage(monkeypatch):
    from ttwo.gate import run as R

    class Pick:
        def select(self, s, q, ids, k=8):
            return ["a", "b"], np.array([0.9, 0.8])

    class Pipe:
        s, llm, ver = FakeSearcher(), None, None
    for c in Pipe.s.by_id.values():
        c.update(title="t", publisher="p", published="2026-01-01", page=None)
    seen = {}
    monkeypatch.setattr(R.StageRunner, "_finish", lambda self, q, ps, comp, t0, stage, inv, prev: seen.update(ids=[p["chunk_id"] for p in ps], comp=comp))
    R.StageRunner(Pipe(), Pick()).stage2("q", {"_passages": [{"chunk_id": "c"}], "_computed": ["x"], "features": None})
    assert seen == {"ids": ["a", "b"], "comp": ["x"]}

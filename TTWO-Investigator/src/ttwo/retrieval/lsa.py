"""Semantic retrieval with LSA (latent semantic analysis); Lane et al., NLP in Action, ch. 4.

Problem with word matching: "sales fell" and "net bookings declined" share no word, but mean
similar things. LSA finds "topics" (directions in word space) from which words co-occur.

1. TF-IDF matrix X (chunks × words), rows L2-normalised.
2. Truncated SVD: X ≈ U_k Σ_k V_kᵀ with k = 200 dimensions. Rows of V_kᵀ are "topics" (weighted
   word lists); a chunk becomes the k numbers U_k Σ_k (its topic mixture).
3. A query is projected the same way (q · V_k, "folding in") and compared by cosine similarity.
   Words that co-occur across the corpus ("bookings", "revenue", "sales") end up close.

Incremental: new chunks are folded in with the fitted vocabulary and V_k (no refit). Words
never seen at fit time are ignored until a refit; this is the known cost of incrementality and
is reported. Dense transformer embeddings (a pretrained sentence encoder) are the stronger
semantic method and are compared in section G once their download is approved.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from ttwo.retrieval.bm25 import STOPWORDS, _TOKEN


class LSAIndex:
    def __init__(self, dims: int = 200, seed: int = 0):
        self.dims, self.seed = dims, seed
        self.vec = TfidfVectorizer(token_pattern=_TOKEN.pattern, lowercase=True, sublinear_tf=True,
                                   min_df=2, stop_words=list(STOPWORDS))
        self.svd = TruncatedSVD(n_components=dims, random_state=seed)
        self.ids: list[str] = []
        self.mat: np.ndarray | None = None

    def fit(self, ids: list[str], texts: list[str]) -> "LSAIndex":
        X = self.vec.fit_transform(texts)
        Z = self.svd.fit_transform(X)
        self.ids = list(ids)
        self.mat = normalize(Z)
        return self

    def add(self, ids: list[str], texts: list[str]) -> None:
        """Fold in new chunks without refitting."""
        Z = normalize(self.svd.transform(self.vec.transform(texts)))
        self.ids += list(ids)
        self.mat = np.vstack([self.mat, Z]) if self.mat is not None else Z

    def search(self, query: str, k: int = 10, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        q = normalize(self.svd.transform(self.vec.transform([query])))[0]
        if not np.any(q):
            return []
        sims = self.mat @ q
        order = np.argsort(-sims)
        out = []
        for i in order:
            if allowed is None or self.ids[i] in allowed:
                out.append((self.ids[i], float(sims[i])))
                if len(out) == k:
                    break
        return out

    def explained_variance(self) -> float:
        return float(self.svd.explained_variance_ratio_.sum())

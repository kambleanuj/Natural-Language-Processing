"""Approximate nearest-neighbour search with an inverted file index (IVF), written out.

Exact ("flat") search compares the query with EVERY vector: cost O(N·d). IVF first groups the
vectors into `nlist` clusters with k-means (each vector goes to its nearest centroid). At query
time only the `nprobe` clusters whose centroids are closest to the query are searched:
cost ≈ O(nlist·d + N·nprobe/nlist·d). The price is recall: a true neighbour sitting in a cluster
that is not probed is missed. Recall@k is measured against exact search (section G3).
(Jégou et al. 2011 describe IVF; FAISS implements the same idea.)
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans


class IVFIndex:
    def __init__(self, nlist: int, seed: int = 0):
        self.nlist, self.seed = nlist, seed

    def fit(self, X: np.ndarray) -> "IVFIndex":
        km = KMeans(n_clusters=self.nlist, n_init=1, max_iter=25, random_state=self.seed).fit(X)
        self.centroids = km.cluster_centers_.astype(np.float32)
        assign = km.labels_
        self.lists = [np.where(assign == c)[0] for c in range(self.nlist)]
        self.X = X
        return self

    def search(self, q: np.ndarray, k: int, nprobe: int) -> np.ndarray:
        near = np.argsort(-(self.centroids @ q))[:nprobe]
        cand = np.concatenate([self.lists[c] for c in near])
        sims = self.X[cand] @ q
        top = np.argsort(-sims)[:k]
        return cand[top]


def exact_search(X: np.ndarray, q: np.ndarray, k: int) -> np.ndarray:
    sims = X @ q
    part = np.argpartition(-sims, k)[:k]
    return part[np.argsort(-sims[part])]

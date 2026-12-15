"""BM25 (Okapi BM25), implemented from scratch. Required by the brief (section B).

Idea: a chunk is relevant to a query if it contains the query's words, especially RARE words,
often, without being long just by chance.

For a query q with terms t and a chunk d:

    score(q, d) = Σ_t  IDF(t) · tf(t,d)·(k1 + 1) / ( tf(t,d) + k1·(1 − b + b·|d| / avgdl) )

    IDF(t) = ln( (N − df(t) + 0.5) / (df(t) + 0.5) + 1 )

  tf(t,d)  how often t occurs in d            N      number of chunks
  df(t)    in how many chunks t occurs        |d|    length of d in tokens
  avgdl    average chunk length               k1, b  parameters (defaults 1.5 and 0.75)

Why each part (Lane et al., NLP in Action, 3.4.5; Robertson & Zaragoza 2009):
  * IDF: "the" is in every chunk (IDF ≈ 0), "impairment" in few (high IDF).
  * tf saturation: the fraction tf·(k1+1)/(tf+k1·…) grows with tf but levels off at k1+1, so a
    chunk that repeats "bookings" 20 times is not 20 times better than one that says it twice.
  * length normalisation b: a long chunk contains more words by chance; b = 1 normalises fully,
    b = 0 not at all.
  * the "+ 1" inside the log keeps IDF positive for terms in more than half of the chunks
    (the original formula can go negative).

Implementation: an inverted index (term -> {chunk index: tf}). Only chunks that contain at least
one query term are touched, so a query costs O(total postings of its terms), not O(N).
Adding a chunk updates the postings, df, N and the total length (avgdl is recomputed from
them): no rebuild (requirement A "incremental addition").
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

# Tokens: lowercase letters/digits; "1.60", "2k26", "q2", "fy2027", "10-q" stay whole because in
# finance the exact token matters ("10-q" is not "10" and "q").
_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-'][a-z0-9]+)*")
STOPWORDS = frozenset("a an the and or of to in on for with as at by from is are was were be been it its this that "
                      "these those which who whom what how did does do has have had will would can could not".split())


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    toks = [t[:-2] if t.endswith("'s") else t for t in _TOKEN.findall(text.lower().replace("’", "'"))]
    return [t for t in toks if not (drop_stopwords and t in STOPWORDS)]


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.ids: list[str] = []                       # chunk index -> chunk id
        self.lens: list[int] = []
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)
        self.total_len = 0

    @property
    def n(self) -> int:
        return len(self.ids)

    @property
    def avgdl(self) -> float:
        return self.total_len / self.n if self.n else 0.0

    def add(self, chunk_id: str, text: str) -> None:
        i = len(self.ids)
        toks = tokenize(text)
        self.ids.append(chunk_id)
        self.lens.append(len(toks))
        self.total_len += len(toks)
        for t, c in Counter(toks).items():
            self.postings[t][i] = c

    def idf(self, term: str) -> float:
        df = len(self.postings.get(term, {}))
        return math.log((self.n - df + 0.5) / (df + 0.5) + 1.0)

    def scores(self, query: str) -> dict[int, float]:
        out: dict[int, float] = defaultdict(float)
        avgdl = self.avgdl or 1.0
        for t in set(tokenize(query)):
            post = self.postings.get(t)
            if not post:
                continue
            idf = self.idf(t)
            for i, tf in post.items():
                norm = self.k1 * (1 - self.b + self.b * self.lens[i] / avgdl)
                out[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return out

    def search(self, query: str, k: int = 10, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        s = self.scores(query)
        ranked = sorted(((self.ids[i], v) for i, v in s.items() if allowed is None or self.ids[i] in allowed),
                        key=lambda x: -x[1])
        return ranked[:k]

    # -------- persistence (plain JSON so it can be inspected)
    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"k1": self.k1, "b": self.b, "ids": self.ids, "lens": self.lens,
                                          "total_len": self.total_len,
                                          "postings": {t: {str(i): c for i, c in p.items()} for t, p in self.postings.items()}}))

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        d = json.loads(Path(path).read_text())
        idx = cls(d["k1"], d["b"])
        idx.ids, idx.lens, idx.total_len = d["ids"], d["lens"], d["total_len"]
        idx.postings = defaultdict(dict, {t: {int(i): c for i, c in p.items()} for t, p in d["postings"].items()})
        return idx

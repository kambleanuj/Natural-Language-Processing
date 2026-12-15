"""Duplicate and near-duplicate detection, written from scratch (MinHash + LSH).

Why: the same text reaches us more than once. Take-Two's earnings release is both an SEC
exhibit (EX-99.1) and a PDF on the IR site; GameDev.net re-publishes GamesIndustry.biz.
Counting such copies as independent sources would fake "agreement between sources" in the
contradiction part (section E) and waste retrieval slots.

The maths, step by step
1. Shingles. A document becomes the SET of its word 5-grams ("net bookings were 1 60",
   ...). Two documents are similar if their sets overlap a lot.
2. Jaccard similarity  J(A, B) = |A ∩ B| / |A ∪ B|  (1 = identical sets, 0 = nothing shared).
   Computing it for every pair is O(n²) set operations: fine for 131 documents, too slow for
   100,000. MinHash estimates it cheaply.
3. MinHash. Take a random hash function h. The probability that the smallest h-value in A
   equals the smallest in B is exactly J(A, B) (the minimum of A ∪ B is equally likely to be
   any element; the minima agree only if that element is in A ∩ B). With k independent hash
   functions, the fraction of agreeing minima estimates J with standard error ≈ sqrt(J(1-J)/k).
   We use k = 128 functions of the form h_i(x) = (a_i·x + b_i) mod p, p = 2^61 - 1 (a prime).
4. LSH (locality-sensitive hashing). Cut the 128 minima into b = 32 bands of r = 4 rows. Two
   documents become a candidate pair if ALL 4 rows of at least one band agree. The probability
   is 1 - (1 - J^r)^b: J = 0.3 -> 23%, J = 0.5 -> 87%, J = 0.7 -> ~100%. So only similar pairs
   are compared, and a new document is checked by looking up its 32 band keys (incremental).
5. Containment  C(A in B) = |A ∩ B| / |A|  is also reported: a short text fully inside a long
   one (a news story quoting a press release) has low Jaccard but high containment.

Thresholds are reported, not hidden: exact duplicate = identical normalised text;
near duplicate = Jaccard >= 0.5 or containment >= 0.8 (checked on candidate pairs exactly).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SHINGLE_WORDS = 5
NUM_PERM = 128
BANDS, ROWS = 32, 4                      # BANDS * ROWS must equal NUM_PERM
PRIME = (1 << 61) - 1
SEED = 13
JACCARD_NEAR = 0.5
CONTAINMENT_NEAR = 0.8


def normalise(text: str) -> list[str]:
    """Lowercase words; numbers kept (they matter in finance), punctuation dropped."""
    return re.findall(r"[a-z0-9]+(?:[.,][0-9]+)*", text.lower())


def shingles(text: str, k: int = SHINGLE_WORDS) -> set[int]:
    words = normalise(text)
    if len(words) < k:
        words = words + [""] * (k - len(words))
    out = set()
    for i in range(len(words) - k + 1):
        g = " ".join(words[i:i + k]).encode()
        out.add(int.from_bytes(hashlib.blake2b(g, digest_size=8).digest(), "big") % PRIME)
    return out


def _perm_params(num_perm: int = NUM_PERM, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.integers(1, PRIME, size=num_perm, dtype=np.uint64)
    b = rng.integers(0, PRIME, size=num_perm, dtype=np.uint64)
    return a, b


_A, _B = _perm_params()


def minhash(sh: set[int]) -> np.ndarray:
    """k minima of (a·x + b) mod p over the shingle set. Python ints avoid 64-bit overflow."""
    if not sh:
        return np.full(NUM_PERM, PRIME, dtype=np.uint64)
    xs = list(sh)
    sig = []
    for a, b in zip(_A.tolist(), _B.tolist()):
        sig.append(min((a * x + b) % PRIME for x in xs))
    return np.array(sig, dtype=np.uint64)


def estimated_jaccard(s1: np.ndarray, s2: np.ndarray) -> float:
    return float(np.mean(s1 == s2))


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def containment(a: set, b: set) -> float:
    """Share of A that is inside B."""
    return len(a & b) / len(a) if a else 0.0


@dataclass
class DedupIndex:
    """Incremental LSH index: `add` returns the near-duplicates of the new document among the
    documents added before it, then stores it. Nothing is rebuilt when documents arrive."""
    buckets: dict = field(default_factory=lambda: defaultdict(set))
    sigs: dict = field(default_factory=dict)
    sets: dict = field(default_factory=dict)
    hashes: dict = field(default_factory=dict)

    def band_keys(self, sig: np.ndarray) -> list[tuple]:
        return [(i, tuple(sig[i * ROWS:(i + 1) * ROWS].tolist())) for i in range(BANDS)]

    def add(self, doc_id: str, text: str) -> list[dict]:
        sh = shingles(text)
        sig = minhash(sh)
        norm_hash = hashlib.sha256(" ".join(normalise(text)).encode()).hexdigest()
        cands = set()
        for key in self.band_keys(sig):
            cands |= self.buckets[key]
        for other, h in self.hashes.items():          # exact copies even if text is tiny
            if h == norm_hash:
                cands.add(other)
        found = []
        for other in sorted(cands):
            o = self.sets[other]
            j, c1, c2 = jaccard(sh, o), containment(sh, o), containment(o, sh)
            exact = self.hashes[other] == norm_hash
            if exact or j >= JACCARD_NEAR or max(c1, c2) >= CONTAINMENT_NEAR:
                found.append({"doc_id": doc_id, "other": other,
                              "kind": "exact" if exact else "near",
                              "jaccard": round(j, 3), "est_jaccard": round(estimated_jaccard(sig, self.sigs[other]), 3),
                              "contain_new_in_old": round(c1, 3), "contain_old_in_new": round(c2, 3)})
        for key in self.band_keys(sig):
            self.buckets[key].add(doc_id)
        self.sigs[doc_id], self.sets[doc_id], self.hashes[doc_id] = sig, sh, norm_hash
        return found


def all_pairs_exact(docs: list[dict]) -> list[dict]:
    """Brute force O(n²) exact Jaccard/containment for every pair: the reference that LSH is
    checked against (feasible for our size; used only for evaluation)."""
    sets = {d["doc_id"]: shingles(d["text"]) for d in docs}
    ids = list(sets)
    out = []
    for i in range(len(ids)):
        for k in range(i + 1, len(ids)):
            a, b = sets[ids[i]], sets[ids[k]]
            j = jaccard(a, b)
            c = max(containment(a, b), containment(b, a))
            if j >= 0.2 or c >= 0.5:
                out.append({"a": ids[i], "b": ids[k], "jaccard": round(j, 3), "max_containment": round(c, 3)})
    return out


COPY_JACCARD = 0.9


def pair_type(a: dict, b: dict, pair: dict) -> str:
    """What kind of similarity is this? (decides what retrieval should do with it)

    copy      same text published twice (e.g. IR PDF = SEC exhibit): J >= 0.9 or one is inside
              the other. Retrieval should count it ONCE as evidence, citing both locations.
    template  the same kind of document from the same publisher on different dates (8-K cover
              pages, quarterly decks): shared boilerplate, different facts. Keep both.
    overlap   anything else above the near-duplicate threshold (e.g. a news story quoting a
              long passage). Keep both, but flag.
    """
    # Order matters: periodic forms from one publisher overlap ~90% in BOTH directions (same
    # boilerplate) and would look like copies; they are checked first. (Found on real data:
    # with the copy test first, 54 8-K cover pages were wrongly called copies.)
    na, nb = a.get("norm", {}), b.get("norm", {})
    if pair["kind"] != "exact" and a.get("publisher") == b.get("publisher") \
            and na.get("doc_type") == nb.get("doc_type") and a.get("published") != b.get("published"):
        return "template"
    if pair["kind"] == "exact" or pair["jaccard"] >= COPY_JACCARD or \
            max(pair["contain_new_in_old"], pair["contain_old_in_new"]) >= COPY_JACCARD:
        return "copy"
    return "overlap"


def run(docs_path: Path, out_path: Path) -> dict:
    docs = [json.loads(l) for l in docs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    docs.sort(key=lambda d: (d.get("published", ""), d["doc_id"]))   # arrival order = time
    idx = DedupIndex()
    pairs = []
    by_id = {d["doc_id"]: d for d in docs}
    for d in docs:
        for p in idx.add(d["doc_id"], d["text"]):
            p["type"] = pair_type(d, by_id[p["other"]], p)
            pairs.append(p)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(p) for p in pairs) + ("\n" if pairs else ""), encoding="utf-8")
    return {"docs": len(docs), "pairs": len(pairs),
            "exact": sum(p["kind"] == "exact" for p in pairs),
            "near": sum(p["kind"] == "near" for p in pairs),
            "by_type": {t: sum(p["type"] == t for p in pairs) for t in ("copy", "template", "overlap")}}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Find duplicate / near-duplicate documents")
    ap.add_argument("--dir", type=Path, default=Path("data/processed/clean_v3"))
    a = ap.parse_args()
    print(json.dumps(run(a.dir / "docs.jsonl", a.dir / "near_duplicates.jsonl"), indent=2))


if __name__ == "__main__":
    main()

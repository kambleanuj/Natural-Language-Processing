"""Entity/relation retrieval: the third approach (relationship-oriented queries).

Lexical and semantic search compare WORDS. This retriever compares MEANINGS that section A
already extracted: which entities a chunk mentions (linked ids, so "GTA 6" in the query finds
"Grand Theft Auto VI" in the text) and which metric facts it states (metric, subject, period).

score(chunk) =  Σ_{e in query entities ∩ chunk entities} log(N / df(e))     (rare entities count more)
              + 2   if the chunk states a metric_value for a query metric (prose, not a table row)
              + 1   more if that fact's subject is a query entity
              + 1   more if the fact's period matches the query period
              + 1.5 if the chunk states a relation of the asked type (role / release date / subsidiary)
"""
from __future__ import annotations

import bisect
import json
import math
from collections import defaultdict
from pathlib import Path

from ttwo.retrieval.router import normalise_period, normalise_role


class StructuredIndex:
    def __init__(self):
        self.chunk_ents: dict[str, set[str]] = defaultdict(set)
        self.chunk_facts: dict[str, list[dict]] = defaultdict(list)
        self.df: dict[str, int] = defaultdict(int)
        self.n = 0

    @classmethod
    def build(cls, chunks: list[dict], entities_path: Path, relations_path: Path) -> "StructuredIndex":
        idx = cls()
        by_doc: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
        for c in chunks:
            by_doc[c["doc_id"]].append((c["char_start"], c["char_end"], c["chunk_id"]))
        for v in by_doc.values():
            v.sort()
        starts = {d: [s for s, _, _ in v] for d, v in by_doc.items()}

        def chunks_for(doc_id: str, a: int, b: int) -> list[str]:
            return _span_chunks(by_doc.get(doc_id, []), starts.get(doc_id, []), a, b)
        for line in Path(entities_path).read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            idx._add_entities(d["entities"], lambda a, b, doc=d["doc_id"]: chunks_for(doc, a, b))
        for line in Path(relations_path).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            idx._add_relation(r, lambda a, b, doc=r["doc_id"]: chunks_for(doc, a, b))
        idx.n = len(chunks)
        for ents in idx.chunk_ents.values():
            for e in ents:
                idx.df[e] += 1
        return idx

    def _add_entities(self, entities: list[dict], chunks_for) -> None:
        for e in entities:
            if ":" in e["entity_id"] and not e["entity_id"].startswith(("USD", "PCT", "UNITS", "EUR")):
                for cid in chunks_for(e["start"], e["end"]):
                    self.chunk_ents[cid].add(e["entity_id"])

    def _add_relation(self, r: dict, chunks_for) -> None:
        if r.get("kind") == "table_row":
            return
        fact = {k: r.get(k) for k in ("relation", "subject", "metric", "value", "kind", "period", "role", "date", "object")}
        for cid in chunks_for(r["sentence"][0], min(r["sentence"][1], r["sentence"][0] + 1)):
            self.chunk_facts[cid].append(fact)

    def add_doc(self, chunks: list[dict], entities: list[dict], relations: list[dict]) -> None:
        """Incremental: index one new document (its chunks, entities and relations) without a rebuild."""
        v = sorted((c["char_start"], c["char_end"], c["chunk_id"]) for c in chunks)
        st = [s for s, _, _ in v]
        before = {cid: set(self.chunk_ents.get(cid, ())) for _, _, cid in v}
        self._add_entities(entities, lambda a, b: _span_chunks(v, st, a, b))
        for r in relations:
            self._add_relation(r, lambda a, b: _span_chunks(v, st, a, b))
        for _, _, cid in v:
            for e in self.chunk_ents.get(cid, set()) - before[cid]:
                self.df[e] += 1
        self.n += len(chunks)

    def search(self, q_entities: set[str], q_metrics: set[str], q_period: str | None = None,
               want_relation: str | None = None, k: int = 10, allowed: set[str] | None = None,
               q_role: str | None = None) -> list[tuple[str, float]]:
        if not q_entities and not q_metrics and not want_relation:
            return []
        qp = normalise_period(q_period)
        scores: dict[str, float] = defaultdict(float)
        for cid, ents in self.chunk_ents.items():
            if allowed is not None and cid not in allowed:
                continue
            for e in q_entities & ents:
                scores[cid] += math.log(self.n / self.df[e])
        for cid, facts in self.chunk_facts.items():
            if allowed is not None and cid not in allowed:
                continue
            best = 0.0
            for f in facts:
                s = 0.0
                if f["relation"] == "metric_value" and f["metric"] in q_metrics:
                    fp = normalise_period(f["period"])
                    s = 2 + (1 if f["subject"] in q_entities else 0) + (1 if qp and qp <= fp else 0)
                if want_relation and f["relation"] == want_relation:
                    if want_relation == "has_role":
                        # "Who is the CFO?": the role must match; the person need not be in the query
                        if q_role and normalise_role(f.get("role") or "") == q_role:
                            s = max(s, 3.0 + (1 if f.get("object") in q_entities else 0))
                    elif f["subject"] in q_entities or not q_entities:
                        s = max(s, 1.5 + (1 if f["subject"] in q_entities else 0))
                best = max(best, s)
            if best:
                scores[cid] += best
        return sorted(scores.items(), key=lambda x: -x[1])[:k]


def _span_chunks(v: list[tuple[int, int, str]], starts: list[int], a: int, b: int) -> list[str]:
    """Chunk ids of one document whose character span contains [a, b] (v sorted by start)."""
    i = bisect.bisect_right(starts, a) - 1
    out = []
    for s, e, cid in v[max(0, i - 3):]:          # overlap: a span can sit in 2 chunks
        if s > b:
            break
        if s <= a and b <= e:
            out.append(cid)
    return out

"""End-to-end investigation: retrieve (multi-step) -> generate -> verify -> retry or abstain.

Decision logic (section F: "decide on further retrieval or abstention"):
  round 1  passages from the investigator's steps (decomposition) or the router; answer; verify
  pass     every claim supported -> answer
  else     round 2: broader retrieval (hybrid, more passages) + regenerate, telling the model which
           of its statements were not supported; verify again
  pass     -> answer (retried)
  else     keep only the supported claims if there are any ("partial", with the missing parts
           listed), otherwise ABSTAIN and say what is missing.
The model's own "INSUFFICIENT EVIDENCE" also triggers round 2 before abstaining.
"""
from __future__ import annotations

import time

from ttwo.generation.answer import generate_answer
from ttwo.reasoning.investigate import Investigator
from ttwo.verify.verifier import Verifier

# G4 (dev, draft, 2026-12-12): 6 full 200-word passages gave the best verified-answer rate (0.67) at
# 12.5 s; 10 passages added nothing (0.67) for +60% prompt tokens; 3 passages were worse (0.39).
K_ROUND1, K_ROUND2, MAX_PASSAGES = 6, 10, 8


def _dedupe(passages: list[dict], limit: int) -> list[dict]:
    seen, out = set(), []
    for p in passages:
        if p["chunk_id"] not in seen:
            seen.add(p["chunk_id"])
            out.append(p)
        if len(out) == limit:
            break
    return out


class Pipeline:
    def __init__(self, searcher, llm, nli):
        self.s, self.llm = searcher, llm
        self.inv = Investigator(searcher)
        self.ver = Verifier(searcher.matcher, nli)

    def _passages_round1(self, query: str) -> tuple[list[dict], list[str], dict]:
        inv = self.inv.run(query)
        computed = [x["statement"] for x in inv["ledger"] if x["status"] == "inferred"]
        if inv["decomposition"]["pattern"] == "single":
            ps = self.s.search(query, "auto", K_ROUND1)["results"]
        else:
            ids = []
            for st in inv["steps"]:
                ids += st.retrieved[:4]
                if st.evidence:
                    ids.insert(0, st.evidence.chunk_id)
            ps = [self._as_passage(c) for c in ids if c] + self.s.search(query, "auto", K_ROUND1)["results"]
        return _dedupe(ps, MAX_PASSAGES), computed, inv

    def _as_passage(self, chunk_id: str) -> dict:
        c = self.s.by_id[chunk_id]
        return {"chunk_id": chunk_id, "title": c["title"], "publisher": c["publisher"], "published": c["published"],
                "doc_type": c.get("doc_type"), "reported_period": c.get("reported_period"), "page": c.get("page"), "text": c["text"]}

    def answer(self, query: str) -> dict:
        t0 = time.perf_counter()
        passages, computed, inv = self._passages_round1(query)
        gen = generate_answer(self.llm, query, passages, computed)
        ver = self.ver.check_answer(gen["text"], passages, computed) if not gen["insufficient"] else None
        rounds = [{"round": 1, "answer": gen["text"], "verdict": ver["verdict"] if ver else "insufficient",
                   "llm_seconds": gen["seconds"]}]
        if ver and ver["verdict"] == "pass":
            return self._result(query, "answered", gen["text"], ver, passages, inv, rounds, t0)
        # round 2: broader retrieval + feedback
        more = self.s.search(query, "hybrid", K_ROUND2)["results"]
        passages2 = _dedupe(passages + more, MAX_PASSAGES + 4)
        bad = [c.claim for c in (ver["claims"] if ver else []) if not c.label.startswith("supported")]
        q2 = query if not bad else (query + "\n(Do not repeat these statements, they are not supported by the evidence: "
                                    + " | ".join(bad[:3]) + ")")
        gen2 = generate_answer(self.llm, q2, passages2, computed)
        ver2 = self.ver.check_answer(gen2["text"], passages2, computed) if not gen2["insufficient"] else None
        rounds.append({"round": 2, "answer": gen2["text"], "verdict": ver2["verdict"] if ver2 else "insufficient",
                       "llm_seconds": gen2["seconds"]})
        if ver2 and ver2["verdict"] == "pass":
            return self._result(query, "answered_after_retry", gen2["text"], ver2, passages2, inv, rounds, t0)
        best = ver2 if ver2 else ver
        if best and best["n_supported"] > 0:
            kept = [c for c in best["claims"] if c.label.startswith("supported")]
            missing = [c.claim for c in best["claims"] if not c.label.startswith("supported")]
            text = " ".join(c.claim + " " + "".join(f"[{i}]" for i in c.evidence_used[:3]) for c in kept)
            text += "\n(Not stated because not supported by the evidence: " + " | ".join(missing) + ")"
            return self._result(query, "partial", text, best, passages2, inv, rounds, t0)
        what = gen2["text"] if gen2["insufficient"] else "no statement of the draft answer could be verified"
        return self._result(query, "abstained", f"I cannot answer this from the documents. {what}", best, passages2, inv, rounds, t0)

    def _result(self, query, status, text, ver, passages, inv, rounds, t0) -> dict:
        return {"query": query, "status": status, "answer": text,
                "claims": [vars(c) for c in ver["claims"]] if ver else [],
                "passages": [{k: p.get(k) for k in ("chunk_id", "publisher", "published", "doc_type", "page")} for p in passages],
                "ledger": inv["ledger"], "decomposition": inv["decomposition"], "rounds": rounds,
                "seconds": round(time.perf_counter() - t0, 1), "llm": f"{self.llm.model}@{self.llm.digest}"}

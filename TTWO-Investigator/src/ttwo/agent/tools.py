"""The agent's tools. Each tool is one of the project's own components, wrapped so the planner can call it by name.

Every tool returns a short text OBSERVATION (what the planner reads next) and may add to the shared workspace:
  pool      evidence passages found so far, numbered E1, E2, ... (only these may be cited in the final answer)
  computed  values calculated from evidence ("Q2 change: 1600 - 1960 = -360")
  ledger    supported / inferred / missing / conflicting statements (section E categories)

Tools (the planner sees the same list in its prompt):
  search       hybrid retrieval with the router (auto) or one retriever (bm25 = from scratch, dense, lsa, structured)
  investigate  rule-based decomposition + per-step evidence picking (section D, ttwo.reasoning.investigate)
  read         full text of one evidence passage
  calculate    safe arithmetic on numbers taken from the evidence (difference, % change, ratio)
  compare      contradiction typing of two passages (section E: contradiction / different_period / different_entity /
               different_scope / terminology / consistent), rule-based checker with rounding tolerance
"""
from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass, field

from ttwo.evidence.claims import build_fact
from ttwo.evidence.contradiction import compare as compare_facts

SNIPPET = 260          # characters of each new passage shown to the planner (keeps the planner prompt small)
STRATEGIES = ("auto", "bm25", "dense", "lsa", "structured", "hybrid")


@dataclass
class Workspace:
    pool: list[dict] = field(default_factory=list)       # passages, in the order found; E-number = index + 1
    computed: list[str] = field(default_factory=list)
    ledger: list[dict] = field(default_factory=list)

    def add(self, p: dict) -> tuple[int, bool]:
        """Add a passage; return (E-number, is_new)."""
        for i, q in enumerate(self.pool, 1):
            if q["chunk_id"] == p["chunk_id"]:
                return i, False
        self.pool.append(p)
        return len(self.pool), True

    def get(self, e: int) -> dict | None:
        return self.pool[e - 1] if 1 <= e <= len(self.pool) else None


def header(e: int, p: dict) -> str:
    per = f", period {p['reported_period']}" if p.get("reported_period") else ""
    return f"E{e} ({p['publisher']}, {p['published'][:10]}, {p.get('doc_type') or ''}{per})"


class Tools:
    def __init__(self, searcher, investigator, nli=None):
        self.s, self.inv, self.nli = searcher, investigator, nli

    # ------------------------------------------------------------------ search
    def search(self, ws: Workspace, query: str, strategy: str = "auto", k: int = 5) -> str:
        strategy = strategy if strategy in STRATEGIES else "auto"
        query = (query or "").strip()
        if not query:
            return "search needs a query."
        res = self.s.search(query, strategy, k)
        lines = [f"search[{strategy}] '{query}': {len(res['results'])} passages" + (f" (router: {'; '.join(res['reasons'][:2])})" if res.get("reasons") else "")]
        for r in res["results"]:
            e, new = ws.add(r)
            text = " ".join(r["text"].split())
            lines.append(f"  {header(e, r)}: " + (text[:SNIPPET] + ("..." if len(text) > SNIPPET else "") if new else "(already found)"))
        return "\n".join(lines)

    # ------------------------------------------------------------------ investigate
    def investigate(self, ws: Workspace, query: str) -> str:
        res = self.inv.run(query)
        d = res["decomposition"]
        lines = [f"investigate: plan '{d['pattern']}' ({d['reason']}), {len(res['steps'])} sub-question(s)"]
        for st in res["steps"]:
            if st.evidence and st.evidence.chunk_id in self.s.by_id:
                e, _ = ws.add(self.passage(st.evidence.chunk_id))
                lines.append(f"  sub-question '{st.sub.text}': found in E{e}: {st.evidence.statement[:200]}")
            elif st.evidence:
                lines.append(f"  sub-question '{st.sub.text}': {st.evidence.statement[:200]}")
            else:
                lines.append(f"  sub-question '{st.sub.text}': no evidence found")
        for x in res["ledger"]:
            if x["status"] == "inferred" and x["statement"] not in ws.computed:
                ws.computed.append(x["statement"])
            ws.ledger.append({**x, "source": "investigate"})
        inferred = [x["statement"] for x in res["ledger"] if x["status"] == "inferred"]
        if inferred:
            lines.append("  computed: " + " | ".join(s[:160] for s in inferred))
        return "\n".join(lines)

    def passage(self, chunk_id: str) -> dict:
        c = self.s.by_id[chunk_id]
        return {"chunk_id": chunk_id, "title": c["title"], "publisher": c["publisher"], "published": c["published"],
                "doc_type": c.get("doc_type"), "reported_period": c.get("reported_period"), "page": c.get("page"), "text": c["text"]}

    # ------------------------------------------------------------------ read
    @staticmethod
    def read(ws: Workspace, e: int) -> str:
        p = ws.get(e)
        if p is None:
            return f"read: E{e} does not exist (have E1..E{len(ws.pool)})."
        return f"read {header(e, p)}:\n{' '.join(p['text'].split())[:1400]}"

    # ------------------------------------------------------------------ calculate
    _OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

    @classmethod
    def _eval(cls, node):
        if isinstance(node, ast.Expression):
            return cls._eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in cls._OPS:
            return cls._OPS[type(node.op)](cls._eval(node.left), cls._eval(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -cls._eval(node.operand)
        raise ValueError("only numbers, + - * / and brackets are allowed")

    @staticmethod
    def _in_evidence(ws: Workspace, x: float) -> bool:
        """Guard against invented numbers: every operand must appear in a found passage or an earlier result
        (also after a million/billion conversion); 100 is allowed for percentages."""
        if x in (100.0, 1000.0):
            return True
        text = " ".join(p["text"] for p in ws.pool) + " " + " ".join(ws.computed)
        nums = {float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}
        return any(abs(x - n * f) <= 1e-6 * max(1.0, abs(x)) for n in nums for f in (1, 1000, 0.001))

    def calculate(self, ws: Workspace, expression: str, label: str = "") -> str:
        """Safe arithmetic: the expression is parsed into a syntax tree and only number/+,-,*,/ nodes are evaluated
        (no eval(), so no code can run). Results are stored so the answer writer may use them."""
        expr = (expression or "").replace(",", "").replace("$", "").replace("%", "")
        unknown = [x for x in re.findall(r"\d+(?:\.\d+)?", expr) if not self._in_evidence(ws, float(x))]
        if unknown:
            return (f"calculate refused: {', '.join(unknown)} not found in the evidence found so far. Use only numbers stated in the "
                    "passages (read them first); millions/billions may be converted.")
        try:
            v = self._eval(ast.parse(expr, mode="eval"))
        except (ValueError, SyntaxError, ZeroDivisionError) as ex:
            return f"calculate: cannot compute '{expression}': {ex}"
        out = f"{label + ': ' if label else ''}{expression} = {round(v, 4):,}"
        ws.computed.append(out)
        ws.ledger.append({"status": "inferred", "statement": out, "source": "calculate"})
        return "calculate: " + out

    # ------------------------------------------------------------------ compare
    @staticmethod
    def _sentences(text: str) -> list[str]:
        return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", " ".join(text.split())) if re.search(r"\d", s) and len(s) > 20]

    @staticmethod
    def _best(sents: list[str], focus: str) -> str | None:
        fw = {w for w in re.findall(r"[a-z]{3,}", focus.lower())}
        return max(sents, key=lambda s: len(fw & set(re.findall(r"[a-z]{3,}", s.lower()))), default=None)

    def compare(self, ws: Workspace, a: int, b: int, focus: str) -> str:
        pa, pb = ws.get(a), ws.get(b)
        if pa is None or pb is None or a == b:
            return f"compare needs two different existing passages (have E1..E{len(ws.pool)})."
        facts, quotes = [], []
        for p in (pa, pb):
            q = self._best(self._sentences(p["text"]), focus)
            if q is None:
                return f"compare: no sentence with a number in {header(ws.pool.index(p) + 1, p)}."
            c = self.s.by_id.get(p["chunk_id"], p)
            meta = {"published": p["published"], "publisher": p["publisher"], "source_family": c.get("source_family", "")}
            facts.append(build_fact(q, p["text"], meta, self.s.matcher)); quotes.append(q)
        r = compare_facts(facts[0], facts[1], self.nli)
        status = "conflicting" if r["label"] == "contradiction" else "supported"
        ws.ledger.append({"status": status, "statement": f"E{a} vs E{b}: {r['label']}", "a": quotes[0], "b": quotes[1], "reasons": r["reasons"], "source": "compare"})
        return (f"compare E{a} vs E{b} on '{focus}': {r['label'].upper()} ({'; '.join(r['reasons'][:2]) or 'no reason given'})\n"
                f"  E{a}: {quotes[0][:200]}\n  E{b}: {quotes[1][:200]}")

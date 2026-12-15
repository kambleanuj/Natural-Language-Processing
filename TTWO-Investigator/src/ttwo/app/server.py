"""TTWO Investigator app: a small FastAPI server around the real system, plus one static web page (src/ttwo/app/static).

Start:   python -m ttwo.app.server            (then open http://127.0.0.1:8000)
Needs Ollama for answers (TTWO_OLLAMA_URL, default http://localhost:11434); search, compare, contradictions, upload and
the Lab work without it.

How a question runs (POST /api/ask): the job runs in a background thread because an answer takes 10-60 s; the page
polls GET /api/jobs/<id>. Each finished step (TriGate decision or agent THINK/DO/SEE step) is added to job.events as it
happens, so the page shows progress live. One job runs at a time (the local LLM can only do one thing at a time anyway).
Endpoints (all JSON): /api/status, /api/ask, /api/jobs, /api/jobs/<id>, /api/search, /api/compare, /api/contradict,
/api/passage/<chunk_id>, /api/upload, /api/live, /api/live/<doc_id>, /api/lab. FastAPI also serves its own docs at /docs.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
import traceback
import urllib.request
import uuid
from collections import Counter
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ttwo.app import lab
from ttwo.app.view import case_view, passage_view
from ttwo.ingest.clean import fiscal_year

STATIC = Path(__file__).parent / "static"
LLMS = ("gemma3:12b", "gemma3:4b")
EVAL_QUERIES = Path("eval/drafts/queries_draft.jsonl")


class State:
    """Everything loaded once per server process."""

    def __init__(self, snapshot: str, use_live: bool = True):
        from ttwo.retrieval.search import Searcher
        t0 = time.perf_counter()
        self.searcher = Searcher(snapshot)
        snap = Path("data/snapshots") / snapshot
        self.snapshot_name = snapshot
        self.docs = [json.loads(l) for l in (snap / "processed" / "docs.jsonl").read_text(encoding="utf-8").splitlines()]
        self.n_snapshot_chunks = len(self.searcher.chunks)
        self.load_seconds = round(time.perf_counter() - t0, 1)
        from ttwo.app.live import LiveCorpus
        self.live = LiveCorpus(self.searcher, self.docs)
        if use_live:
            self.live.load_saved()
        self.nli = None
        self.pipes: dict = {}         # (llm, gate mode) -> GatedPipeline
        self.agents: dict = {}        # (llm, gate mode, warm) -> InvestigatorAgent
        self.jobs: dict[str, dict] = {}
        self.order: list[str] = []
        self.run_lock = threading.Lock()
        self.load_lock = threading.Lock()
        self.gold = self._gold()
        self.cases_file = self.live.root / "cases.jsonl"      # finished cases, so "Recent cases" survive a restart
        if self.cases_file.exists():
            for line in self.cases_file.read_text(encoding="utf-8").splitlines():
                j = json.loads(line)
                self.jobs[j["id"]] = j
                self.order.insert(0, j["id"])

    def _gold(self) -> dict[str, dict]:
        """Checked evaluation questions (lower-cased text -> evidence chunk ids), to mark gold passages in Compare."""
        out = {}
        if EVAL_QUERIES.exists():
            for line in EVAL_QUERIES.read_text(encoding="utf-8").splitlines():
                q = json.loads(line)
                if q.get("status") == "checked":
                    ids = [c for e in q.get("evidence", []) for c in e.get("chunks", {}).get("chunks_w200_o40.jsonl", [])]
                    out[q["query"].strip().lower()] = {"id": q["id"], "split": q["split"], "chunks": ids}
        return out

    def pipeline(self, llm: str, mode: str):
        with self.load_lock:
            if (llm, mode) not in self.pipes:
                from ttwo.gate.ask import GatedPipeline
                if self.nli is None:
                    from ttwo.nlu.nli import NLIModel
                    self.nli = NLIModel()
                self.pipes[(llm, mode)] = GatedPipeline(llm, searcher=self.searcher, nli=self.nli, mode=mode)
            return self.pipes[(llm, mode)]

    def agent(self, llm: str, mode: str, warm: bool):
        g = self.pipeline(llm, mode)
        with self.load_lock:
            if (llm, mode, warm) not in self.agents:
                from ttwo.agent.agent import InvestigatorAgent
                p = g.runner.p
                self.agents[(llm, mode, warm)] = InvestigatorAgent(p.llm, p.s, p.inv, p.ver, g.gate, nli=self.nli,
                                                                   runner=g.runner if warm else None)
            return self.agents[(llm, mode, warm)]


S: State | None = None
app = FastAPI(title="TTWO Investigator", version="1.0")


# ---------------------------------------------------------------------- helpers
def ollama_models() -> list[str] | None:
    url = os.environ.get("TTWO_OLLAMA_URL", "http://localhost:11434").rstrip("/") + "/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=1.5) as r:
            return [m["name"] for m in json.loads(r.read())["models"]]
    except Exception:  # noqa: BLE001 - Ollama not running
        return None


def fiscal_quarter(d: str) -> str | None:
    """Fiscal quarter of a date (Take-Two's year ends 31 March): 2026-11-09 -> Q3 FY2027."""
    if not d or len(d) < 7:
        return None
    m = int(d[5:7])
    return f"Q{((m - 4) % 12) // 3 + 1} FY{fiscal_year(d)}"


def timeline() -> list[dict]:
    """Documents per fiscal quarter of publication, by source family (real counts from the snapshot + live uploads)."""
    by_q: dict[str, Counter] = {}
    for d in S.docs:
        q = fiscal_quarter(d.get("published", ""))
        if q:
            by_q.setdefault(q, Counter())[d["norm"]["source_family"]] += 1
    for d in S.live.docs:
        q = fiscal_quarter(d.get("published", ""))
        if q:
            by_q.setdefault(q, Counter())["live"] += 1
    key = lambda q: (int(q.split("FY")[1]), int(q[1]))
    return [{"q": q, "counts": dict(c), "n": sum(c.values())} for q, c in sorted(by_q.items(), key=lambda x: key(x[0]))]


def public_job(j: dict, full: bool = True) -> dict:
    keys = ("id", "question", "kind", "llm", "mode", "warm", "status", "events", "view", "error", "started", "seconds") if full else \
           ("id", "question", "kind", "llm", "status", "started", "seconds")
    out = {k: j.get(k) for k in keys}
    if not full and j.get("view"):
        out["result_status"] = j["view"]["status"]
    return out


def run_job(job: dict) -> None:
    with S.run_lock:
        job["status"], t0 = "running", time.perf_counter()
        try:
            if job["kind"] == "agent":
                ag = S.agent(job["llm"], job["mode"], job["warm"])
                job["events"].append({"type": "info", "text": "Agent started" + (" from the pipeline's first search" if job["warm"] else "")})
                r = ag.run(job["question"], on_step=lambda t: job["events"].append({"type": "step", **_clean(t)}))
            else:
                g = S.pipeline(job["llm"], job["mode"])
                job["events"].append({"type": "info", "text": "Searching and drafting"})
                r = g.answer(job["question"], on_stage=lambda s, d: job["events"].append(
                    {"type": "stage", "stage": s["stage"], "action": d["action"], "score": round(d["score"], 3),
                     "text": f"Search {s['stage']}: {len(s.get('_passages') or [])} passages, draft checked by TriGate: "
                             f"P(correct) = {d['score']:.2f} -> {d['action'].upper()}"}))
            r.setdefault("seconds", round(time.perf_counter() - t0, 1))
            job["view"] = case_view(r, job["kind"], S.searcher, S.pipeline(job["llm"], job["mode"]).gate, S.nli)
            job["view"]["router"] = _router(job["question"])
            job["status"] = "done"
        except Exception as e:  # noqa: BLE001 - shown to the user
            job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"
            traceback.print_exc()
        job["seconds"] = round(time.perf_counter() - t0, 1)
        try:
            S.cases_file.parent.mkdir(parents=True, exist_ok=True)
            with S.cases_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(public_job(job), default=str) + "\n")
        except OSError:
            traceback.print_exc()


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items() if not k.startswith("_")}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def _router(q: str) -> dict:
    r = S.searcher.search(q, "auto", 8)
    return {k: r[k] for k in ("weights", "reasons", "features", "entities", "metrics", "time_filter_chunks", "latency_ms")}


# ---------------------------------------------------------------------- API
class AskBody(BaseModel):
    question: str
    kind: str = "agent"          # agent | pipeline
    llm: str = "gemma3:12b"
    mode: str = "balanced"       # TriGate mode
    warm: bool = True            # agent only: start from the pipeline's first search


class SearchBody(BaseModel):
    query: str
    strategy: str = "auto"
    k: int = 10


class CompareBody(BaseModel):
    query: str
    k: int = 10


class ContradictBody(BaseModel):
    a: str
    b: str
    a_publisher: str = ""
    a_published: str = ""
    a_family: str = ""
    b_publisher: str = ""
    b_published: str = ""
    b_family: str = ""


@app.get("/api/status")
def status():
    models = ollama_models()
    gates = {m: Path(f"models/trigate/gate_{m.replace(':', '')}.json").exists() for m in LLMS}
    return {"snapshot": S.snapshot_name, "snapshot_id": S.searcher.snapshot_id, "n_docs": len(S.docs),
            "n_chunks": S.n_snapshot_chunks, "n_live_docs": len(S.live.docs), "n_live_chunks": len(S.searcher.chunks) - S.n_snapshot_chunks,
            "dense": S.searcher.dense is not None, "dense_note": S.searcher.dense_note, "load_seconds": S.load_seconds,
            "ollama": models is not None, "llms": [{"name": m, "gate": gates[m], "pulled": bool(models and m in models)} for m in LLMS],
            "timeline": timeline(), "busy": S.run_lock.locked()}


@app.post("/api/ask")
def ask(b: AskBody):
    q = b.question.strip()
    if not q:
        raise HTTPException(400, "empty question")
    if b.kind not in ("agent", "pipeline") or b.llm not in LLMS or b.mode not in ("balanced", "strict"):
        raise HTTPException(400, "bad options")
    job = {"id": uuid.uuid4().hex[:8], "question": q, "kind": b.kind, "llm": b.llm, "mode": b.mode, "warm": b.warm,
           "status": "queued", "events": [], "view": None, "error": None, "started": time.strftime("%Y-%m-%d %H:%M")}
    S.jobs[job["id"]] = job
    S.order.insert(0, job["id"])
    threading.Thread(target=run_job, args=(job,), daemon=True).start()
    return {"id": job["id"]}


@app.get("/api/jobs")
def jobs():
    return [public_job(S.jobs[i], full=False) for i in S.order]


@app.get("/api/jobs/{jid}")
def job(jid: str):
    if jid not in S.jobs:
        raise HTTPException(404, "no such case (cases are kept while the server runs)")
    return public_job(S.jobs[jid])


@app.post("/api/search")
def search(b: SearchBody):
    from ttwo.retrieval.search import STRATEGIES
    if b.strategy not in STRATEGIES:
        raise HTTPException(400, f"strategy must be one of {STRATEGIES}")
    return S.searcher.search(b.query, b.strategy, max(1, min(b.k, 50)))


@app.post("/api/compare")
def compare(b: CompareBody):
    """Every strategy on the same query, plus gold evidence when the query is one of the checked evaluation questions."""
    from ttwo.retrieval.search import STRATEGIES
    k = max(1, min(b.k, 30))
    out = {s: S.searcher.search(b.query, s, k) for s in STRATEGIES}
    for r in out.values():
        for x in r["results"]:
            x["text"] = x["text"][:400]
    gold = S.gold.get(b.query.strip().lower())
    return {"query": b.query, "k": k, "strategies": out, "gold": gold}


@app.post("/api/contradict")
def contradict(b: ContradictBody):
    from ttwo.evidence.claims import build_fact
    from ttwo.evidence.contradiction import compare as compare_facts
    m = S.searcher.matcher
    fa = build_fact(b.a, b.a, {"published": b.a_published, "publisher": b.a_publisher, "source_family": b.a_family}, m)
    fb = build_fact(b.b, b.b, {"published": b.b_published, "publisher": b.b_publisher, "source_family": b.b_family}, m)
    return compare_facts(fa, fb, S.nli)


@app.get("/api/passage/{chunk_id:path}")
def passage(chunk_id: str):
    c = S.searcher.by_id.get(chunk_id)
    if c is None:
        raise HTTPException(404, "unknown passage")
    return passage_view(0, c)


@app.post("/api/upload")
async def upload(request: Request):
    """Raw file body; filename and optional metadata in headers (X-Filename, X-Publisher, X-Published, X-Title)."""
    name = request.headers.get("x-filename", "").strip()
    if not name:
        raise HTTPException(400, "X-Filename header missing")
    data = await request.body()
    if len(data) > 50 * 1024 * 1024:
        raise HTTPException(413, "file larger than 50 MB")
    meta = {"publisher": request.headers.get("x-publisher", ""), "published": request.headers.get("x-published", ""),
            "title": request.headers.get("x-title", "")}
    with S.run_lock:                 # indexes change: no question may run at the same time
        return S.live.ingest(name, data, meta)


@app.get("/api/live")
def live_docs():
    return [S.live.public(d) for d in S.live.docs]


@app.patch("/api/live/{doc_id}")
async def live_meta(doc_id: str, request: Request):
    try:
        return S.live.set_metadata(doc_id, await request.json())
    except KeyError:
        raise HTTPException(404, "unknown live document")


@app.get("/api/lab")
def lab_cards():
    return lab.all_cards()


@app.get("/")
def index():
    # version the static files by modification time, so a browser never shows an old copy after an update
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    for f in ("app.css", "app.js"):
        html = html.replace(f"/static/{f}", f"/static/{f}?v={int((STATIC / f).stat().st_mtime)}")
    return HTMLResponse(html)


app.mount("/static", StaticFiles(directory=STATIC), name="static")


def init(snapshot: str | None = None, use_live: bool = True) -> None:
    global S
    from ttwo.retrieval.search import DEFAULT_SNAPSHOT
    S = State(snapshot or DEFAULT_SNAPSHOT, use_live)


def main() -> int:
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--snapshot", default=None)
    ap.add_argument("--no-live", action="store_true", help="ignore uploaded documents (snapshot only)")
    a = ap.parse_args()
    init(a.snapshot, not a.no_live)
    print(f"TTWO Investigator: http://127.0.0.1:{a.port}  (snapshot {S.snapshot_name}, {len(S.docs)} docs, loaded in {S.load_seconds}s)")
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Draw the TTWO Investigator architecture as an FMC block diagram (SVG), in the style of a classic FMC diagram:
white rectangles = active components (agents), rounded rectangles = storages, grey boxes = host / module boundaries,
plain arrows = read/write access, circle "R" = request channel (call and answer).

System view only: the components that run when the application is used (no development, training or evaluation process).
Every component, file and parameter below is taken from the code of this project.
Run: python docs/architecture/make_architecture.py  ->  docs/architecture/architecture.svg (render to PDF/PNG with Chrome)
"""
from __future__ import annotations

from html import escape
from pathlib import Path

W, H = 2400, 1440
out: list[str] = []
FONT = "Helvetica, Arial, sans-serif"


def text(x, y, s, size=13, weight="normal", anchor="middle", style="normal", color="#000"):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" font-style="{style}" '
               f'text-anchor="{anchor}" fill="{color}">{escape(s)}</text>')


def lines_in(x, y, w, title, lines, size=12.5, top=22, gap=16.5):
    text(x + w / 2, y + top, title, size=14, weight="bold")
    for i, l in enumerate(lines):
        text(x + w / 2, y + top + 19 + i * gap, l, size=size)


def boundary(x, y, w, h, title, fill="#d9d9d9", size=15, rx=0):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="#000" stroke-width="1.2"/>')
    text(x + 12, y + 22, title, size=size, weight="bold", anchor="start")


def agent(x, y, w, h, title, lines=(), size=12.5):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#fff" stroke="#000" stroke-width="1.2"/>')
    lines_in(x, y, w, title, lines, size)


def store(x, y, w, h, title, lines=(), size=12.5):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="#fff" stroke="#000" stroke-width="1.2"/>')
    lines_in(x, y, w, title, lines, size)


def arrow(pts, label=None, lx=None, ly=None, anchor="middle", both=False):
    d = " ".join(f"{x},{y}" for x, y in pts)
    m = ' marker-start="url(#ah)"' if both else ""
    out.append(f'<polyline points="{d}" fill="none" stroke="#000" stroke-width="1.2" marker-end="url(#ah)"{m}/>')
    if label:
        text(lx, ly, label, size=12, anchor=anchor)


def channel(pts, cx, cy, label=None, lx=None, ly=None, anchor="middle", up=False):
    """Request channel: line with arrowhead and a small circle marked R (the call returns an answer)."""
    d = " ".join(f"{x},{y}" for x, y in pts)
    out.append(f'<polyline points="{d}" fill="none" stroke="#000" stroke-width="1.2" marker-end="url(#ah)"/>')
    out.append(f'<circle cx="{cx}" cy="{cy}" r="8" fill="#fff" stroke="#000" stroke-width="1.2"/>')
    text(cx + 13, cy - 4, "R", size=11, anchor="start")
    tri = f"{cx + 11},{cy + 9} {cx + 17},{cy + 9} {cx + 14},{cy + 3}" if up else f"{cx + 11},{cy + 3} {cx + 17},{cy + 3} {cx + 14},{cy + 9}"
    out.append(f'<polygon points="{tri}" fill="#000"/>')
    if label:
        text(lx, ly, label, size=12, anchor=anchor)


def actor(cx, cy, name):
    out.append(f'<rect x="{cx - 65}" y="{cy - 50}" width="130" height="105" fill="#fff" stroke="#000" stroke-width="1.2"/>')
    out.append(f'<circle cx="{cx}" cy="{cy - 28}" r="7" fill="none" stroke="#000"/>'
               f'<line x1="{cx}" y1="{cy - 21}" x2="{cx}" y2="{cy - 2}" stroke="#000"/>'
               f'<line x1="{cx - 9}" y1="{cy - 14}" x2="{cx + 9}" y2="{cy - 14}" stroke="#000"/>'
               f'<line x1="{cx}" y1="{cy - 2}" x2="{cx - 7}" y2="{cy + 10}" stroke="#000"/>'
               f'<line x1="{cx}" y1="{cy - 2}" x2="{cx + 7}" y2="{cy + 10}" stroke="#000"/>')
    text(cx, cy + 38, name, size=13)


# ------------------------------------------------------------------ title
text(1300, 52, "TTWO Investigator – evidence-first multi-document investigation system", size=26, weight="bold")
text(1300, 82, "system architecture (FMC block diagram) · financial intelligence on Take-Two Interactive · "
               "versioned document snapshot: 131 documents, 4,579 chunks", size=15)
text(1300, 106, "runs fully locally on a 16 GB Apple-silicon Mac · Python 3.12 · FastAPI · LangGraph · scikit-learn · "
                "PyTorch / transformers · Ollama", size=14, color="#333")
text(1300, 140, "Query path:  question → router → 4 retrievers → weighted RRF → (decomposition) → writer LLM → TriGate "
                "→ accept / search again / decline → evidence ledger → browser", size=14, weight="bold")
text(1300, 164, "Build path:  sources → raw store → clean → classify → near-duplicates → NER → relations → chunks → document snapshot → indexes", size=14)
text(1300, 188, "Upload path:  Intake view → live.py (the same processing stations) → indexes in memory, without rebuilding", size=14)

# ------------------------------------------------------------------ external sources
boundary(20, 20, 640, 215, "external data sources", fill="#e6e6e6", size=14)
store(35, 50, 200, 170, "SEC EDGAR", ["10-K · 10-Q · 8-K + exhibits", "HTML / iXBRL filings", "XBRL company facts", "(JSON, numeric facts)",
                                       "public API, declared", "User-Agent, ≤ 10 req/s"])
store(245, 50, 200, 170, "Take-Two IR", ["investor relations site", "earnings releases,", "slide decks, prepared", "remarks (PDF, text layer",
                                          "or scanned pages)", "imported as local files"])
store(455, 50, 190, 170, "news outlets", ["financial and gaming", "press articles", "(PDF / HTML / text)", "fetched where robots.txt",
                                          "allows, otherwise", "imported as local files"])

# ------------------------------------------------------------------ users
boundary(1980, 20, 400, 215, "users (web browser)", fill="#e6e6e6", size=14)
actor(2075, 120, "analyst")
text(2180, 125, "• • •", size=22, weight="bold")
actor(2285, 120, "researcher")

# ------------------------------------------------------------------ main host
boundary(20, 250, 2360, 1010, "local machine – 16 GB Apple-silicon Mac · runs offline after setup · all paths relative to the project folder",
         fill="#ececec", size=15)

# document processing
boundary(35, 285, 610, 825, "document processing (ttwo.collect, ttwo.ingest)", size=14)
store(50, 320, 280, 100, "raw store  data/raw/", ["append-only JSONL + original files", "content_sha256, fetched_at, licence note",
                                                   "never overwritten"])
agent(350, 320, 280, 100, "collectors", ["sec_edgar.py (submissions API)", "take_two_ir.py · inbox.py (local files)",
                                        "news_fetch.py (robots.txt respected)", "provenance record on every document"])
agent(50, 455, 280, 110, "extract + clean", ["PDF text layer, OCR (Tesseract)", "for scanned pages; HTML → text",
                                             "(drops hidden iXBRL header);", "page fixes, reported period"])
agent(350, 455, 280, 110, "classify.py", ["9 document types (10-K, 10-Q, 8-K,", "release, deck, remarks, news, …)",
                                          "TF-IDF 1–2-grams +", "logistic regression"])
agent(350, 600, 280, 110, "dedup.py", ["word 5-gram shingles, MinHash 128", "LSH 32 bands × 4 rows",
                                       "exact Jaccard + containment", "copy / template / overlap pairs"])
agent(50, 600, 280, 110, "entities.py – NER", ["gazetteer of 234 entities", "(subsidiaries from 10-K Exhibit 21.1)",
                                               "MONEY · PERCENT · UNITS · DATE", "· FISCAL_PERIOD, normalised values"])
agent(50, 745, 280, 110, "relations.py", ["metric_value (level, prior, change,", "share, guidance) · release_date",
                                          "· has_role · develops", "subject · metric · value · period"])
agent(350, 745, 280, 110, "chunk.py", ["200-word chunks, 40-word overlap", "metadata per chunk: title,",
                                       "document type, publisher, date,", "reported fiscal period"])
store(50, 890, 580, 110, "document snapshot  snap_2026-12-11b  (id f8bea7c6d220)",
      ["docs 131 · chunks 4,579 · entities · relations · near-duplicate pairs", "manifest = dated list of content hashes (versioned, read-only)",
       "the application reads it and never changes it"])
store(50, 1025, 580, 72, "uploads store  data/live/", ["uploaded files + one processed record per document · saved cases",
                                                       "re-indexed when the application starts"], size=12)
arrow([(550, 220), (550, 320)], "fetch / import", 560, 303, anchor="start")
arrow([(350, 370), (330, 370)])
arrow([(190, 420), (190, 455)])
arrow([(330, 510), (350, 510)])
arrow([(490, 565), (490, 600)])
arrow([(350, 655), (330, 655)])
arrow([(190, 710), (190, 745)])
arrow([(330, 800), (350, 800)])
arrow([(490, 855), (490, 890)])

# indexes
boundary(660, 285, 330, 825, "indexes (data/indexes)", size=14)
store(675, 320, 300, 118, "BM25 inverted index", ["Okapi BM25 (bm25.py)", "idf = ln((N − df + 0.5)/(df + 0.5) + 1)",
                                                   "k1 = 1.5 · b = 0.75", "incremental add · JSON on disk"])
store(675, 455, 300, 118, "dense vectors", ["bge-small-en-v1.5 embeddings", "384-d, normalised, NumPy matrix",
                                            "exact cosine search (flat)", "pinned model revision"])
store(675, 590, 300, 100, "LSA space", ["TF-IDF → truncated SVD", "200 dimensions", "new documents folded in"])
store(675, 707, 300, 118, "structured index", ["entities + relations of all chunks", "+ XBRL company facts",
                                               "release dates · roles · owners", "· metric values by period"])
agent(675, 860, 300, 110, "index builder (search.py)", ["builds once per snapshot, caches", "to disk, loads at start;",
                                                         "uploads: add() in memory to all", "four indexes (no rebuild)"])
arrow([(630, 945), (675, 945)])
arrow([(825, 860), (825, 825)])
text(840, 845, "write", size=12, anchor="start")

# retrieval
boundary(1005, 285, 440, 825, "adaptive retrieval engine (ttwo.retrieval)", size=14)
agent(1020, 320, 410, 128, "router.py – query characteristics → weights", [
    "exact (quotes, form codes, $ amounts) → BM25 ↑", "semantic (why / how / impact) → LSA ↑",
    "relationship (who, CEO, owns, 2+ entities) → structured ↑", "metric name → structured ↑",
    "the reasons are shown to the user"], size=12)
agent(1020, 468, 410, 95, "temporal.py – time understanding", ["fiscal year ends 31 March (Q2 FY27 = Jul–Sep 2026)",
                                                                 "soft period filter · \"latest\" → newest first",
                                                                 "\"over time\" → all periods, date order"], size=12)
for i, (t, s2) in enumerate([("BM25 search", "lexical · exact terms"), ("dense search", "semantic similarity"),
                              ("LSA search", "latent topics"), ("structured search", "entities · relations")]):
    out.append(f'<rect x="1020" y="{585 + i * 48}" width="195" height="40" fill="#fff" stroke="#000" stroke-width="1.2"/>')
    text(1117, 585 + i * 48 + 17, t, size=13, weight="bold")
    text(1117, 585 + i * 48 + 33, s2, size=11.5)
agent(1235, 585, 195, 184, "fusion", ["weighted Reciprocal", "Rank Fusion:", "Σ w_r / (60 + rank_r)", "+ recency RRF when the",
                                      "question has no period", "(w = 0.25) → top-k", "(6 first search, ≤ 8", "to the writer)"], size=12)
agent(1020, 890, 410, 80, "strategy comparison", ["runs BM25, dense, LSA, structured, fixed hybrid", "and auto side by side (Compare view)"], size=12)
arrow([(1225, 448), (1225, 468)])
arrow([(1117, 890), (1117, 769)])
text(1127, 830, "calls each retriever separately", size=11.5, anchor="start")
arrow([(1117, 563), (1117, 585)])
text(1127, 579, "weights + time filter → each retriever", size=11.5, anchor="start")
for i in range(4):
    arrow([(1215, 605 + i * 48), (1235, 605 + i * 48)])
arrow([(975, 379), (1010, 379), (1010, 605), (1020, 605)])
arrow([(975, 514), (1001, 514), (1001, 653), (1020, 653)])
arrow([(975, 640), (992, 640), (992, 701), (1020, 701)])
arrow([(975, 766), (984, 766), (984, 749), (1020, 749)])

# investigation, answer, verification
boundary(1460, 285, 505, 825, "investigation, answering, verification", size=14)
boundary(1475, 318, 475, 235, "LangGraph controllers (state graphs; nodes are our own code)", fill="#e6e6e6", size=12.5)
agent(1488, 345, 450, 82, "pipeline graph (ttwo.gate.graph)", ["search_and_draft_1 → check → [search_and_draft_2 → check] → finish",
                                                                "2nd search: weak claims re-searched (BM25 + hybrid, k = 8)"], size=12)
agent(1488, 437, 450, 104, "investigator agent (ttwo.agent, ReAct)", ["warm_start → plan ⇄ act → write_and_check → finish | decline",
                                                                      "tools: search · investigate · read · calculate · compare",
                                                                      "JSON-constrained planner · ≤ 6 tool steps · ≤ 2 answers",
                                                                      "starts from the pipeline's first draft (warm start)"], size=12)
agent(1475, 575, 220, 128, "investigate.py", ["query decomposition:", "9 patterns (chain, timeline,", "two periods, guidance check,",
                                              "source gap …) → retrieve per", "step → combine → ledger"], size=12)
agent(1730, 575, 220, 128, "writer  (answer.py)", ["only numbered passages", "[n] citation on every fact", "INSUFFICIENT EVIDENCE if",
                                                   "missing · newest source wins", "for questions without period"], size=12)
agent(1475, 725, 220, 222, "TriGate – answer verifier", ["per claim: numbers, entities,", "periods found in cited passage",
                                                         "NLI entail / contradict", "(nli-deberta-v3-xsmall)", "LLM yes/no logit (one feature)",
                                                         "table column + period clues", "agreement 1st vs 2nd search", "→ calibrated logistic regr.",
                                                         "P ≥ 0.5 accept · retry · decline", "with \"what is missing\""], size=12)
agent(1730, 725, 220, 110, "Ollama server :11435", ["gemma3:12b or gemma3:4b (4-bit)", "temperature 0 · seed 0", "context 4,096 tokens",
                                                    "low-memory settings"], size=12)
agent(1730, 852, 220, 100, "contradiction.py", ["6 labels, fixed rule order:", "contradiction · period · entity ·", "scope · terminology · consistent",
                                                "+ NLI fallback"], size=12)
store(1475, 968, 475, 90, "case store  (memory + data/live/cases.jsonl)", ["answer · citations · TriGate score per draft · claim scores",
                                                                            "· ledger sections · agent think / do / see trace"], size=12)
arrow([(1585, 703), (1585, 725)])
arrow([(1695, 640), (1730, 640)])
channel([(1840, 703), (1840, 725)], 1840, 713)
channel([(1695, 790), (1730, 790)], 1709, 790)
arrow([(1585, 947), (1585, 968)])
arrow([(1585, 553), (1585, 575)])
arrow([(1840, 553), (1840, 575)])
channel([(1475, 400), (1430, 400)], 1448, 400, "search", 1452, 386)
channel([(1475, 620), (1440, 620), (1440, 860), (1330, 860), (1330, 769)], 1440, 720)
text(1335, 852, "per-step search", size=11.5, anchor="start")

# web application
boundary(1980, 285, 385, 825, "web application (ttwo.app)", size=14)
agent(1995, 320, 355, 95, "server.py – FastAPI on 127.0.0.1:8000", ["/api/ask · /api/jobs · /api/search · /api/compare",
                                                                     "/api/contradict · /api/upload · /api/live · /api/lab",
                                                                     "answers run as background jobs"], size=12)
agent(1995, 432, 355, 112, "view.py – evidence ledger", ["supported · accepted, unsure · inferred", "conflicting · explained differences",
                                                          "· missing  (kept in separate sections)", "TriGate P(correct) shown as uncertainty"], size=12)
boundary(1995, 562, 355, 232, "web page (static/app.js)", fill="#e6e6e6", size=12.5)
for i, (t, s2) in enumerate([("Desk", "ask · agent / pipeline · model"), ("Case", "answer, sources, analyst view"),
                             ("Compare", "retrieval strategies"), ("Contradictions", "check two statements"),
                             ("Intake", "upload PDF / HTML / TXT"), ("Lab", "stored evaluation results")]):
    agent(2005 + (i % 2) * 172, 590 + (i // 2) * 66, 165, 58, t, [s2], size=11)
agent(1995, 815, 355, 120, "live.py – upload stations", ["1 extract (OCR) · 2 clean · 3 classify", "4 near-duplicates · 5 entities + relations",
                                                         "6 add chunks to BM25, LSA, dense, structured", "in memory, no rebuild; saved to data/live"], size=12)
agent(1995, 955, 355, 88, "lab.py", ["reads the stored evaluation results", "and shows each with its source file;", "a missing file is shown as missing"], size=12)
channel([(2330, 235), (2330, 320)], 2330, 265, "ask · inspect evidence · compare · upload (HTTP)", 2312, 270, anchor="end")
arrow([(2172, 415), (2172, 432)])
arrow([(2172, 544), (2172, 562)])
channel([(1995, 380), (1950, 380)], 1972, 380)
arrow([(1995, 520), (1972, 520), (1972, 1013), (1950, 1013)], both=True)
channel([(2172, 320), (2172, 300), (2172, 268), (1452, 268), (1452, 345), (1430, 345)], 1700, 268, "search / compare", 1700, 262)
arrow([(1995, 860), (1988, 860), (1988, 1075), (990, 1075), (990, 915), (975, 915)])
text(1200, 1093, "upload: add chunks to the four indexes · write data/live", size=12)
arrow([(990, 1075), (630, 1075)])

# model and result stores
store(1475, 1135, 475, 105, "model files  models/  (pinned revisions)", ["TriGate logistic regression (one per LLM) · document-type classifier",
                                                                           "bge-small-en-v1.5 · nli-deberta-v3-xsmall",
                                                                           "gemma3 weights live in the Ollama model store"], size=12)
store(1995, 1135, 355, 105, "evaluation results  experiments/results/", ["one JSON file per measurement", "(configuration, seed, snapshot id)",
                                                                         "read-only for the application"], size=12)
arrow([(1475, 1187), (1467, 1187), (1467, 836), (1475, 836)])
text(1462, 1125, "loaded at start", size=12, anchor="end")
arrow([(2172, 1135), (2172, 1043)])
text(2182, 1122, "read", size=12, anchor="start")

# ------------------------------------------------------------------ legend
out.append('<rect x="20" y="1275" width="2360" height="150" fill="#fff" stroke="#000" stroke-width="1.2"/>')
out.append('<rect x="40" y="1292" width="70" height="30" fill="#fff" stroke="#000" stroke-width="1.2"/>')
text(120, 1312, "active component (program, model server)", size=13, anchor="start")
out.append('<rect x="440" y="1292" width="70" height="30" rx="10" fill="#fff" stroke="#000" stroke-width="1.2"/>')
text(520, 1312, "storage (files, index, store)", size=13, anchor="start")
channel([(760, 1307), (840, 1307)], 790, 1307)
text(850, 1312, "request channel (call + answer)", size=13, anchor="start")
arrow([(1080, 1307), (1150, 1307)])
text(1160, 1312, "read / write access", size=13, anchor="start")
out.append('<rect x="1340" y="1292" width="70" height="30" fill="#d9d9d9" stroke="#000" stroke-width="1.2"/>')
text(1420, 1312, "host / module boundary", size=13, anchor="start")
for i, s3 in enumerate([
    "Answer decision: first search (6 passages) → draft → TriGate P(correct) ≥ 0.5 → accept; otherwise a second search (fixed in the pipeline, "
    "planned by the agent) → new draft → accept, or decline and state what is missing.",
    "Evidence ledger: every factual claim keeps its [n] citation; supported facts, inferred values, conflicting evidence, explained differences "
    "and missing information are shown in separate sections, with TriGate's score as uncertainty.",
    "Models: bge-small-en-v1.5 (embeddings), nli-deberta-v3-xsmall (NLI), gemma3 4B / 12B via Ollama (writer, planner, yes/no check), "
    "logistic regressions (TriGate, document type)."]):
    text(40, 1350 + i * 24, s3, size=13, anchor="start")

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">'
       '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">'
       '<path d="M0,0 L10,5 L0,10 z" fill="#000"/></marker></defs>'
       f'<rect width="{W}" height="{H}" fill="#fff"/>' + "".join(out) + "</svg>")
p = Path(__file__).with_name("architecture.svg")
p.write_text(svg, encoding="utf-8")
print(p)

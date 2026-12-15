"""Query-flow diagram: what happens, phase by phase, when a user asks a question, with the REAL output of each phase.

The example outputs come from flow_example_retry.json / flow_example.json (made by capture_flow_example.py: one run of
"when was gta 6 released" with gemma3:12b on document snapshot f8bea7c6d220, Mac mini M6, both answer modes) and, for the
multi-part panel, from the investigator run recorded in docs/AI_USAGE_LOG.md (2026-12-12).
Run: python docs/architecture/make_query_flow.py  ->  query_flow.svg (render to PDF/PNG with Chrome)
"""
from __future__ import annotations

import json
from html import escape
from pathlib import Path

HERE = Path(__file__).parent
R = json.loads((HERE / "flow_example_retry.json").read_text())
F = json.loads((HERE / "flow_example.json").read_text())
W, H = 2400, 1520
out: list[str] = []


def text(x, y, s, size=13, weight="normal", anchor="middle", color="#000", style="normal"):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" font-style="{style}" text-anchor="{anchor}" '
               f'fill="{color}">{escape(s)}</text>')


def box(x, y, w, h, title, lines=(), rx=0, size=12.5, fill="#fff", align="middle", title_size=14):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="#000" stroke-width="1.2"/>')
    ax, anc = (x + w / 2, "middle") if align == "middle" else (x + 12, "start")
    if title:
        text(ax, y + 22, title, size=title_size, weight="bold", anchor=anc)
    for i, l in enumerate(lines):
        it = l.startswith("“") or l.startswith("'")
        text(ax, y + (41 if title else 20) + i * 16.5, l, size=size, anchor=anc, style="italic" if it else "normal")


def lane(x, y, w, h, title, fill="#d9d9d9"):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="#000" stroke-width="1.2"/>')
    text(x + 12, y + 22, title, size=14.5, weight="bold", anchor="start")


def arrow(pts, label=None, lx=None, ly=None, anchor="middle", dashed=False):
    d = " ".join(f"{a},{b}" for a, b in pts)
    dash = ' stroke-dasharray="6,4"' if dashed else ""
    out.append(f'<polyline points="{d}" fill="none" stroke="#000" stroke-width="1.3" marker-end="url(#ah)"{dash}/>')
    if label:
        text(lx, ly, label, size=12.5, anchor=anchor, weight="bold")


def num(cx, cy, n):
    out.append(f'<circle cx="{cx}" cy="{cy}" r="15" fill="#000"/>')
    text(cx, cy + 5, str(n), size=15, weight="bold", color="#fff")


def phase(x, n, title, does, output, w=430):
    num(x + 16, 168, n)
    text(x + 40, 174, title, size=15.5, weight="bold", anchor="start")
    box(x, 190, w, 120, None, does, size=12.5)
    arrow([(x + w / 2, 310), (x + w / 2, 335)])
    box(x, 335, w, 210, "output", output, rx=16, size=12.5, align="start", title_size=12.5)


ps1 = R["pipeline"]["stages"][0]
ps2 = R["pipeline"]["stages"][1]
ag = R["agent"]

# ------------------------------------------------------------------ title
text(1200, 48, "TTWO Investigator – what happens when a user asks a question", size=26, weight="bold")
text(1200, 78, f"query flow, phase by phase, with the real output of one run: “{R['question']}” · {R['llm']} · document snapshot "
               f"{R['snapshot']}", size=15)
text(1200, 102, "rectangle = processing step · rounded box = what that step produced in this run · diamond = decision · "
                "grey band = answer mode chosen on the Desk view (agent or pipeline)", size=14, color="#333")

# ------------------------------------------------------------------ row 1: phases 1-5
x0, step = 25, 474
phase(x0, 1, "question arrives", ["user (analyst) types the question on the Desk view", "browser → POST /api/ask (FastAPI)",
                                  "→ background job: chosen mode + model", "(agent with warm start, or pipeline)"],
      [f"question: “{R['question']}”", "mode: agent (warm start) · model: gemma3:12b", "checker: TriGate, balanced (threshold 0.5)",
       "", "the same question is also run in pipeline", "mode below, to show both branches"])
w = R["router"]["weights"]
phase(x0 + step, 2, "understand the question", ["router.py: query features → retriever weights", "entities.py: finds the game GTA VI",
                                                "temporal.py: no period named in the question", "decompose.py: one part or several?"],
      [f"weights: BM25 {w['bm25']} · dense {w['dense']} · LSA {w['lsa']} · structured {w['structured']}",
       "entity: game:grand_theft_auto_vi · no metric", "router reasons (shown to the user):",
       "• release/delay question about a game", "  → release-date facts used",
       "• no period in the question → newer", "  documents favoured (recency weight 0.25)",
       f"decomposition: {R['decomposition']} (one part, no split)"])
top = [f"{i}. {r['publisher'][:24]} · {r['date']}" for i, r in enumerate(R["top6"], 1)]
phase(x0 + 2 * step, 3, "search and fuse", ["4 searches run on their own index:", "BM25 · dense (bge-small) · LSA · structured",
                                            "weighted RRF:  Σ w / (60 + rank)", "+ recency fusion → top 6 passages"],
      ["top 6 passages (newest-first dates are listed", "to the writer):"] + top + ["(no. 2 reports GTA 6 day-one sales, 2026-11-20)"])
d1 = ps1["draft"]
phase(x0 + 3 * step, 4, "write a draft", ["writer: gemma3:12b via Ollama (temperature 0)", "sees ONLY the 6 numbered passages",
                                          "must cite [n] after every fact, or say", "INSUFFICIENT EVIDENCE: what is missing"],
      ["draft 1:", "“GTA 6 was released on November 19, 2026 [5].", "Earlier reports indicated release dates of",
       "May 26, 2026 [1][3][4][6] and March 26, 2026 [3].”", "", f"draft time ≈ {ps1['score'] and 12} s on the Mac mini" if False else
       "(passage 5 = Variety 2025-11-06)"])
c1 = ps1["checks"]
phase(x0 + 4 * step, 5, "check the draft (TriGate)", ["each claim vs its cited passage: numbers,", "entities, periods (rules) · NLI entail /",
                                                      "contradict · LLM yes/no · table column ·", "→ calibrated logistic regression"],
      [f"rule checks: {c1['rule_frac']:.0%} of claims fully found", "period found in the evidence: yes",
       f"NLI: core claim entailed by its passage: {c1['core_entail']:.2f}", f"LLM self-check: yes (log-odds +{c1['ans_self']:.1f})",
       "", f"P(correct) = {ps1['score']:.2f}  <  0.5", "→ SEARCH AGAIN (once)", "",
       f"fast path: worded “{F['question']}” the first", f"draft is accepted here (P = {F['pipeline']['score']:.2f}, {F['pipeline']['seconds']} s)"], w=420)

for i in range(4):
    arrow([(x0 + i * step + 430, 250), (x0 + (i + 1) * step, 250)])

# decision
cx, cy = 2155, 600
out.append(f'<polygon points="{cx},{cy - 38} {cx + 120},{cy} {cx},{cy + 38} {cx - 120},{cy}" fill="#fff" stroke="#000" stroke-width="1.3"/>')
text(cx, cy - 4, "P(correct) ≥ 0.5 ?", size=14, weight="bold")
text(cx, cy + 15, "(TriGate, balanced)", size=12)
arrow([(cx, 545), (cx, cy - 38)])
arrow([(cx + 120, cy), (2370, cy), (2370, 700), (2345, 700)], "yes", 2322, cy - 8)
arrow([(cx - 120, cy), (12, cy), (12, 750), (45, 750)], "no → search again once (the mode chosen on the Desk view decides how)", 1000, cy - 8)
arrow([(12, 750), (12, 977), (45, 977)])

# ------------------------------------------------------------------ row 2: the two modes
lane(25, 640, 1880, 200, "⑥ – ⑦  pipeline mode: a fixed second search")
box(45, 675, 400, 150, "⑥ targeted second search", ["the claims TriGate found weak are searched", "again with BM25 and fixed hybrid fusion",
                                                     "(k = 8); the evidence of draft 1 is kept", "no LLM decides here: always the same step"])
box(470, 675, 460, 150, "output", ["8 passages: GameSpot · IGN · RockstarINTEL ·", "TweakTown · Take-Two IR (2026-08-07) ·",
                                   "GamesIndustry.biz · Pasquale Pillitteri ·", "The Shortcut"], rx=16, align="start", title_size=12.5)
box(955, 675, 400, 150, "⑦ draft 2 + TriGate", ["writer drafts again from the 8 passages", "TriGate checks again and also compares",
                                                 "with draft 1 (agreement feature)", "if P < 0.5 again → decline"])
box(1380, 675, 505, 150, "output", ["draft 2: “GTA 6 was released on November 19, 2026 [7].", "Earlier, it was expected to launch in Fall 2025 [1],",
                                     "then May 26, 2026 [2][6][8].”",
                                     f"P(correct) = {ps2['score']:.2f} ≥ 0.5 → ACCEPT · total {R['pipeline']['seconds']} s"],
    rx=16, align="start", title_size=12.5)
arrow([(445, 750), (470, 750)]); arrow([(930, 750), (955, 750)]); arrow([(1355, 750), (1380, 750)])

lane(25, 855, 1880, 225, "⑥ – ⑦  agent mode (default): an LLM planner decides the next step  ·  LangGraph: plan ⇄ act → write_and_check")
t2, t3 = ag["trace"][1], ag["trace"][2]
box(45, 890, 400, 175, "⑥ planner (gemma3:12b, JSON output)", ["reads the question, the evidence so far and", "TriGate's reasons; picks ONE tool:",
                                                                 "search · investigate · read · calculate ·", "compare · answer · decline",
                                                                 "budget: ≤ 6 tool steps, ≤ 2 answers"])
box(470, 890, 460, 175, "output (step 2)", ["thought: “The draft states a release date of November",
                                            "19, 2026, which isn't supported by any of the passages.",
                                            "I need to find the correct release date …”",
                                            f"action: search(query = '{t2['args']['query']}', strategy = auto)",
                                            "→ new: E7 GameSpot 2025-11-06 “GTA 6 Delayed To", "November 2026”, E8 Variety 2025-11-06"],
    rx=16, align="start", title_size=12.5)
box(955, 890, 400, 175, "⑦ answer → writer + TriGate", ["planner (step 3): answer with passages", f"{', '.join(map(str, t3['args']['passages']))}",
                                                       "→ writer drafts, TriGate checks", "if P < 0.5 → planner may search again",
                                                       "or decline (budget permitting)"])
box(1380, 890, 505, 175, "output (step 3)", ["thought: “E8 states the release date is November 19,", "2026. This contradicts earlier reports …”",
                                             "draft: “GTA 6 was released on November 19, 2026", "[1][6][8]. Earlier, it was planned for May 26, 2026 …”",
                                             f"P(correct) = {ag['score']:.2f} ≥ 0.5 → ACCEPT · total {ag['seconds']} s"],
    rx=16, align="start", title_size=12.5)
arrow([(445, 977), (470, 977)]); arrow([(930, 977), (955, 977)]); arrow([(1355, 977), (1380, 977)])

# ------------------------------------------------------------------ phases 8-9 (right column)
num(1945, 668, 8)
text(1968, 674, "build the evidence ledger", size=15.5, weight="bold", anchor="start")
box(1930, 690, 415, 95, None, ["view.py: splits the accepted answer into claims,", "scores each claim, keeps every [n] citation,",
                               "types conflicts (contradiction.py), and files", "everything into separate ledger sections"])
arrow([(2137, 785), (2137, 805)])
box(1930, 805, 415, 275, "output (agent run)", ["answer shown:", "“GTA 6 was released on November 19, 2026”",
                                                "  [1] Variety · [6] Variety · [8] GameSpot (2025-11-06)",
                                                "accepted, unsure: the core claim (TriGate", "  accepted the answer; the claim model alone",
                                                "  is unsure: “will now release” vs “was released”)",
                                                "missing / dropped: “Earlier, it was planned for", "  May 26, 2026 … March 26, 2026” (unsupported)",
                                                "conflicting: none · inferred: none",
                                                "uncertainty: TriGate P(correct) 0.67"], rx=16, align="start", title_size=12.5)
arrow([(1885, 750), (1930, 750)])
arrow([(1885, 977), (1910, 977), (1910, 900), (1930, 900)])
num(1945, 1108, 9)
text(1968, 1114, "show the case", size=15.5, weight="bold", anchor="start")
box(1930, 1130, 415, 125, None, ["Case view (briefing): answer, citation chips,", "ledger sections, TriGate score bar",
                                 "Analyst view: every think / do / see step,", "TriGate's checks per claim, router reasons",
                                 "the case is saved (data/live/cases.jsonl)"])
arrow([(2137, 1080), (2137, 1130)])
out.append('<polygon points="2137,1270 2160,1290 2137,1310 2114,1290" fill="none"/>')
arrow([(2137, 1255), (2137, 1290)], "→ user reads the answer and its sources", 2137, 1308)

# decline branch
box(25, 1095, 560, 160, "decline (when the second draft is still below 0.5)", [
    "no answer is shown: “The desk declines to answer this from the documents.”",
    "the ledger lists WHAT IS MISSING (best P(correct), threshold) and",
    "offers the best unverified draft for inspection only", "test questions without an answer in the documents:",
    "5 of 5 declined (gemma3:12b)"], align="start")
arrow([(300, 1065), (300, 1095)], dashed=True)


# multi-part + contradiction side panels
box(605, 1095, 640, 160, "if the question has several parts (investigate.py)", [
    "example: “How does GTA VI's first-day sales compare with GTA V's first 24 hours?”",
    "② decomposition: one sub-question per game → ③ one search per part",
    "→ values extracted from each part's evidence → computed in the ledger:",
    "$3.79 billion (Take-Two, day one) vs ~$800 million (GTA V) ≈ 4.7 ×  (inferred)",
    "removing one part's evidence turns the computed value into “missing”"], align="start")
box(1265, 1095, 645, 160, "conflicting statements in the evidence (contradiction.py)", [
    "“now set to release on May 26, 2026” (The Shortcut, 2025-05-02) vs",
    "“will now release on November 19, 2026” (Variety, 2025-11-06)",
    "→ DIFFERENT PERIOD: a plan stated 188 days later updates the earlier one",
    "same-day disagreement (“March 26” vs “May 26” in one article) → CONTRADICTION",
    "labels: contradiction · period · entity · scope · terminology · consistent"], align="start")

# ------------------------------------------------------------------ legend
out.append('<rect x="25" y="1330" width="2350" height="170" fill="#fff" stroke="#000" stroke-width="1.2"/>')
out.append('<rect x="45" y="1348" width="70" height="30" fill="#fff" stroke="#000" stroke-width="1.2"/>')
text(125, 1368, "processing step (program / model)", size=13, anchor="start")
out.append('<rect x="420" y="1348" width="70" height="30" rx="12" fill="#fff" stroke="#000" stroke-width="1.2"/>')
text(500, 1368, "output of the step in this run", size=13, anchor="start")
out.append('<polygon points="790,1363 825,1348 860,1363 825,1378" fill="#fff" stroke="#000" stroke-width="1.2"/>')
text(870, 1368, "decision", size=13, anchor="start")
out.append('<rect x="980" y="1348" width="70" height="30" fill="#d9d9d9" stroke="#000" stroke-width="1.2"/>')
text(1060, 1368, "answer mode (agent or pipeline)", size=13, anchor="start")
arrow([(1340, 1363), (1410, 1363)]); text(1420, 1368, "next step / data passed on", size=13, anchor="start")
arrow([(1640, 1363), (1710, 1363)], dashed=True); text(1720, 1368, "only when the check fails again", size=13, anchor="start")
for i, s in enumerate([
    f"Measured times for this question (Mac mini M6, gemma3:12b): accepted at the first check {F['pipeline']['seconds']} s · pipeline with second "
    f"search {R['pipeline']['seconds']} s · agent with one extra planned search {ag['seconds']} s.",
    "Both modes share phases ①–⑤ and ⑧–⑨; they differ only in what happens after a failed check: the pipeline always runs the same "
    "second search, the agent lets the LLM planner choose its next tool.",
    "All outputs above are copied from one recorded run (docs/architecture/flow_example*.json); the LLM is deterministic "
    "(temperature 0, seed 0), so the same snapshot and model give the same outputs."]):
    text(45, 1410 + i * 26, s, size=13.5, anchor="start")

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Helvetica, Arial, sans-serif">'
       '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">'
       '<path d="M0,0 L10,5 L0,10 z" fill="#000"/></marker></defs>'
       f'<rect width="{W}" height="{H}" fill="#fff"/>' + "".join(out) + "</svg>")
(HERE / "query_flow.svg").write_text(svg, encoding="utf-8")
print(HERE / "query_flow.svg")

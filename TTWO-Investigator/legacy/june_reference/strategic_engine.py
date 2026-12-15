"""
strategic_engine.py  (v4 - autonomous agent, diversity-aware, trends + structured recs)
Task 4+5+6: AI CEO Strategic Engine + Agent
6 questions: GTA VI, Player Sentiment, Financial Health, Regulatory Risks,
             Competitive Landscape, Emerging Trends (NEW)
Each analysis now outputs: TRENDS, PRIORITY, EXPECTED IMPACT, RISK ASSESSMENT
"""

import json
import re
import requests
from pathlib import Path
from statistics import mean
from sentence_transformers import SentenceTransformer
import chromadb

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL      = "qwen3:8b"
KNOWN_SOURCES = ["news", "steam", "sec", "earnings_call", "gaming_press", "rockstar_newswire"]

print("Loading embedding model...")
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("Connecting to ChromaDB...")
client     = chromadb.PersistentClient(path="data/chromadb")
collection = client.get_collection("ttwo_knowledge")
print(f"  Connected. {collection.count()} documents available.")

print("Loading full-text corpus for keyword search + quotes...")
MERGED = json.loads(Path("data/merged_knowledge_base.json").read_text())
DOCS_BY_ID = {d["id"]: d for d in MERGED}
print(f"  Loaded {len(DOCS_BY_ID)} full documents.")

HYBRID_ON = False
try:
    from rank_bm25 import BM25Okapi
    print("Building BM25 keyword index...")
    _bm25_ids    = list(DOCS_BY_ID.keys())
    _bm25_corpus = [
        f"{DOCS_BY_ID[i].get('title','')} {DOCS_BY_ID[i].get('text','')}".lower().split()
        for i in _bm25_ids
    ]
    BM25 = BM25Okapi(_bm25_corpus)
    HYBRID_ON = True
    print("  BM25 ready. Hybrid retrieval ENABLED.")
except Exception as e:
    print(f"  BM25 unavailable ({e}). Falling back to semantic-only retrieval.")

RERANK_ON = False
try:
    from sentence_transformers import CrossEncoder
    print("Loading cross-encoder re-ranker (first run downloads ~80MB)...")
    RERANKER = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    RERANK_ON = True
    print("  Re-ranker ready. Re-ranking ENABLED.")
except Exception as e:
    print(f"  Cross-encoder unavailable ({e}). Skipping re-ranking step.")

print(f"\nAgent feature status: hybrid={HYBRID_ON}, rerank={RERANK_ON}\n")


def _doc_view(doc_id, similarity=None):
    d = DOCS_BY_ID.get(doc_id, {})
    return {
        "id": doc_id, "text": d.get("text", ""), "source": d.get("source", ""),
        "outlet": str(d.get("outlet", "")), "title": d.get("title", ""),
        "published": d.get("published", ""), "url": d.get("url", ""),
        "similarity": similarity,
    }


def semantic_search(query, sources, n):
    qv = embedder.encode([query]).tolist()
    where = None
    if sources and set(sources) != set(KNOWN_SOURCES):
        where = {"source": {"$in": sources}} if len(sources) > 1 else {"source": sources[0]}
    res = collection.query(
        query_embeddings=qv, n_results=n, where=where,
        include=["metadatas", "distances"],
    )
    out = []
    for doc_id, dist in zip(res["ids"][0], res["distances"][0]):
        out.append(_doc_view(doc_id, similarity=round(1 - dist, 3)))
    return out


def keyword_search(query, sources, n):
    if not HYBRID_ON:
        return []
    scores = BM25.get_scores(query.lower().split())
    ranked = sorted(zip(_bm25_ids, scores), key=lambda x: x[1], reverse=True)
    out = []
    allowed = set(sources) if sources else set(KNOWN_SOURCES)
    for doc_id, sc in ranked:
        if DOCS_BY_ID[doc_id].get("source", "") in allowed:
            out.append(_doc_view(doc_id))
            if len(out) >= n:
                break
    return out


def hybrid_retrieve(query, sources, n_candidates=20):
    sem = semantic_search(query, sources, n_candidates)
    kw  = keyword_search(query, sources, n_candidates)
    if not kw:
        return sem[:n_candidates]
    K = 60
    fused, sim_lookup = {}, {}
    for rank, d in enumerate(sem):
        fused[d["id"]] = fused.get(d["id"], 0) + 1 / (K + rank)
        sim_lookup[d["id"]] = d["similarity"]
    for rank, d in enumerate(kw):
        fused[d["id"]] = fused.get(d["id"], 0) + 1 / (K + rank)
    ranked_ids = sorted(fused, key=fused.get, reverse=True)[:n_candidates]
    return [_doc_view(i, similarity=sim_lookup.get(i)) for i in ranked_ids]


def gather_candidates(query, sources, per_source=8):
    pool, seen = [], set()
    for src in sources:
        for d in hybrid_retrieve(query, [src], n_candidates=per_source):
            if d["id"] not in seen:
                pool.append(d); seen.add(d["id"])
    return pool


def rerank_diverse(query, docs, sources, top_k=8, min_per_source=1):
    if not docs:
        return []
    if RERANK_ON:
        pairs  = [(query, d["text"][:512]) for d in docs]
        scores = RERANKER.predict(pairs)
        for d, s in zip(docs, scores):
            d["rerank_score"] = float(s)
    else:
        for d in docs:
            d["rerank_score"] = d.get("similarity") or 0.0
    scored = sorted(docs, key=lambda d: d.get("rerank_score", 0), reverse=True)
    selected, seen = [], set()
    for src in sources:
        c = 0
        for d in scored:
            if d["id"] in seen:
                continue
            if d["source"] == src:
                selected.append(d); seen.add(d["id"]); c += 1
                if c >= min_per_source:
                    break
    for d in scored:
        if len(selected) >= top_k:
            break
        if d["id"] not in seen:
            selected.append(d); seen.add(d["id"])
    selected.sort(key=lambda d: d.get("rerank_score", 0), reverse=True)
    return selected[:top_k]


def _has_scramble(text):
    for line in text.split("\n"):
        if re.match(r"^[a-z]\s\S", line.strip()):
            return True
    return False


def _analysis_ok(text):
    if "KEY FINDINGS" not in text or "RECOMMENDATION" not in text:
        return False
    rec = text.split("RECOMMENDATION:")[-1].strip()
    if len(rec) < 15:
        return False
    return not _has_scramble(text)


def confidence(docs):
    distinct = len({d["source"] for d in docs})
    sims = [d["similarity"] for d in docs if d.get("similarity") is not None]
    avg_sim = round(mean(sims), 3) if sims else 0.0
    if distinct >= 3 and avg_sim >= 0.45:
        label = "HIGH"
    elif distinct >= 2:
        label = "MEDIUM"
    else:
        label = "LOW"
    return {"label": label, "distinct_sources": distinct, "avg_similarity": avg_sim}


def ask_llm(prompt, think=False):
    max_tokens = 2048 if think else 1536
    resp = requests.post(
        OLLAMA_URL,
        json={"model": MODEL, "prompt": prompt, "stream": False, "think": think,
              "options": {"temperature": 0.2, "num_predict": max_tokens, "top_p": 0.9}},
        timeout=300,
    )
    return resp.json()["response"].strip()


def route_sources(question):
    prompt = f"""You are routing a strategic question to the right evidence sources.

Available sources and what each is best for:
- news: general business/market news and analyst commentary
- steam: player reviews and customer sentiment about the games
- sec: official SEC filings (risk factors, legal/financial disclosures)
- earnings_call: the CEO's own spoken words on strategy and financials
- gaming_press: specialist gaming journalism (IGN, GameSpot, etc.)
- rockstar_newswire: official first-party product announcements

QUESTION: {question}

Reply with ONLY a comma-separated list of the 1-4 most relevant source names
from the list above. No explanation."""
    raw = ask_llm(prompt, think=False).lower()
    picked = [s for s in KNOWN_SOURCES if s in raw]
    return picked if picked else list(KNOWN_SOURCES)


def build_context(docs):
    lines = []
    for i, d in enumerate(docs, 1):
        date = d["published"][:10] if d["published"] else "date unknown"
        lines.append(
            f"[{i}] SOURCE: {d['source']} | OUTLET: {d['outlet'][:50]} | DATE: {date}\n"
            f"    TITLE: {d['title'][:100]}\n"
            f"    TEXT: {d['text'][:600]}\n"
        )
    return "\n".join(lines)


def clean_output(text):
    cleaned = []
    for line in text.split("\n"):
        s = line.strip()
        if re.match(r"^[a-z]\s\S", s):
            continue
        if re.match(r"^[A-Z][A-Z\s]+:$", s):
            cleaned.append(s); continue
        if s.startswith("-"):
            c = s.lstrip("- ").strip()
            if len(c) >= 15:
                cleaned.append(f"- {c}")
            continue
        if len(s) >= 15 and not s.startswith("-"):
            cleaned.append(s)
    return "\n".join(cleaned)


def analyze(question, think=False):
    sources = route_sources(question)
    candidates = gather_candidates(question, sources, per_source=8)
    docs = rerank_diverse(question, candidates, sources, top_k=8, min_per_source=1)
    conf = confidence(docs)
    context = build_context(docs)

    prompt = f"""You are a strategic intelligence analyst advising the CEO of Take-Two Interactive.

Analyze the evidence below and answer the strategic question.

EVIDENCE-HANDLING RULES (follow strictly):
- Treat SOURCE 'rockstar_newswire' and 'sec' as AUTHORITATIVE (official company facts).
- Treat SOURCE 'gaming_press' and 'news' as commentary; older claims may be outdated rumor.
- When sources CONFLICT on a date or fact, prefer the AUTHORITATIVE source and the MOST RECENT date.
- Base every claim ONLY on the evidence. Cite source numbers like [1], [2].
- Be specific, concise, and actionable. No repetition. No contradictions.

EVIDENCE:
{context}

STRATEGIC QUESTION: {question}

Respond in EXACTLY this format, one clear sentence per bullet:

KEY FINDINGS:
- finding (cite source)
- finding (cite source)
- finding (cite source)

OPPORTUNITIES:
- opportunity
- opportunity

RISKS:
- risk
- risk

TRENDS:
- emerging trend or shift the CEO should watch
- emerging trend or shift the CEO should watch

RECOMMENDATION:
One clear, evidence-backed action the CEO should take.

PRIORITY: High
(replace High with Medium or Low based on urgency)

EXPECTED IMPACT:
One sentence: what improves if this recommendation is followed.

RISK ASSESSMENT:
One sentence: what is the downside or risk if this recommendation goes wrong.
"""
    response = ""
    for _ in range(2):
        response = clean_output(ask_llm(prompt, think=think))
        if _analysis_ok(response):
            break
    return {
        "question": question, "routed_to": sources, "confidence": conf,
        "response": response, "sources": docs, "n_sources": len(docs),
    }


def ceo_briefing(all_results):
    blocks = [f"THEME: {r['theme']}\n{r['response']}\n" for r in all_results]
    joined = "\n---\n".join(blocks)
    prompt = f"""You are the Chief of Staff to the CEO of Take-Two Interactive.
Below are strategic analyses. Synthesize them into ONE concise executive briefing.
Connect the dots across themes -- do not just repeat them.

ANALYSES:
{joined}

Write the briefing in EXACTLY this format:

TOP PRIORITY:
One sentence naming the single most important strategic priority right now.

TOP 3 ACTIONS (ranked):
1. action
2. action
3. action

BIGGEST RISK TO WATCH:
One sentence.

ONE-LINE CEO TAKEAWAY:
A single punchy sentence the CEO would remember.
"""
    briefing = ""
    for _ in range(2):
        briefing = clean_output(ask_llm(prompt, think=True))
        if not _has_scramble(briefing) and "TOP PRIORITY" in briefing:
            break
    return briefing


STRATEGIC_QUESTIONS = [
    {"theme": "GTA VI Launch Strategy",
     "question": "What is the confirmed GTA VI launch timing and what are the key strategic risks and opportunities around it?",
     "think": False},
    {"theme": "Player Sentiment",
     "question": "What do players think about Take-Two's recent games and what complaints are most common?",
     "think": False},
    {"theme": "Financial Health",
     "question": "What does Take-Two's financial performance and guidance say about its strategic position?",
     "think": False},
    {"theme": "Regulatory and Business Risks",
     "question": "What are the most significant business and regulatory risks facing Take-Two Interactive?",
     "think": False},
    {"theme": "Competitive Landscape",
     "question": "How is Take-Two positioned relative to competitors and what market trends are emerging?",
     "think": False},
    {"theme": "Emerging Trends",
     "question": "What technology, market, and customer behaviour trends should Take-Two's management monitor and act on in the next 12 months?",
     "think": False},
]


if __name__ == "__main__":
    results = []
    for i, q in enumerate(STRATEGIC_QUESTIONS, 1):
        print(f"\n{'='*64}")
        print(f"[{i}/{len(STRATEGIC_QUESTIONS)}] {q['theme']}")
        print(f"{'='*64}")
        print(f"Q: {q['question']}")
        print("   Agent routing sources + retrieving (hybrid) + re-ranking...")
        r = analyze(q["question"], think=q.get("think", False))
        results.append({**q, **r})
        print(f"   -> agent routed to: {r['routed_to']}")
        print(f"   -> confidence: {r['confidence']['label']} "
              f"({r['confidence']['distinct_sources']} sources, "
              f"avg_sim {r['confidence']['avg_similarity']})\n")
        print(r["response"])
        print("\n   EVIDENCE BEHIND CITATIONS:")
        for n, d in enumerate(r["sources"], 1):
            snippet = " ".join(d["text"][:200].split())
            print(f"   [{n}] {d['source']} | {d['outlet'][:40]} | {d['title'][:55]}")
            print(f"        \"{snippet}...\"")

    print(f"\n\n{'#'*64}")
    print("CEO EXECUTIVE BRIEFING (synthesis of all analyses)")
    print(f"{'#'*64}\n")
    briefing = ceo_briefing(results)
    print(briefing)

    out = Path("data/strategic_analysis.json")
    payload = {"analyses": results, "ceo_briefing": briefing}
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"\n\n{'='*64}")
    print(f"STRATEGIC ENGINE COMPLETE (v4 - autonomous, diversity-aware)")
    print(f"Saved -> {out}")
    print(f"{'='*64}")

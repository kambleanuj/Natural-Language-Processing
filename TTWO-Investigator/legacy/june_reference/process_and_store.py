"""
process_and_store.py
Task 2+3: Merge all 6 raw JSON files into one cleaned, deduped knowledge
repository, then embed every document and load into ChromaDB.

Pipeline:
  6 raw JSON files
      -> merge (unified schema already matches across all collectors)
      -> clean text (strip HTML from news/gaming-press/newswire snippets)
      -> dedupe (by id = MD5 hash of URL, so same article from two sources collapses)
      -> embed (sentence-transformers/all-MiniLM-L6-v2, free, runs on CPU)
      -> ChromaDB (local vector DB, no server needed, persists to disk)
"""

import json
import re
import hashlib
from pathlib import Path
from datetime import datetime, timezone

# ── Step 1: MERGE ────────────────────────────────────────────────────────────

RAW_FILES = [
    "data/news_raw.json",
    "data/steam_raw.json",
    "data/sec_raw.json",
    "data/earnings_calls_raw.json",
    "data/gaming_press_raw.json",
    "data/rockstar_newswire_raw.json",
]

print("=" * 60)
print("STEP 1: MERGING")
print("=" * 60)

all_docs = []
for filepath in RAW_FILES:
    p = Path(filepath)
    if not p.exists():
        print(f"  WARNING: {filepath} not found, skipping")
        continue
    docs = json.loads(p.read_text())
    print(f"  {filepath}: {len(docs)} docs")
    all_docs.extend(docs)

print(f"\n  Total before dedupe: {len(all_docs)} docs")

# ── Step 2: DEDUPE ───────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("STEP 2: DEDUPING")
print("=" * 60)

seen_ids = {}
for doc in all_docs:
    doc_id = doc.get("id", "")
    if not doc_id:
        # safety net: generate id from title+source if missing
        doc_id = hashlib.md5((doc.get("title","") + doc.get("source","")).encode()).hexdigest()[:12]
        doc["id"] = doc_id
    if doc_id not in seen_ids:
        seen_ids[doc_id] = doc

deduped_docs = list(seen_ids.values())
removed = len(all_docs) - len(deduped_docs)
print(f"  Removed {removed} duplicates")
print(f"  Unique documents: {len(deduped_docs)}")

# ── Step 3: CLEAN TEXT ───────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("STEP 3: CLEANING TEXT")
print("=" * 60)

def clean_text(text: str) -> str:
    """
    Strip HTML tags and decode common HTML entities.
    News, gaming-press, and newswire text fields contain raw HTML snippets
    (e.g. <b>GTA VI</b>, <a href=...>). SEC, earnings calls, and Steam
    reviews are already plain text, so this is a no-op for those.
    """
    if not text:
        return ""
    # remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # decode common HTML entities
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    text = text.replace("&quot;", '"').replace("&#39;", "'").replace("&nbsp;", " ")
    # collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text

short_count = 0
for doc in deduped_docs:
    doc["text"] = clean_text(doc.get("text", ""))
    if len(doc["text"]) < 50:
        short_count += 1

print(f"  Text cleaned for {len(deduped_docs)} documents")
print(f"  Documents with very short text (<50 chars): {short_count}")

# source breakdown
from collections import Counter
source_counts = Counter(d.get("source", "unknown") for d in deduped_docs)
print("\n  Source breakdown after merge + dedupe:")
for source, count in source_counts.most_common():
    print(f"    {source}: {count}")

# ── Save merged file ─────────────────────────────────────────────────────────

Path("data").mkdir(exist_ok=True)
merged_path = Path("data/merged_knowledge_base.json")
merged_path.write_text(json.dumps(deduped_docs, indent=2, ensure_ascii=False))
print(f"\n  Saved {len(deduped_docs)} docs -> {merged_path}")

# ── Step 4: EMBED + LOAD INTO CHROMADB ───────────────────────────────────────

print("\n" + "=" * 60)
print("STEP 4: EMBEDDING + LOADING INTO CHROMADB")
print("=" * 60)
print("  Loading models (first run downloads ~90MB for MiniLM)...")

from sentence_transformers import SentenceTransformer
import chromadb

# MiniLM: fast, free, CPU-friendly, 384-dim vectors, good English quality.
# Specified in the project brief as an acceptable embedding model.
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
print("  Embedding model loaded.")

# ChromaDB in persistent mode: saves to disk so you don't re-embed every run.
client = chromadb.PersistentClient(path="data/chromadb")

# Drop + recreate collection so re-runs are always clean
try:
    client.delete_collection("ttwo_knowledge")
except:
    pass
collection = client.create_collection(
    name="ttwo_knowledge",
    metadata={"hnsw:space": "cosine"}  # cosine similarity for semantic search
)
print("  ChromaDB collection created.")

# Embed + insert in batches of 256 (avoids memory spikes on large collections)
BATCH_SIZE = 256
total = len(deduped_docs)
inserted = 0

print(f"\n  Embedding {total} documents in batches of {BATCH_SIZE}...")
print("  (This will take 5-15 minutes on CPU — the bar below shows progress)\n")

for batch_start in range(0, total, BATCH_SIZE):
    batch = deduped_docs[batch_start : batch_start + BATCH_SIZE]

    # Build the text to embed: title + text gives richer semantic signal
    # than text alone, especially for short news snippets.
    texts_to_embed = [
        f"{d.get('title', '')} {d.get('text', '')}".strip()
        for d in batch
    ]

    embeddings = model.encode(
        texts_to_embed,
        show_progress_bar=False,
        batch_size=64,
    ).tolist()

    collection.add(
        ids=[d["id"] for d in batch],
        embeddings=embeddings,
        documents=[d.get("text", "")[:2000] for d in batch],  # ChromaDB stores this for retrieval
        metadatas=[
            {
                "source":      d.get("source", ""),
                "source_type": d.get("source_type", ""),
                "outlet":      str(d.get("outlet", "")),
                "title":       d.get("title", "")[:200],
                "url":         d.get("url", "")[:500],
                "published":   d.get("published", ""),
            }
            for d in batch
        ],
    )

    inserted += len(batch)
    pct = inserted / total * 100
    bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
    print(f"  [{bar}] {inserted}/{total} ({pct:.0f}%)", end="\r")

print(f"\n\n  Done! Inserted {inserted} documents into ChromaDB.")

# ── Sanity check: run a test query ───────────────────────────────────────────

print("\n" + "=" * 60)
print("SANITY CHECK: test semantic query")
print("=" * 60)

test_query = "GTA VI release date and launch strategy"
query_embedding = model.encode([test_query]).tolist()

results = collection.query(
    query_embeddings=query_embedding,
    n_results=5,
    include=["documents", "metadatas", "distances"],
)

print(f"\n  Query: '{test_query}'")
print(f"  Top 5 results:\n")
for i, (doc, meta, dist) in enumerate(zip(
    results["documents"][0],
    results["metadatas"][0],
    results["distances"][0],
)):
    print(f"  [{i+1}] similarity: {1-dist:.3f}")
    print(f"       source: {meta['source']} | outlet: {meta['outlet'][:50]}")
    print(f"       title:  {meta['title'][:80]}")
    print(f"       text:   {doc[:120]}...")
    print()

print("=" * 60)
print("PIPELINE COMPLETE")
print(f"  Merged JSON : data/merged_knowledge_base.json")
print(f"  Vector DB   : data/chromadb/")
print(f"  Documents   : {inserted}")
print(f"  Ready for Task 4: Strategic Engine + RAG queries")
print("=" * 60)

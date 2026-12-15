"""Chunking: cleaned documents -> passages for retrieval.

How it works (simple on purpose, so it can be explained in the oral exam):
  1. cut each page into "units" = paragraphs (split on blank lines, then on single
     newlines if a paragraph is huge); a unit longer than the target is cut into word windows;
  2. pack units greedily until the chunk reaches about `target_words`;
  3. start the next chunk with the last unit(s) of the previous one if they fit in
     `overlap_words` (so a fact at a boundary is still found);
  3b. a chunk under MIN_WORDS (a lone heading) takes the next unit too;
  4. chunks never cross a page, so every chunk knows its page number.

Every chunk stores char_start/char_end into the cleaned document text, and
doc_text[char_start:char_end] == chunk text. That is what makes answers traceable.
The chunk size is a parameter on purpose: section G compares several sizes.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from ttwo.ingest.clean import CLEAN_VERSION, PROCESSED

_WORD = re.compile(r"\S+")
MIN_WORDS = 20
KEEP_META = ("source_type", "publisher", "title", "published", "url")


def _units(text: str, base: int, max_words: int) -> list[tuple[int, int, int]]:
    """(start, end, n_words) spans in document offsets for one page."""
    spans = []
    for para in re.finditer(r"[^\n]+(?:\n(?!\n)[^\n]*)*", text):      # blocks without blank lines
        lines = [para] if len(_WORD.findall(para.group())) <= max_words else \
            list(re.finditer(r"[^\n]+", para.group()))
        for ln in lines:
            s0 = para.start() + (ln.start() if ln is not para else 0)
            words = [(s0 + w.start(), s0 + w.end()) for w in _WORD.finditer(ln.group())]
            for i in range(0, len(words), max_words):          # very long line: word windows
                w = words[i:i + max_words]
                if w:
                    spans.append((base + w[0][0], base + w[-1][1], len(w)))
    return spans


def chunk_doc(doc: dict, target_words: int = 200, overlap_words: int = 40) -> list[dict]:
    text = doc["text"]
    pages = doc["clean"]["pages"] or [{"page": None, "start": 0}]
    chunks = []
    for k, pg in enumerate(pages):
        end = pages[k + 1]["start"] - 2 if k + 1 < len(pages) else len(text)
        units = _units(text[pg["start"]:end], pg["start"], target_words)
        i = 0
        while i < len(units):
            j, words = i, 0
            # a heading alone is useless: keep adding while the chunk is under MIN_WORDS,
            # even if that goes up to MIN_WORDS over the target
            while j < len(units) and (words < MIN_WORDS or words + units[j][2] <= target_words):
                words += units[j][2]
                j += 1
            s, e = units[i][0], units[j - 1][1]
            chunks.append({"page": pg["page"], "char_start": s, "char_end": e,
                           "n_words": words, "text": text[s:e]})
            if j >= len(units):
                break
            # overlap: step back over trailing units that fit in overlap_words
            back, ow = j, 0
            while back - 1 > i and ow + units[back - 1][2] <= overlap_words:
                back -= 1
                ow += units[back][2]
            i = back
    out = []
    for n, c in enumerate(chunks):
        out.append({"chunk_id": f"{doc['doc_id']}:{n:04d}", "doc_id": doc["doc_id"], **c,
                    **{k: doc.get(k) for k in KEEP_META}, **doc["norm"]})
    return out


def run(docs_path: Path, out_path: Path, target_words: int, overlap_words: int) -> dict:
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            done.add(json.loads(line)["doc_id"])
    stats = {"docs_added": 0, "docs_already_done": 0, "chunks_added": 0}
    with out_path.open("a", encoding="utf-8") as f:
        for line in docs_path.read_text(encoding="utf-8").splitlines():
            doc = json.loads(line)
            if doc["doc_id"] in done:
                stats["docs_already_done"] += 1
                continue
            for c in chunk_doc(doc, target_words, overlap_words):
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
                stats["chunks_added"] += 1
            done.add(doc["doc_id"])
            stats["docs_added"] += 1
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Chunk cleaned documents")
    ap.add_argument("--dir", type=Path, default=PROCESSED / CLEAN_VERSION)
    ap.add_argument("--words", type=int, default=200)
    ap.add_argument("--overlap", type=int, default=40)
    a = ap.parse_args(argv)
    out = a.dir / f"chunks_w{a.words}_o{a.overlap}.jsonl"
    stats = run(a.dir / "docs.jsonl", out, a.words, a.overlap)
    print(json.dumps({**stats, "file": str(out)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

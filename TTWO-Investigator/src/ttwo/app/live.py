"""Live mode: add an uploaded document to the running search indexes without rebuilding anything (section A).

The frozen snapshot on disk is never changed. An upload goes through the same stations as the corpus:
  1 extract    text from PDF (text layer, OCR for image pages if Tesseract is installed), HTML or TXT  (ttwo.collect.inbox)
  2 clean      the same page-level fixes as the corpus                                            (ttwo.ingest.clean)
  3 classify   document type: TF-IDF + logistic regression trained on the snapshot's 131 documents,
               with the keyword rules shown next to it                                              (ttwo.ingest.classify)
  4 duplicates MinHash + LSH against every snapshot document and earlier uploads                    (ttwo.ingest.dedup)
  5 entities   gazetteer NER + relation patterns                                                     (ttwo.ingest.entities / relations)
  6 index      200-word chunks added IN MEMORY to BM25, LSA (folded in), dense and the relationship index
Uploads are saved under data/live/ (files + one JSON line per processed document) and re-indexed when the app starts,
so live mode survives a restart. Evaluation never uses live data (it always loads the snapshot alone).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

from ttwo.collect.inbox import SUPPORTED, extract_text
from ttwo.collect.take_two_ir import identify
from ttwo.ingest import classify, dedup
from ttwo.ingest import entities as E
from ttwo.ingest import relations as R
from ttwo.ingest.chunk import chunk_doc
from ttwo.ingest.clean import clean_doc, fiscal_year, quarter_of_period_end

LIVE = Path(os.environ.get("TTWO_LIVE_DIR", "data/live"))   # override for tests / a clean demo
FAMILY = {"10-K": "sec", "10-Q": "sec", "8-K": "sec", "subsidiary_list": "sec", "news_article": "news"}
_PERIOD_END = re.compile(r"(?i)(?:quarter|period|fiscal year) ended (january|february|march|april|may|june|july|august|september|"
                         r"october|november|december) (\d{1,2}), (20\d\d)")
_MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august", "september",
                                       "october", "november", "december"], 1)}


def guess_period(text: str) -> tuple[str | None, str | None]:
    """Reported period from the text: release/deck headers first, then 'quarter ended <date>'."""
    hit = identify(text[:3000])
    if hit and hit[0].startswith("Q"):
        return hit[0], "text header"
    m = _PERIOD_END.search(text[:6000])
    if m:
        d = f"{m.group(3)}-{_MONTHS[m.group(1).lower()]:02d}-{int(m.group(2)):02d}"
        q = quarter_of_period_end(d)
        if q:
            return q, f"'{m.group(0)}'"
    return None, None


class LiveCorpus:
    def __init__(self, searcher, snapshot_docs: list[dict], root: Path = LIVE):
        self.s, self.root = searcher, root
        self.snapshot_docs = snapshot_docs
        self.docs: list[dict] = []           # processed uploads (without text)
        self._clf = None
        self._dedup = None

    # ------------------------------------------------------------------ models built on first use
    def classifier(self):
        if self._clf is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            # same configuration as experiments/a_doc_classification.py (tfidf_lr), trained on all snapshot documents
            m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, lowercase=True),
                              LogisticRegression(C=10.0, max_iter=2000, class_weight="balanced", random_state=0))
            m.fit([classify.model_text(d["text"]) for d in self.snapshot_docs], [classify.gold_label(d) for d in self.snapshot_docs])
            self._clf = m
        return self._clf

    def dedup_index(self) -> dedup.DedupIndex:
        if self._dedup is None:
            self._dedup = dedup.DedupIndex()
            for d in self.snapshot_docs:
                self._dedup.add(d["doc_id"], d["text"])
        return self._dedup

    def title_of(self, doc_id: str) -> str:
        for d in self.snapshot_docs:
            if d["doc_id"] == doc_id:
                return f"{d['title']} ({d['publisher']}, {d['published']})"
        for d in self.docs:
            if d["doc_id"] == doc_id:
                return f"{d['title']} (upload)"
        return doc_id

    # ------------------------------------------------------------------ the stations
    def ingest(self, name: str, data: bytes, meta: dict) -> dict:
        """Run every station on one uploaded file. Returns a report the app shows station by station."""
        report, t0 = {"file": name, "stations": []}, time.perf_counter()

        def station(key, title, ok, result, **extra):
            report["stations"].append({"key": key, "title": title, "ok": ok, "result": result, **extra})

        ext = Path(name).suffix.lower()
        if ext not in SUPPORTED:
            station("extract", "Extract text", False, f"unsupported file type {ext or '(none)'}; use PDF, HTML, TXT or MD")
            return report
        sha = hashlib.sha256(data).hexdigest()
        doc_id = "live_" + sha[:12]
        if any(d["doc_id"] == doc_id for d in self.docs):
            station("extract", "Extract text", False, "this exact file was already uploaded")
            return report
        files = self.root / "files"
        files.mkdir(parents=True, exist_ok=True)
        path = files / f"{sha[:16]}{ext}"
        path.write_bytes(data)
        try:
            text, xmeta = extract_text(path)
        except Exception as e:  # noqa: BLE001 - report any extraction failure to the user
            station("extract", "Extract text", False, f"could not read the file: {e}")
            return report
        if len(text.strip()) < 200:
            station("extract", "Extract text", False, f"only {len(text.strip())} characters of text found (scanned PDF without OCR?)")
            return report
        pages = xmeta.get("n_pages")
        station("extract", "Extract text", True, f"{len(text):,} characters" + (f", {pages} pages" if pages else "") +
                (f", OCR on pages {xmeta['ocr_pages']}" if xmeta.get("ocr_pages") else ""))

        title = meta.get("title") or Path(name).stem
        raw = {"doc_id": doc_id, "source_type": "company_upload", "publisher": meta.get("publisher") or "Uploaded",
               "title": title, "published": meta.get("published") or time.strftime("%Y-%m-%d"), "url": meta.get("url") or "",
               "text": text, "meta": {**xmeta, "uploaded_name": name}, "content_sha256": hashlib.sha256(text.encode()).hexdigest()}
        doc, stats = clean_doc(raw)
        station("clean", "Clean", True, f"{sum(stats.values())} fixes" + (f" ({', '.join(f'{k} {v}' for k, v in stats.most_common(3))})" if stats else ""))

        clf = self.classifier()
        probs = clf.predict_proba([classify.model_text(doc["text"])])[0]
        best = probs.argmax()
        label, rule = str(clf.classes_[best]), classify.rule_baseline(doc["text"])
        period, period_src = guess_period(doc["text"])
        doc["norm"] = {"source_family": FAMILY.get(label, "company_ir"), "doc_type": label, "reported_period": period,
                       "period_source": period_src, "fiscal_year_published": fiscal_year(doc["published"])}
        station("classify", "Classify", True, f"{label} (p = {probs[best]:.2f}); keyword rules say {rule}",
                agree=bool(label == rule))

        dups = self.dedup_index().add(doc_id, doc["text"])
        station("dedup", "Duplicates", True, "no near-duplicate in the corpus" if not dups else
                "; ".join(f"{d['kind']} copy of {self.title_of(d['other'])} (Jaccard {d['jaccard']})" for d in dups[:3]),
                duplicates=[{**d, "title": self.title_of(d["other"])} for d in dups])

        matcher = self.s.matcher
        ents = E.extract_entities(doc["text"], matcher)
        rels = R.extract_relations(doc["text"], ents, period)
        for r in rels:
            r["doc_id"] = doc_id
            r["evidence"] = doc["text"][r["sentence"][0]:r["sentence"][1]]
        named = sorted({e.entity_id for e in ents if ":" in e.entity_id})
        station("entities", "Entities and relations", True, f"{len(ents)} entities ({len(named)} distinct names), {len(rels)} relations",
                examples=named[:8])

        chunks = chunk_doc(doc)
        rec = {"doc_id": doc_id, "title": title, "publisher": raw["publisher"], "published": raw["published"], "file": name,
               "label": label, "rule_label": rule, "reported_period": period, "duplicates": [d["other"] for d in dups],
               "n_chunks": len(chunks), "uploaded": time.strftime("%Y-%m-%d %H:%M"),
               "chunks": chunks, "entities": [e.as_dict() for e in ents], "relations": rels}
        t1 = time.perf_counter()
        self._index(rec)
        station("index", "Index", True, f"{len(chunks)} chunks added to BM25, LSA, dense and the relationship index in "
                f"{1000 * (time.perf_counter() - t1):.0f} ms; searchable now")
        with (self.root / "docs.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        report.update({"doc_id": doc_id, "seconds": round(time.perf_counter() - t0, 2), "metadata": self.public(rec)})
        return report

    def _index(self, rec: dict) -> None:
        s, chunks = self.s, rec["chunks"]
        for c in chunks:
            s.chunks.append(c)
            s.by_id[c["chunk_id"]] = c
            s.bm25.add(c["chunk_id"], c["title"] + "\n" + c["text"])
        ids = [c["chunk_id"] for c in chunks]
        s.lsa.add(ids, [c["title"] + "\n" + c["text"] for c in chunks])
        if s.dense is not None:
            s.dense.add(ids, [c["text"] for c in chunks])
        s.structured.add_doc(chunks, rec["entities"], rec["relations"])
        self.docs.append({k: v for k, v in rec.items() if k not in ("chunks", "entities", "relations")})

    def load_saved(self) -> int:
        p = self.root / "docs.jsonl"
        if not p.exists():
            return 0
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec["doc_id"] not in {d["doc_id"] for d in self.docs}:
                    self._index(rec)
        return len(self.docs)

    def set_metadata(self, doc_id: str, fields: dict) -> dict:
        """Correct a live document's metadata (publisher, published, reported_period, doc_type) in the running indexes."""
        allowed = {"publisher", "published", "reported_period", "doc_type", "title"}
        fields = {k: (v or None) for k, v in fields.items() if k in allowed}
        for c in self.s.chunks:
            if c.get("doc_id") == doc_id:
                c.update(fields)
        for d in self.docs:
            if d["doc_id"] == doc_id:
                d.update({("label" if k == "doc_type" else k): v for k, v in fields.items()})
                return self.public(d)
        raise KeyError(doc_id)

    @staticmethod
    def public(rec: dict) -> dict:
        return {k: rec.get(k) for k in ("doc_id", "title", "publisher", "published", "file", "label", "rule_label",
                                        "reported_period", "duplicates", "n_chunks", "uploaded")}

# Dataset: sources, preprocessing and access

The evaluation corpus is the frozen snapshot **`snap_2026-12-11b`** (id **`f8bea7c6d220`**): 131 documents,
4,579 chunks of 200 words. Its manifest (content hashes of every raw and processed file) is in
[`dataset/manifest_snap_2026-12-11b.json`](dataset/manifest_snap_2026-12-11b.json); `python -m ttwo.snapshot verify
snap_2026-12-11b` checks a rebuilt copy against it.

## 1. Sources

| source | content | documents | format | rights | included here? |
|---|---|---|---|---|---|
| SEC EDGAR (CIK 0000946581) | 10-K, 10-Q, 8-K and exhibits (press releases, investor decks, subsidiary list), FY2025 – Nov 2026; XBRL company facts | 56 | HTML / iXBRL, JSON | public US government data; SEC fair-access rules (declared User-Agent, ≤ 10 requests/s) | **yes**: [`dataset/sec/`](dataset/sec/) |
| Take-Two investor relations | earnings releases, earnings and investor decks, prepared remarks, 11 quarters (Q4 FY24 – Q2 FY27) | 43 PDFs | PDF (242 pages scanned → OCR) | copyrighted; site terms restrict automated collection and generative-AI use; saved by hand for non-commercial university research | **no**: link list [`configs/sources/take_two_ir_links.csv`](configs/sources/take_two_ir_links.csv) |
| news outlets | GameSpot, Variety, IGN, GamesIndustry.biz, The Game Business, heise, Investor's Business Daily, GamesBeat, … around 8 events (GTA VI delays and launch, quarterly results) | 32 | PDF (browser print) / text | copyrighted; many sites block automated crawlers | **no**: link list [`configs/sources/news_links.csv`](configs/sources/news_links.csv) |

Scope, entity list and known limitations: [`docs/SCOPE.md`](docs/SCOPE.md). Legal status of every source:
[`docs/SOURCES.md`](docs/SOURCES.md).

## 2. How to obtain and rebuild the corpus

```bash
# 1. SEC (or use the copy in dataset/sec/: copy it to data/raw/sec/)
echo 'TTWO_USER_AGENT="Your Name your.email@example.com"' > .env
.venv/bin/python -m ttwo.collect.sec_edgar --since 2024-04-01 --forms 10-K 10-Q 8-K

# 2. Take-Two IR: open each URL in configs/sources/take_two_ir_links.csv in a browser, save the PDF, then
.venv/bin/python -m ttwo.collect.take_two_ir ~/Downloads/*.pdf      # identifies quarter + type from the content
.venv/bin/python -m ttwo.collect.inbox                              # imports into data/raw/inbox/

# 3. News: fetch only where robots.txt allows; save the rest by hand (browser "print to PDF") into data/inbox/
.venv/bin/python -m ttwo.collect.news_fetch --check-only            # shows which outlets allow automated access
.venv/bin/python -m ttwo.collect.news_fetch
.venv/bin/python -m ttwo.collect.inbox

# 4. Preprocess, extract, chunk, freeze
.venv/bin/python -m ttwo.ingest.clean --out data/processed/clean_v3
.venv/bin/python -m ttwo.ingest.extract --dir data/processed/clean_v3
.venv/bin/python -m ttwo.ingest.chunk --dir data/processed/clean_v3
.venv/bin/python -m ttwo.snapshot make snap_2026-12-11b --processed data/processed/clean_v3
.venv/bin/python -m ttwo.snapshot verify snap_2026-12-11b
```
Web pages change over time; a document saved on another day can differ, which the hash check will report.
The search indexes are built automatically the first time the application or an experiment loads the snapshot.

## 3. Preprocessing (what happens to each document)
1. **Provenance** record per document (source type, publisher, URL, title, published date, fetched time, licence
   note, sha256 of the content). Raw stores are append-only and never overwritten.
2. **Extraction**: PDF text layer; OCR with Tesseract for image-only pages; HTML → text (the hidden iXBRL header of
   SEC filings is dropped); news pages trimmed to the article body (rules + `configs/cleaning/news_spans.csv`).
3. **Cleaning** (`clean_v3`): whitespace and page-break repair, hyphenation, boilerplate removal, reported fiscal
   period from the document (Take-Two's fiscal year ends 31 March).
4. **Classification** into 9 document types; **near-duplicate** pairs (copy / template / overlap) recorded, not
   deleted, so a fact repeated in an IR release and its SEC copy is recognised as the same evidence.
5. **Entities and relations** with the gazetteer `configs/entities/gazetteer.csv` (234 entities, 140 subsidiaries
   from the 10-K Exhibit 21.1).
6. **Chunking**: 200 words with 40-word overlap (400/60 kept for the chunk-size experiment); each chunk keeps title,
   type, publisher, date and period.

## 4. Evaluation data (included)
- `eval/drafts/queries_draft.jsonl`: 69 questions (50 test / 19 dev, split fixed before checking), each with a
  reference answer, type, answerability, contradiction label and verbatim evidence (document id, character span,
  quote, chunk ids). Drafted with AI help, **all 69 checked by the author** (`status: checked`,
  `eval/drafts/queries_check_anuj_2026-12-12.csv`). Test questions were never used for training or tuning.
- `eval/drafts/claim_pairs_checked.jsonl`: 21 natural statement pairs with contradiction labels checked by the author.
- `eval/blind/`: 60 blind statement pairs for the contradiction checker.
- `eval/grading/`: blind manual grading of 175 system answers and its key; `eval/drafts/a_relations_review_*.csv`:
  50 graded relation extractions.
- Training data for TriGate (586 automatically labelled "bank" questions) is generated from the corpus by
  `src/ttwo/gate/bank.py` and is not part of the evaluation set.

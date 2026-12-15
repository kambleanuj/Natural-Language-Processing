# AI usage log (feeds the exam's AI usage declaration)

Be specific and honest. One entry per significant AI-assisted component. Update the
"Verification" and "Corrections" fields as soon as they are known, not at the end.

| Field | Meaning |
|---|---|
| Date | When it was generated |
| Tool / model | e.g. Claude (Sonnet 5.5) in a chat session; Claude Code |
| Component | File or artifact |
| Prompt summary | What Anuj asked for |
| Verification | What was run or checked, and by whom |
| Corrections | What had to be fixed afterwards |

## Entries

### 2026-12-10 - Project scaffold, scope and source documents
- Tool / model: Claude (Sonnet 5.5), chat session
- Component: `README.md`, `docs/SCOPE.md`, `docs/SOURCES.md`, `CLAUDE.md`
- Prompt summary: turn the exam brief into a project plan; set up scope, source manifest and a
  briefing for Claude Code.
- Verification: SEC fair-access facts and Take-Two's CIK and fiscal year end were checked against
  SEC pages found by web search. Entity lists and source legal status are marked as unverified
  where they come from memory. **Anuj has not yet reviewed these documents.**
- Corrections: none yet.

### 2026-12-10 - Shared collector utilities and SEC EDGAR collector
- Tool / model: Claude (Sonnet 5.5), chat session
- Component: `src/ttwo/collect/common.py`, `src/ttwo/collect/sec_edgar.py`,
  `tests/test_collect_offline.py`
- Prompt summary: start the data foundation with provenance logging and an incremental store.
- Verification: 9 offline tests on synthetic data pass. **Not yet run against live SEC data.**
- Corrections: fixed a retry-timeout bug in `PoliteSession.get` and a vacuous assertion in a test
  during the same session.

### 2026-12-10 - Local setup and first live SEC trial (Claude Code, Mac mini)
- Tool / model: Claude Code (Opus 5.5), desktop app session on the Mac mini
- Component: `.venv` (Python 3.12 via uv), `.env` loader in `common.get_user_agent`,
  `sec_edgar.exhibits_from_index_html` + `WANTED_EXHIBITS`, dated `companyfacts_<date>.json`,
  XML-as-HTML warning filter in `common.html_to_text`, 2 new tests + 1 test fix.
- Prompt summary: Anuj asked to set up the project, list possible sources, and (after his explicit
  permission) run a 3-filing trial against live SEC EDGAR.
- Verification: offline tests 9/9 pass on this Mac before changes, 11/11 after. Live trial (first
  run against real SEC data): 6 documents in `data/raw/sec_trial/` (3 x 8-K, Q4 FY24 earnings
  release EX-99.1, FY24 10-K, its EX-21.1 subsidiary list) + company facts JSON. Claude inspected
  the text by eye (clean, no hidden iXBRL facts; "$1.35 billion fourth quarter Net Bookings" and
  "GAAP net revenue decreased 3% to $1.40 billion" extracted intact). **Anuj has not yet reviewed
  the trial output.** Full collection not yet run.
- Corrections (bugs found by the live trial, all in the earlier cloud-session code):
  1. Press-release exhibits were picked by file name ("ex99"); the real Q4 FY24 release is named
     `ttwo4q24earningsrelease.htm`, so 0 releases would have been collected. Fixed: read the
     official "Type" column of the EDGAR `-index.html` page instead.
  2. `companyfacts.json` was overwritten on every run (breaks the never-overwrite-raw rule).
     Fixed: one dated file per day; existing files are kept.
  3. Module could not be run with `python -m` without `PYTHONPATH=src` (package not installed).
     Not fixed yet; runs use `PYTHONPATH=src`.
  4. My `.env` fallback broke `test_user_agent_required` (it found the real `.env`); fixed by
     running that test in an empty temp folder.

### 2026-12-10 - Full SEC EDGAR collection (with Anuj's explicit permission)
- Tool / model: Claude Code (Opus 5.5), Mac mini
- Component: `data/raw/sec/docs.jsonl` (56 documents), `data/raw/sec/companyfacts_2026-12-10.json`
- Command: `PYTHONPATH=src .venv/bin/python -m ttwo.collect.sec_edgar --since 2024-04-01 --out data/raw/sec`
  (forms 10-K, 10-Q, 8-K; 20.7 s wall time; 0 errors).
- Result: 36 filings (25 x 8-K, 8 x 10-Q, 3 x 10-K; 2024-04-01 to 2026-11-20) -> 36 primary
  documents + 17 EX-99.1 press releases + 3 EX-21.1 subsidiary lists; ~2.96M characters;
  56 unique content hashes and URLs.
- Verification (by Claude, script output): every 8-K with Item 2.02 (results of operations) has an
  EX-99.1 release (11 quarters, Q4 FY24 to Q2 FY27); no document under 1,500 characters; spot
  check of the Q2 FY27 and GTA VI launch releases (see CLAUDE.md section 7). **Not yet reviewed by
  Anuj.**
- Known gaps: 8-Ks with other exhibit types (EX-10 contracts, EX-3 bylaws, EX-2.1 merger
  agreement) are deliberately not collected; 10-Q exhibits are not collected.
- Corrections: none in this run.

### 2026-12-10 - Source terms checks (S3 Take-Two IR, S4 Rockstar Newswire, S5 Google News RSS)
- Tool / model: Claude Code (Opus 5.5) with the desktop app's built-in browser
- Component: notes in `docs/SOURCES.md`
- What was done: read each site's terms of service and robots.txt; listed what the IR site offers
  (no documents downloaded). Results: all three restricted for scripted collection; S3 and S4
  terms also prohibit use as "source material for ... Generative AI Tools".
- Verification: quotes copied from the live pages on 2026-12-10. Not legal advice; Anuj decided
  to skip S3 for now. Anuj pointed out that the checks conflated bot scraping with personal
  saving of pages; the plan changed to manual saving + an inbox importer, with the German
  research TDM exception (UrhG s.60d) to be confirmed with the professor. **Not yet confirmed.**

### 2026-12-10 - Inbox importer for hand-saved files
- Tool / model: Claude Code (Opus 5.5), Mac mini
- Component: `src/ttwo/collect/inbox.py`, `tests/test_inbox_offline.py`, `pyproject.toml`
  (editable install; replaces the `PYTHONPATH=src` workaround), `pypdf` added to requirements.
- Prompt summary: Anuj asked for a way to use sources that must not be scraped: he saves files by
  hand, the code imports them.
- Design: PDF (pypdf, page offsets kept for citations), HTML (existing `html_to_text`), TXT/MD;
  metadata from `data/inbox/sources.csv`, missing fields reported, not invented; originals copied
  to `data/raw/inbox/files/<hash>`; append-only store with exact-duplicate skip.
- Verification: 4 new offline tests on synthetic PDF/HTML/TXT (15/15 total pass). Smoke test on
  one real PDF (the exam brief, 4 pages) in a scratch folder: text and page offsets correct.
  **Not yet run on real Take-Two or news files.** No OCR: scanned PDFs are reported as errors.
- Corrections during development: page offsets would have shifted after blank pages (normalising
  collapses blank lines); fixed by leaving blank pages out and storing offset None.

### 2026-12-10 - First real inbox import (2 Take-Two IR PDFs saved by Anuj)
- Files: Q2 FY27 Earnings Presentation (16 pages, 11,060 chars), Investor Presentation November
  2026 (35 pages, 21,851 chars); saved manually by Anuj, copied into `data/inbox/`; URLs filled
  in by Claude from the links seen on the IR page on 2026-12-10.
- Verification: every page has a text layer (no OCR needed); page offsets checked on pages 3/6.
  Slide 3 "GAAP Net Revenue $1,497" (millions) matches the XBRL value 1,497,000,000 for
  2026-07-01..2026-09-30.
- Known issue (not fixed, belongs in the cleaning stage): letter-spaced slide text is extracted as
  "$ 1 , 4 9 7" and "T O"; pypdf layout mode fixes some rows but not all. Charts lose the link
  between numbers and labels. Prepared Remarks for Q2 FY27 not yet saved.

### 2026-12-10 - Take-Two IR staging tool + Q1 FY27 import
- Tool / model: Claude Code (Opus 5.5), Mac mini, built-in browser (read the IR earnings page)
- Component: `configs/sources/take_two_ir_links.csv` (44 links, Q4 FY24..Q2 FY27, with call dates
  read from the page), `src/ttwo/collect/take_two_ir.py` (identify file by first-page text, copy
  into inbox with a clean name, fill sources.csv), `tests/test_take_two_ir_offline.py`.
- Result: Q1 FY27 earnings deck (16 p), investor presentation Aug 2026 (35 p), prepared remarks
  (6 p), earnings release (12 p) imported; inbox now holds 7 documents. 19/19 offline tests pass.
- Corrections: (1) whitespace bug: "results for the\nfirst quarter" did not match; fixed with \s+.
  (2) the release title "Reports Results for **Fiscal** First Quarter 2027" was misread as the
  earnings deck; the deck file itself was not overwritten, but its `notes` field in sources.csv
  was, and the deck was imported with the wrong note. Fixed the pattern, added a conflict check
  (same target name, different file hash -> touch nothing), repaired sources.csv, and recorded the
  raw-record fix in `data/raw/inbox/corrections.jsonl` (raw docs.jsonl is not edited; the
  cleaning step must apply corrections). The Q4 wordings in the tests were assumptions; confirmed
  on the real Q4 FY26 files the same day (all 4 identified correctly, checked against page-1 text;
  inbox now 11 documents). Q3 FY26: the call script has no "SAFE HARBOR" heading, so the tool
  reported it as "unknown" (did not guess); identify() now also accepts a "Conference Call"
  heading, with the real text as a test. Inbox now 15 documents.

### 2026-12-10 - OCR fallback for image-only PDF pages (with Anuj's permission to install Tesseract)
- Tool / model: Claude Code (Opus 5.5), Mac mini
- Component: `brew install tesseract` (5.5.5, eng); `pypdfium2` + `Pillow` added to requirements;
  `inbox.pdf_pages_with_ocr` (pages with < 25 text-layer chars are rendered at 300 dpi and read with
  Tesseract psm 3; OCR text kept only if longer; `meta.ocr_pages` and `meta.ocr_engine` recorded);
  OCR test on a Pillow-generated image-only PDF; `scripts/setup_mac.sh` (idempotent setup).
- Why: Q4 FY25 and Q3 FY25 decks are exported as images (e.g. Q3 FY25 earnings deck 17/17 pages
  without a text layer).
- Verification: 20/20 offline tests pass. Real Q3 FY25 files: 4 identified and imported (deck
  17/17 pages OCR, investor deck 31/38 pages OCR). Spot check slide 3: OCR "GAAP Net Revenue $1,360"
  matches SEC XBRL 1,359,800,000 and the release text "$1.36 billion". One visible OCR error on
  the same slide: "Q3" read as "Qs". OCR quality on other slides is **not yet measured**.
- Q4 FY25 decks (found in "Desktop/untitled folder"): investor deck 28/35 pages OCR; earnings deck
  17/18 pages OCR, first identified as "unknown" because OCR put "TAKE-TWO INTERACTIVE" between
  "FISCAL 2025" and "RESULTS"; pattern relaxed, real OCR text added as a test. Slide 3 OCR values
  checked against SEC XBRL (Q4 = FY minus 9M): revenue $1,583M (XBRL 1,582.5), operating expenses
  $4,580M (4,580.2), net loss $(3,726)M (-3,726.2); all match. The large opex is real: $3,545.2M
  goodwill impairment in Q4 FY25. Inbox now 31 documents.
- Robustness fix: a file moved away during staging crashed the whole run (FileNotFoundError);
  `stage` now reports per-file errors and continues (test added). Identification now reads only
  the first 2 pages (OCR of 28 files: about 5.6 s instead of OCR of every page). Re-check of all
  28 files in "Desktop/untitled folder": all identical to the imported copies, 0 conflicts.
  21/21 tests pass.

### 2026-12-10 - Take-Two IR collection complete (Q2 FY25, Q1 FY25, Q4 FY24 batches)
- All files identified by content; "Take-Two_Interactive_4Q FY24 FINAL.pdf" (named like a deck) was
  correctly identified as the Q4 FY24 earnings release.
- OCR spot checks of results slides vs SEC XBRL: Q2 FY25 revenue $1,353M (1,353.1), opex $1,025M
  (1,025.1), net loss $(366)M (-365.5); Q1 FY25 $1,338M (1,338.2), $956M (956.0), $(262)M (-262.0).
  Typical OCR slips seen: "Q3"->"Qs", "Q1"->"Ql", "$( 2.08)".
- Coverage check against `configs/sources/take_two_ir_links.csv`: 43 of 44 documents (missing only
  the Q2 FY27 earnings release, deliberately); 821 pages, 242 via OCR, 862,493 characters; no
  metadata problems. **Anuj has not yet reviewed the extracted text.**

### 2026-12-11 - News link-downloader (built, not yet run on real articles)
- What: `src/ttwo/collect/news_fetch.py`, written by Claude (Opus 5.5, Claude Code) after Anuj
  asked for a faster alternative to saving every article as PDF and approved the design.
- Rules built in: honest user agent `ttwo-investigator-research/0.1` (no browser disguise, no
  personal e-mail); robots.txt read per site; a site that blocks well-known AI crawlers
  (ClaudeBot, anthropic-ai, Claude-Web, GPTBot, CCBot, Google-Extended) goes to a "save by hand"
  list even when our own agent is allowed; at least 5 s between requests and robots Crawl-delay
  honoured; no retry after 401/403/429 (a 429 pauses the whole site); pages with under 800
  characters of article text (paywall/consent pages) go to the manual list; Google News redirect
  links are refused. Raw HTML is stored once and never overwritten; article text is extracted
  with trafilatura 2.4.0 (cited); journalist names are not stored.
- `configs/sources/news_links.csv` got a `saved_as` column (E8 = "pdf", saved by hand, skipped).
- Verification: 10 offline tests with fake responses (robots variants, AI-crawler block,
  paywall, 429 pause, Google News link, date mismatch flag, no re-download). **Not yet run
  against any real website.** Earlier robots.txt check (2026-12-10): IGN and The Game Business
  block ClaudeBot/GPTBot, so they will land on the manual list.

### 2026-12-11 - Cleaning and chunking stage (clean_v1), run on real SEC + IR data
- What: `src/ttwo/ingest/clean.py` and `src/ttwo/ingest/chunk.py`, written by Claude.
- Fixes were chosen after counting real noise in the 43 IR documents: letter-spaced numbers
  ("$ 1 , 4 9 7"), "T O", "Ql", "$( 2.08)", OCR bullet "¢", line-break hyphens, repeated SEC
  "Table of Contents" links. "Qs"/"Qa" are deliberately NOT fixed (could be Q2 or Q3).
- Metadata: source family, doc type, reported fiscal quarter (10-Q/10-K from the SEC period;
  IR from the title; investor decks derived from the call date, labelled as derived; EX-99.1
  earnings releases from their text), fiscal year of publication. corrections.jsonl applied.
- Bug caught by a test before the real run: two neighbouring spaced prices were glued
  ("$1,497$1,420"); now split at every "$" and only well-formed numbers are joined.
- Chunker: paragraph units, greedy packing to a target word count, overlap, never across pages;
  char offsets so `doc_text[start:end] == chunk_text`. After the first real run 165/4,593 chunks
  were under 10 words (lone headings); a minimum of 20 words was added (65 remain: single-title
  slides such as "THANK YOU").
- Real run: 99 documents (56 SEC, 43 IR); fixes: 36 spaced numbers, 18 "TO", 5 "Ql", 7 "$( ",
  171 bullets, 195 hyphen breaks, 117 TOC links; 1 correction applied. Chunks: 4,429 (200 words,
  overlap 40) and 2,384 (400/60). Checks: 0 chunks whose offsets do not match their text; 0 "$ "
  spaced numbers left; all 11 10-Q/10-K and all 11 investor decks got the expected quarter; the
  6 EX-99.1 without a quarter are event press releases (not earnings), which is correct.
  40/40 tests pass. **Anuj has not yet reviewed the cleaned text.**

### 2026-12-11 - News collection (manual), news import, cleaning v2, first snapshot
- **Collection (by Anuj, guided by Claude):** 32 news items for E8, E9, E12, E17, E18, found via
  Google News date filters and saved by hand (30 browser PDFs, 2 copied texts). Claude picked
  articles from Anuj's screenshots, checked each file (text, URL, date) and recorded the links in
  `configs/sources/news_links.csv`. Corrections made: the Variety E9 URL was first typed from
  memory with a wrong article id, then replaced by the URL printed in the PDF; all URLs were
  re-checked against the PDFs. 5 items have no URL yet (not printed / truncated): marked.
- **Candidate cases found while checking (all to be verified by Anuj before any gold label):**
  Fightful "Friday, May 16" call date (call was Thursday May 15); GamesIndustry.biz E12 URL keeps
  the corrected wrong date "26 November"; KuCoin revenue -15.4% vs SEC table -15.6% (rounded
  figures give -15.25%); GamesIndustry "recurrent consumer spending grew double digits" = GTA
  series only (Prepared Remarks) vs company -5%/-9% (different_scope); Zacks "beat" (EPS vs
  consensus) vs GamesBeat "below expectations" (bookings vs guidance); IBD close -3.5% (Nov 9)
  vs +4.96% at 9:53 a.m. Nov 10 (different_period); Esquire "$3.79 billion in revenue" (it is
  retail sales); Sensor Tower ~$2.36B vs Take-Two $3.79B; GameDev.net near-copy of
  GamesIndustry.biz. Numbers were checked against `data/raw/sec` and `data/raw/inbox` by script.
- **Import:** files copied to `data/inbox_news/` with a generated `sources.csv` (file -> link
  row matched by event + outlet; all 32 matches printed and checked), imported with the existing
  inbox importer into `data/raw/news_manual/` (28 added, 4 "missing url" warnings).
- **Cleaning v2 (`clean_v2`, new module `src/ttwo/ingest/news_clean.py`):** ligature fix;
  browser print header/footer removed (print time kept in meta; it is NOT the publication date);
  article span from headline to last block of sentences; exact boilerplate lines; lines repeated
  in 2+ pages of the same outlet. Iterations, honestly: rule 1 kept 8 chars of one article and
  cut others mid-sentence; rule 2 (headline followed by most prose) still cut at page breaks;
  rule 3 adds a longer gap when text stops mid-sentence and keeps wrapped tail lines; a photo
  credit "©Rockstar Games" was wrongly treated as end of article (fixed: only "© 2026" or
  "Copyright"). A bug where the rule's own draft CSV acted as a human override was found and
  fixed (only rows with status other than "draft-auto" override). Result: 32 news docs; spans
  are generous (some tails still contain sidebars/comments). **Spans are drafts: Anuj must
  review `data/processed/clean_v2/news_review.md` and set checked spans in
  `configs/cleaning/news_spans.csv`.** Known wrong start: The Game Business E8 starts at a
  sub-heading.
- **Chunks (clean_v2):** 4,638 (200/40) and 2,533 (400/60), 0 offset mismatches.
- **Snapshot:** `src/ttwo/snapshot.py`; `snap_2026-12-11a`, snapshot_id 4640db5ef9c0 (processed
  copies read-only; raw stores hashed as append-only prefixes; 75 original files, configs and
  code hashed). Verified intact. This is the pre-review snapshot; after Anuj's span review a new
  snapshot will be made and used for evaluation.
- Tests: 48 pass (news cleaning 7, snapshot 1 new).

### 2026-12-11 - News article boundaries checked (clean_v3) and snapshot b
- At Anuj's request Claude checked all 32 news article boundaries by reading the printed pages
  (line-numbered views around the start and end of each article) and wrote them to
  `configs/cleaning/news_spans.csv` with status **checked-claude** (Claude-checked, not yet
  confirmed by Anuj). Problems found in the rule-drafted spans: wrong start in 4 pages (The Game
  Business E8 began 42 lines into the article; Shacknews after the headline; 3 GamesIndustry
  pages whose headline also appears in a menu above the article), endings running into
  sidebars/comments/other articles in most pages, and two pages containing a *different later
  article*: GamesIndustry E17 continued into a Dec 11, 2026 Network N layoffs story, Yahoo
  Finance showed a later Piscatella headline mid-article. TweakTown had a "Read more:" link to a
  later day-one-sales article inside a Nov 11 article; such lines are now dropped.
- Code changes in `news_clean.py`: "2@text" start (n-th occurrence), `drop_lines` column (short
  entries must equal the whole line, 3+ word entries may match its start; found during this work
  that prefix matching of short entries like "in-" would have deleted real lines), wrapped tail
  lines only when the next line starts lowercase/digit (a test showed the earlier rule appended
  "ADVERTISEMENT / Related Stories" lines), publisher-repeat rule limited to 3+ word lines (it had
  removed a real fragment "quarter)").
- Effect (news only): clean_v2 165,388 chars with 13 "December 2026" mentions in 5 articles
  (sidebars printed on 11 Dec 2026) -> clean_v3 120,632 chars with 1 mention (a legitimate
  "quarter ending December 31, 2026"). Chunks v3: 4,579 (200/40), 2,489 (400/60); 0 offset
  mismatches. 49 tests pass.
- New candidate case noticed while reading: KuCoin (machine-translated) says capital
  expenditures "raised to approximately $2.9 billion"; Zacks says about $290 million.
- Snapshot `snap_2026-12-11b`, snapshot_id f8bea7c6d220 (clean_v3), verified; snapshot a still
  intact. **Anuj has not yet confirmed the spans**; if he changes any, a clean_v4 + snapshot c
  follow.

### 2026-12-11 - Section A part 1: near-duplicate detection and document classification
- **Near-duplicates** (`src/ttwo/ingest/dedup.py`, written from scratch by Claude): word
  5-gram shingles, MinHash (k=128, h(x)=(a·x+b) mod 2^61-1, seed 13), LSH 32 bands × 4 rows,
  incremental index, exact Jaccard + containment on candidates. Pair types: copy / template /
  overlap.
  - Real run on clean_v3 (131 docs): 125 pairs above threshold (J>=0.5 or containment>=0.8);
    LSH found 125/125 of the pairs found by brute-force exact comparison (0 missed, 0 extra).
  - Copy detection vs a metadata-derived reference (IR earnings release + SEC EX-99.1 of the
    same quarter, 10 pairs): first version precision 0.16 (54 8-K cover pages called "copies"
    because periodic forms overlap ~92% in both directions); fixed by checking "template" (same
    publisher, same type, different date) before "copy": precision 1.00, recall 1.00 (10/10).
    Caveat: small, easy reference set.
  - Known limit (by design): GameDev.net rewrote the GamesIndustry.biz E17 article (Jaccard
    0.047): a paraphrase, not a copy. Lexical methods cannot see it; semantic similarity
    (section C) is the planned answer.
- **Document classification** (`src/ttwo/ingest/classify.py`, `experiments/a_doc_classification.py`,
  results `experiments/results/a_doc_classification_snap_2026-12-11b.json`): 9 labels from
  metadata (one manual override: 8-K exhibit of 2025-09-10 is an investor presentation, read
  by Claude). EDGAR wrapper line removed to prevent label leakage. Evaluated on the frozen
  snapshot f8bea7c6d220 with StratifiedGroupKFold (3 folds × seeds 0,1,2; copies grouped).
  - majority macro-F1 0.044; keyword rules 0.970 ± 0.000; TF-IDF(1-2 grams)+logistic
    regression 0.987 ± 0.000; ablation with EDGAR wrapper kept also 0.987 (the wrapper did not
    matter here, other cues are strong). Time split (train < 2026-01-01, test after; 83/48):
    TF-IDF+LR 1.000, rules 0.970.
  - Errors (TF-IDF+LR): the Sept 2025 investor deck predicted as earnings presentation; the GTA
    VI launch press release (2026-11-20) predicted as news (its content reads like news).
  - Honest caveats: the task is easy on this corpus; the rule baseline was written by Claude
    after seeing the data (its score is optimistic); a first rule version that searched for
    "Form 10-K" anywhere was wrong on 45/131 documents (disclaimers mention other forms) and was
    replaced by a cover-only version to avoid a straw-man baseline. std 0.000 means all three
    seeds made the same errors, not that the estimate is exact. Not yet tested on documents
    from other companies or unseen outlets.
- Installed scikit-learn 1.10.0 (cited; used for TF-IDF, logistic regression, CV). 53 tests pass.

### 2026-12-11 - Section A part 2: named entities and relationships (rule-based baseline)
- **Gazetteer** (`src/ttwo/ingest/build_gazetteer.py` -> `configs/entities/gazetteer.csv`, 234
  entities): 140 subsidiaries parsed from the latest 10-K Exhibit 21.1 (with jurisdiction; parser
  handles name/jurisdiction on one or two lines and "dba"/"t/a" trade names) and 2 officers from
  the 10-K signature page (status `official`); 92 curated rows written by Claude after counting
  mentions in the corpus (labels, studios, games, platforms, competitors, market-data firms,
  metrics, 3 more executives) with status `draft` until Anuj checks them. People limited to
  company executives (no journalists or analysts).
- **NER** (`src/ttwo/ingest/entities.py`): one alias regex, longest match first, short aliases
  and flagged ones ("Steam", "Mafia") case-sensitive; entity linking to canonical ids (GTA 6 /
  GTA VI / Grand Theft Auto VI -> one id). Regex values: MONEY, PERCENT, UNITS, DATE,
  FISCAL_PERIOD (incl. "Three Months Ended ..."), with normalised values ("$1.6 billion" =
  "$1,600 million" = USD 1600000000). Whole snapshot: 40,760 entities in about 2 s.
- **Relations** (`src/ttwo/ingest/relations.py`, run by `ttwo.ingest.extract`, incremental):
  metric_value 8,954 (6,296 marked table_row and kept apart; prose: guidance 1,031, level 834,
  prior 280, share 226, change_up 212, change_down 75), release_date 169, has_role 136,
  develops 6 (low recall, known).
- **Errors found and fixed during development:** role window +-60 chars gave Karl Slatoff
  Zelnick's title (now the title must touch the name); release dates paired by distance in
  release-schedule tables gave wrong pairs (now a launch verb must lie between game and date);
  "guidance" applied to the actual result in "Net Bookings of $1.35 billion, above our guidance
  range ..." (now only values after the guidance word); table rows detected by character share
  missed many tables (now by token share > 0.25); period of FY2025 impairment taken from the
  FY2026 document (statement-period patterns added).
- **Development sample (honest):** Claude read 30 random prose metric relations
  (`eval/drafts/a_relations_devset_used_by_claude.csv`): roughly 12/30 fully correct before
  fixes. Fixes made on these 30: "from" removed from the prior-year cue ("range from X to Y"),
  value-before-metric ("$1.74 billion in revenue"), subject after the metric ("net bookings for
  Toon Blast"), share ("accounted for 38%"), "$1.52 per share" -> EPS, trailing "guidance",
  "Q2" alone as a period. Because these 30 were used for development, they are NOT an
  evaluation. Still wrong on the dev set: flattened tables that pass the table filter, OCR
  slide text, foreign-exchange effect sentences, third-party estimates attributed to Take-Two.
- **Evaluation pending (gold):** `eval/drafts/a_relations_review.csv`, 50 new random relations
  (seed 7; 10 SEC, 10 IR, 10 news metric relations, 10 release dates, 10 roles), 0 overlap with
  the dev sentences; instructions in `README_a_relations_review.md`. **No precision number is
  claimed until Anuj has checked them.**
- Tests: 62 pass (9 new for entities/relations).

### 2026-12-11 - Section B: retrieval (BM25 from scratch, LSA, entity/relation retriever, router)
- Written by Claude: `src/ttwo/retrieval/` - `bm25.py` (Okapi BM25 from scratch: inverted index,
  IDF ln((N-df+0.5)/(df+0.5)+1), k1=1.5, b=0.75, incremental add, JSON save/load; maths in the
  docstring), `lsa.py` (TF-IDF + truncated SVD, 200 dims, fold-in for new chunks; scikit-learn),
  `structured.py` (entity/relation retriever over section A output: IDF-weighted linked
  entities + metric facts with period match + role/release facts), `temporal.py` (fiscal
  quarters/years with March 31 year end, calendar windows, "latest", "timeline"), `router.py`
  (rule-based query features -> retriever weights + reasons; query expansion; reciprocal rank
  fusion k=60), `search.py` (strategies bm25 / lsa / structured / hybrid / auto, CLI with
  --compare, indexes cached under data/indexes/).
- Smoke test on 5 hand-written questions (NOT an evaluation; no gold yet). Problems found and
  fixed: "Take-Two's" did not match "Take-Two" (possessive now stripped); "Q2 FY2027" did not
  match "second quarter of fiscal year 2027" (query expansion + period normalisation of facts);
  "Who is the CFO?" returned 8-K cover pages (role normalisation CFO = Chief Financial Officer).
  After the fixes the official Q2 FY27 SEC release is rank 1 for BM25 and the structured
  retriever and rank 4 in auto (news ranks above it). Tuning was stopped deliberately to avoid
  fitting 5 questions.
- Design decision: semantic retrieval uses LSA (no download). A pretrained transformer sentence
  encoder needs a model download (and PyTorch); it is planned as the 4th retriever and for the
  section G embedding comparison once Anuj approves the download.
- Latency (Mac mini, 4,579 chunks, 50 queries): median BM25 0.4 ms, LSA 0.6 ms, structured 0.4 ms,
  auto 1.6 ms (p95 2.4 ms). Laptop numbers not measured yet.
- Tests: 70 pass (8 new; BM25 checked against a hand calculation). A wrong test expectation
  for RRF (Claude assumed weight 3:1 would flip the winner; the maths says agreement wins:
  3/62 + 1/61 > 3/61) was corrected in the test, not in the code.
- Not done yet: retrieval metrics (needs the 50+ verified evaluation queries), the router has
  not been evaluated, dense embeddings not added.

### 2026-12-11 - Section B: dense retrieval with a pretrained sentence encoder
- Anuj approved the download. Installed sentence-transformers 6.3.0 with PyTorch 2.15.0 and
  transformers 5.27.1 (.venv now ~918 MB). Downloaded BAAI/bge-small-en-v1.5 (33M parameters,
  384-d, MIT licence; cite Xiao et al. 2023) from Hugging Face, revision
  5c38ec7c405ec4b44b94cc5a9bb96e735b38267a, 133 MB, into `models/hf` inside the project
  (git-ignored), loaded offline (HF_HUB_OFFLINE) so the laptop needs no internet.
- `src/ttwo/retrieval/dense.py` (Claude): query instruction prefix as required by bge,
  normalised embeddings, exact flat cosine search, embedding cache per snapshot/chunk file/
  model revision, incremental encoding of new chunks. Added as 4th retriever (`dense`) to
  search.py and the router; starting weights (bm25 1, dense 1, lsa 0.5, structured 1, with
  feature-based adjustments) are NOT tuned and are marked as such in the code.
- Bug introduced and fixed in the same session: an edit moved the time-filter code under the
  "dense unavailable" branch, so `auto` crashed (UnboundLocalError); restored.
- Measured on the Mac mini (MPS GPU): encoding 4,579 chunks 24.9 s once; later starts 0.6 s from
  cache; median query latency dense 4.4 ms, auto 7.2 ms (first query ~100 ms warm-up). Laptop
  not measured.
- Smoke check only (no gold yet): for "How did sales of GTA 6 compare with estimates from
  analysts?" dense ranks the Pillitteri article (Take-Two $3.79B vs Sensor Tower $2.36B) first.
- Reproducibility: `requirements-lock.txt` (exact versions from `uv pip freeze`, machine-specific
  editable line removed); `scripts/setup_mac.sh` installs from the lock file and downloads the
  model at the pinned revision. 71 tests pass (dense test skips if the model is absent).

### 2026-12-11 - Draft evaluation questions (69: 50 test / 19 dev), NOT yet gold
- Claude looked up facts in the frozen snapshot (snap_2026-12-11b, f8bea7c6d220) with regex searches
  and wrote `eval/build/draft_queries.py`: 69 questions with draft answers and verbatim evidence
  quotes: numeric 16, exact 6, relationship 6, temporal 8, semantic 6, multi-hop 6,
  contradiction/evidence-typing 16 (labels drafted), abstain 5 (+1 false-premise question).
- `eval/build/verify_queries.py` checks every quote in its document (whitespace-insensitive),
  maps it to 200- and 400-word chunks, and assigns a fixed stratified split (seed 20261211).
  First run: 1 of 104 quotes failed: the one Claude had written from memory ("Rockstar Games, a
  wholly-owned publishing label of Take-Two" does not exist); replaced by the real 10-K sentence
  ("our wholly-owned publisher of the Grand Theft Auto ..."). Final: 102 evidence items in 40
  documents (SEC 53, IR 12, news 37), all verified.
- New candidate contradiction found while drafting: GamesIndustry.biz (E9) gives Q4 FY25 Net
  Bookings "up 13%"; the SEC release says Net Bookings grew 17% and GAAP net revenue 13%.
- Review files for Anuj: `eval/drafts/queries_review.md` and `queries_review.csv`
  (verdict ok/fix/drop). Until checked, no retrieval or answer metric is reported. Test questions
  will never be used for tuning.

### 2026-12-11 - Retrieval evaluation pipeline (built; only a DRAFT dev check run)
- Written by Claude: `src/ttwo/evaluation/retrieval_metrics.py` (Hit@k, Recall@k, MRR, nDCG@k with
  binary gains, EvidenceCoverage@k and AllEvidence@k for multi-source questions; formulas in the
  docstring), `src/ttwo/evaluation/stats.py` (percentile bootstrap 95% CI, B=10,000, seed 0;
  paired bootstrap difference with W/L/T), `experiments/b_retrieval_eval.py` (all strategies,
  per-type breakdown, latency, auto-vs-others comparisons, router decisions per query saved
  for failure analysis; config, snapshot, code hash saved).
- Safeguards (tested): refuses unchecked queries unless --allow-draft (outputs then labelled
  DRAFT); refuses the test split while any query is unchecked.
- Evaluation fix found by the first run: relevance counted only chunks of the named document,
  so verbatim copies (IR release = SEC exhibit; repeated 10-K sentences) were scored as misses.
  `verify_queries.py` now also marks chunks of other documents that contain the same quote
  verbatim, for quotes of 8+ words (18 of 102 evidence items have such copies).
- DRAFT dev pipeline check (18 answerable dev queries, unverified; NOT a result; very wide
  intervals): auto Hit@5 0.56 [0.33,0.78], MRR 0.32, EvidenceCoverage@10 0.60; bm25 MRR 0.25;
  dense MRR 0.09 (unexpectedly weak, to be investigated on dev only). No test numbers exist.
- Tests: 75 pass (4 new, metrics checked against hand calculations).

### 2026-12-11 - Dense retrieval investigation (dev split only; DRAFT queries)
- Question: why is dense retrieval alone the weakest (dev MRR 0.09)? Only the 18 answerable dev
  queries were used; test queries were not run (and are locked by the pipeline).
- Diagnosis (Claude, scripts in the session scratchpad): dense fails mainly on numeric/period
  questions (relevant chunk at rank 68-307) and does well on meaning questions (rank 2-4).
  Hypothesis 1 "period blindness" partly confirmed: restricting to the right period moved
  relevant chunks from 258->25, 68->9, 34->5, 27->4. Hypothesis "boilerplate" rejected after
  reading the relevant chunks (clean text).
- Ablation (dense only, dev): with title+instruction MRR 0.106 / EvidenceCov@10 0.15; title, no
  instruction 0.095 / 0.15; no title + instruction 0.184 / 0.28; no title, no instruction 0.156 /
  0.23. Adopted: chunk text without the document title (titles are shared by all chunks of a
  document) + bge query instruction. Caveat: 18 queries, wide uncertainty; tuned on dev.
- Bugs found and fixed: (1) guidance questions ("Q3 FY2027 guidance") are answered in the
  previous quarter's report, which the time filter removed; forward-looking queries now accept
  the previous quarter (and Q4 of the prior year for full-year outlooks); (2) "Q3 fiscal 2027"
  was not parsed as a quarter (only "Q3 FY2027"). Tests added.
- DRAFT dev after fixes (not a result): auto Hit@5 0.72 [0.50,0.89], MRR 0.39, EvidenceCov@10 0.74;
  bm25 MRR 0.25; dense 0.18; hybrid (equal weights) 0.25. By type (2-4 queries each, very noisy):
  dense is 0.00 on numeric/exact but 0.50 on multi-hop; the router combines them. These numbers
  are optimistic because the fixes were found on the same dev queries; only the test split
  (after Anuj's check) gives an honest estimate. 76 tests pass.

### 2026-12-11 - Section C part 1: query-intent classifier (fine-tuned transformer vs baselines)
- Task: classify a question into 7 intents (exact_lookup, numeric_metric, temporal, relationship,
  semantic_explain, comparison_multi, contradiction_check) to drive the router.
- Data (silver, `src/ttwo/nlu/intent_data.py`, Claude): 140 templates (20 per intent) with slots from
  the gazetteer; 1,750 questions (seed 0). Contamination control: Claude noticed that 10 templates
  were phrased almost like evaluation questions (written after them) and rewrote them before any
  training; automatic char-4-gram filter (Jaccard >= 0.6) then dropped 6 near-copies. Known limit
  (test documents it): the filter does not catch reordered paraphrases.
- Split by template (5 of 20 per intent held out); OOD test = 64 evaluation questions with their
  drafted types mapped to intents (DRAFT labels; never used for training).
- `experiments/c_intent.py` -> `experiments/results/c_intent_classification.json`; model saved to
  `models/intent_bge_small` (git-ignored). Fine-tuning: bge-small-en-v1.5 (pinned revision) + linear
  head, all layers, lr 5e-5, 4 epochs, batch 32, max_len 48, warm-up 10%, fixed before the run;
  seeds 0,1,2; learning curve 10/25/50/100%; 27 runs in 1.1 min on the Mac mini (MPS).
- Results (macro-F1, mean ± std over 3 seeds where applicable):
  held-out templates: majority 0.03, TF-IDF+LR 0.545, fine-tuned 0.829 ± 0.009, keyword rules 0.933;
  OOD (draft labels): majority 0.03, TF-IDF+LR 0.456, fine-tuned 0.570 ± 0.015, rules 0.615.
  Learning curve: fine-tuned 0.29 -> 0.58 -> 0.78 -> 0.83 (10->100%); TF-IDF+LR plateaus ~0.55.
- Honest interpretation: the fine-tuned model does NOT beat the keyword rules overall. The rules
  are optimistic on held-out templates (same author wrote rules and templates). 14 of 29 OOD errors
  are "contradiction"-type questions worded as plain questions (the conflict is in the evidence,
  not the wording), i.e. a label-definition problem in Claude's mapping. Post-hoc (decided after
  seeing results, reported as such): without that category (48 questions, seed 0) fine-tuned 0.692
  vs rules 0.624; fine-tuned is better on temporal (recall 0.75 vs 0.25) and comparison; rules win
  on contradiction because "... or ...?" matches how Claude phrased those evaluation questions.
- Fix for the evaluation: `queries_review.csv` got an `intent` column (what the wording asks),
  pre-filled as draft (11 cells left empty for Anuj). The classifier is NOT yet used by the
  router. 79 tests pass.

### 2026-12-11 - Section C part 2: NLI model download and zero-shot contradiction check
- Size check before download (metadata only): models within the approved ~70-140 MB were weaker and
  had no stated licence; Claude asked again instead of exceeding the approval. Anuj chose
  cross-encoder/nli-deberta-v3-xsmall (283 MB, Apache-2.0), revision
  a150876415327c80daeff35ca6f68f5ed8cf5c24, stored in models/hf, loaded offline; added to
  scripts/setup_mac.sh. Wrapper `src/ttwo/nlu/nli.py` (symmetric pair scoring).
- Claim pairs (`eval/drafts/claim_pairs_draft.jsonl`, 21 pairs, DRAFT): built from the evidence of
  the 16 contradiction-type questions. First version used sentences around the quotes (messy:
  table headers, headlines) and was replaced by the verbatim quotes. Claude found that pair labels
  cannot be inherited from the question label and set 4 pair labels individually (e.g. company
  $290M vs Zacks $290M = consistent). Final: 5 contradiction, 5 consistent, 11 look-alikes
  (period 3, scope 3, terminology 3, entity 2).
- Zero-shot result (DRAFT labels, 21 pairs, not a result): number-mismatch heuristic P 0.28 R 1.0,
  flags 11/11 look-alikes; NLI with "(source, date)" prefix P 0.24 R 0.8, flags 4/5 consistent
  pairs. Investigation: label order verified correct on obvious sentences; the cause was the
  input format (different dates in the prefixes read as a conflict). Claim text only: P 0.25
  R 0.6, flags 1/5 consistent but still 8/11 look-alikes; misses KuCoin "$2.9 billion" vs
  "$290 million" (p=0.11) and the Fightful date error (needs date context).
- Conclusion for section E: NLI alone cannot separate genuine contradictions from
  different-period/scope/source statements; structured comparison of normalised facts (metric,
  period, scope, value) from section A is needed, with NLI as one signal. 80 tests pass.

### 2026-12-11 - Section E: structured contradiction typing (rules + NLI fallback)
- Written by Claude: `src/ttwo/evidence/claims.py` (claim -> Fact: metric + basis, subject/scope,
  normalised values with rounding tolerance, stated % change, dates, period, time window, source
  kind report/press/estimate, measure type) and `src/ttwo/evidence/contradiction.py` (fixed rule
  order terminology -> scope -> source -> period/window -> values; rounding tolerance = half a unit
  of the last stated digit; order-of-magnitude check; derived % change from current/prior amounts;
  NLI only when nothing numeric is comparable). `experiments/e_contradiction.py` evaluates on the
  21 draft claim pairs.
- Development history (honest): run 1 found 1/5 contradictions, 0/11 look-alikes flagged. Errors
  were extraction gaps: "capital expenditures" missing from the gazetteer (added as a draft metric;
  section A extraction re-run: 40,880 entities, 9,036 metric relations), "Consensus Estimate"
  wrongly marking Zacks as an estimate source, quotes without a named subject, periods taken from
  far context. Run 2 fixed those but subject inheritance caused new errors; run 3 separated stated
  subjects (quote, scope qualifier, company report total) from unspecified ones and added
  "per share" -> EPS; rules frozen after run 3. A whitespace bug (quote not found in its own context
  because of PDF line breaks, so all context cues were lost) was then fixed without other changes.
- Final DRAFT result (21 pairs; labels unverified): 6-way accuracy 0.90 (19/21); contradiction
  precision 1.00, recall 0.80; look-alikes flagged 0/11. Baselines on the same pairs: number
  mismatch P 0.28 R 1.0 (11/11 look-alikes flagged); NLI alone P 0.25 R 0.6 (8/11). Remaining
  errors: Fightful date (event date only implicit in the release's publication date) and a
  non-numeric GI note (NLI undecided) -> "insufficient".
- IMPORTANT caveat: Claude wrote the pairs, their draft labels AND the rules, and errors on the
  "test" pairs were used to fix extraction gaps; all 21 pairs are therefore development data,
  not an independent test. A fair estimate needs new claim pairs annotated by Anuj that Claude
  has not seen. 86 tests pass (6 new).

### 2026-12-12 - Blind claim-pair set for an independent section E evaluation
- `eval/build/sample_blind_pairs.py` (Claude): 60 claim pairs sampled by script (seed 20261212) from
  prose metric relations and release-date relations of the frozen corpus, in 6 strata defined only
  by neutral features (same/different metric, normalised period, source family, publication gap;
  release dates of the same game), NOT by the contradiction rules. Sentences used in the 21
  development pairs are excluded; every sentence appears at most once. Sample: S1 12, S2 10, S3 10,
  S4 10, S5 8, S6 10; statements by source: IR 66, SEC 38, news 16. Caveat: candidates come from the
  section A extraction (claims it missed cannot be sampled).
- Claude did not read or label the pairs (the sampler prints counts only). Annotation sheet
  `eval/blind/claim_pairs_blind.csv` + guide `eval/blind/README.md` (6 labels + "unrelated").
- `experiments/e_contradiction_blind.py` scores the FROZEN checker and refuses to run while any
  label is empty (tested: "REFUSED: 60 pairs without label").
- Files with corpus text (`eval/drafts/`, the blind CSV) added to .gitignore (GitHub: links only).

### 2026-12-12 - Section D: multi-step investigation (decomposition + evidence ledger)
- Written by Claude: `src/ttwo/reasoning/decompose.py` (8 rule patterns: guidance_check, outlook_vs_final,
  source_gap, two_periods, two_entities, owner_chain, timeline, conflicts; else single) and
  `src/ttwo/reasoning/investigate.py` (per-step router search, fact selection from section A facts
  or value sentences, combine ops change/difference/compare/range/chain/timeline, evidence ledger
  supported/inferred/conflicting/missing with citations). `experiments/d_multistep_eval.py`.
- Development used only dev questions and self-written examples (decomposition was deliberately not
  run on test questions). Problems found and fixed in general form: overlapping names ("GTA V" in
  "GTA VI") broke sub-question text (now entity spans); actual figures must be "level" facts; asked
  quarter must match the fact's quarter; range ends share one scale; planned release dates must lie
  after the publication date (removed datelines and other games' dates from the GTA VI timeline);
  forecast sentences only for guidance steps and result sentences never as guidance; both sides of a
  comparison must have the same unit, otherwise the ledger reports "missing" instead of a wrong number.
  Tuning stopped deliberately. Known weakness left: the guidance check picked the full-year outlook
  instead of the Q1 guidance in the self-written example (release header mentions both).
- Examples now: "CFO of the company that owns 2K" -> chain -> Lainie Goldstein (correct); "GTA VI
  first day vs GTA V first 24 hours" -> $3.79B (Arabic Trader) vs $800M (Yahoo) = 4.74x; GTA VI
  timeline -> May 26, 2026 (May 2025) -> November 19, 2026 (Nov 2025), plus The Shortcut's wrong
  "March 26, 2026" as a separate date.
- DRAFT dev evaluation (8 questions with 2+ evidence items, only 2 decomposed; NOT a result):
  evidence coverage single-shot 0.53 = multi-step 0.53; all-evidence 0.25 = 0.25. NO improvement
  shown. Analysis: in both decomposed questions the system found the fact in a different document
  than the single reference (Arabic Trader instead of the SEC release; The Game Business instead of
  the 10-Q), which the metric counts as a miss -> evaluation limitation (one reference source per
  fact); review guide now asks Anuj to list other acceptable sources. An answer-level evaluation is
  still needed. Dependence on combined evidence is demonstrated by construction and tested (remove
  one step's evidence -> the inferred answer disappears, ledger reports "missing"). 90 tests pass.

### 2026-12-12 - Section F: grounded generation, independent claim verifier, retry-or-abstain
- LLM: gemma3:12b via Ollama (already on the Mac mini, pulled by Anuj earlier; 11.8B, Q4_K_M, digest
  b92b218582c5, Gemma Terms of Use; no new download). temperature 0, seed 0, num_ctx 4096. Mac mini:
  17 tokens/s, 8.1 GB, 17 s first load. CLAUDE.md planned Qwen3; model size comparison is section G.
  First probe: the model's own definition of "net bookings" did not match Take-Two's (motivates grounding).
- Written by Claude: `src/ttwo/generation/llm.py`, `generation/answer.py` (numbered passages, citations
  required, "INSUFFICIENT EVIDENCE" option, metric-separation instructions), `verify/verifier.py`
  (per-claim checks against CITED passages: typed values with rounding/range scale, unit-less numbers,
  named entities, fiscal periods incl. passage metadata, NLI entailment/contradiction; labels
  supported / unsupported / contradicted / supported_wrong_citation), `pipeline.py` (round 1 multi-step
  passages -> generate -> verify; round 2 hybrid retrieval + feedback; then partial (supported claims
  only) or abstain).
- Verifier development (dev, honest): NLI alone was too strict for correct numeric claims (the source
  sentence lacked the fiscal year, which is in the document title) -> numbers+entities+periods confirmed
  and no NLI contradiction = supported; passage metadata added to evidence. Later fixes after the first
  evaluation: unit-less numbers checked ("29 hours", "282 million" had slipped through), "207.40"
  without "$" accepted as $207.40.
- End-to-end examples (dev / own): GTA VI vs GTA V -> answered, 5/5 claims supported; NBA 2K27 reasons ->
  answered; "net bookings for fiscal 2028" -> abstained after 2 rounds. Observed: the answer adopted Arabic
  Trader's "within the first 24 hours" for the $3.79B (company: day-one retail sales) - verifier accepts
  it because the passage says it; terminology drift is the contradiction checker's job.
- Independent verifier evaluation (`experiments/f_verifier_eval.py`, DRAFT, dev only, 107 claims):
  set A = drafted reference answers (short notes) + 4 perturbation types; set B = verbatim evidence
  sentences + perturbations. Set B: verifier P 0.90 R 0.95 F1 0.92, false alarms 4/22; NLI only F1 0.91;
  numbers only F1 0.68; LLM self-check (gemma YES/NO) F1 0.95, false alarms 3/22. Both sets: verifier
  recall 0.96 vs LLM self-check 0.82 (LLM misses more number/period errors); LLM fewer false alarms
  (4/40 vs 13/40). Set A false alarms of the verifier (9/18) are mostly an artefact of note-style
  reference answers (NLI on fragments). Honest conclusion: the LLM self-check is strong on clean
  sentences but lets more errors through; the two are complementary (combination to be tested on dev).
- 94 tests pass (4 new, fake NLI). Not yet done: end-to-end evaluation on all dev questions, test split
  (locked), laptop latency.

### 2026-12-12 - Section G experiments (no-download part): chunk size, depth, index, context, LSA
- Scripts (Claude): `experiments/g2_depth_chunks.py`, `g3_exact_vs_ivf.py` (+ own IVF in
  `src/ttwo/retrieval/ivf.py`), `g4_context_latency.py`, `g5_lsa_dims.py`; chunk-size run via
  `b_retrieval_eval.py --chunks w400`. Write-up: `docs/G_experiments.md`. All quality numbers DRAFT
  (19 dev questions, unchecked); speed on the Mac mini only.
- G1/G2: 400-word chunks look better at equal k (auto Hit@5 0.83 vs 0.72) but at equal text budget the
  advantage disappears (10x200 words coverage 0.74 vs 5x400 words 0.71); coverage gains flatten after
  k=10. G3: exact search 0.04 ms at our size; own IVF only pays off from ~1e5 vectors (500k simulated:
  exact 8.7 ms vs IVF nprobe 16 0.72 ms at recall 0.83). Decision: exact. G5: LSA dims show no
  consistent trend (noise with 18 questions); kept 200.
- G4: SETUP ERROR found by Claude when reading the results: the generator truncated every passage to
  700 characters, so the chunk-size comparison was meaningless and evidence was often cut off. Fixed
  (`format_passages` no longer truncates); first run kept as DRAFT_g4_context_latency_TRUNCATED700.json.
  Corrected: 200 words x 6 passages: verified 0.67, supported claims 0.85, number recall 0.84, 12.5 s
  (truncated run: 0.44 / 0.70 / 0.78); x10 no gain for +60% tokens; 400-word chunks no better.
  Pipeline default changed to 6 passages (round 2: 10, max 8) based on this dev result.
- Size check for G6/G7 downloads (metadata only): all-MiniLM-L6-v2 90.9 MB, e5-small-v2 133.5 MB,
  bge-base-en-v1.5 438 MB; Ollama gemma3:1b 0.81 GB, gemma3:4b 3.35 GB, qwen3:4b 2.50 GB, qwen3:8b 5.23 GB.

### 2026-12-12 - Section G: embedding model (G6) and LLM size (G7) after approved downloads
- Anuj approved the recommended set. Downloaded: all-MiniLM-L6-v2 (rev 1110a243, Apache-2.0),
  bge-base-en-v1.5 (rev a5beb1e3, MIT) into models/hf; `ollama pull` gemma3:4b (68ceab7e468a) and
  gemma3:1b (97558784bdc9) into ~/.ollama (outside the project). Setup script updated.
- Code: `dense.py` model registry + `Searcher(dense_model=...)`; `experiments/g6_embeddings.py`,
  `experiments/g7_llm_size.py`.
- G6 (DRAFT, dev): dense alone improves with model size (MRR 0.15 MiniLM / 0.18 bge-small / 0.22
  bge-base) but inside the router all reach EvidenceCov@10 0.74; auto MRR ordering opposite to size
  (likely noise). Decision: keep bge-small. Encode times measured during a background download.
- G7 (DRAFT, dev, same 6 passages for all models): 1B verified 0.28 (ignores citations, wrong ratio);
  4B verified 0.67, supported 0.86, numbers 0.73, 2.2 s, 2.3 GB; 12B verified 0.67, supported 0.85,
  numbers 0.84, 10.0 s, 7.2 GB. Anomaly: 12B ran at 6 tokens/s (17 in G4) because the other models
  were still loaded - to be re-measured alone. None of the models declined the single unanswerable
  dev question in one round. Recommendation: gemma3:4b as laptop default, 12B as quality option
  (pending test split and laptop measurements). Not yet compared: Qwen3 (not downloaded).

### 2026-12-11 - Deep literature research for original methods (Claude)
- Six parallel Claude research agents searched the literature (temporal/numeric retrieval, numeric
  claim verification, conflict-aware RAG, self-verification/abstention, structured facts/routing,
  small-LLM fine-tuning); a Claude writer agent synthesised the notes.
- Outputs: `research_notes/Improving TTWO Investigator beyond RAG/*.md`,
  `reports/Improving TTWO Investigator beyond RAG.md`.
- Proposes three methods (PeriodTwin, ScopeTwin-NLI, TriGate). Nothing implemented or measured yet.
  Paper figures are marked verified / search-summary / unverified; novelty claims are "not found in
  the literature searched", not proven. Anuj should spot-check key citations before using them.

### 2026-12-12 - PeriodTwin implementation and first experiments (Claude)
- Claude wrote `src/ttwo/train/periodtwin_data.py`, `src/ttwo/train/periodtwin_train.py` (LoRA from
  scratch), `tests/test_periodtwin.py`, the `--dense-model` option in `experiments/b_retrieval_eval.py`
  and periodtwin/prefix support in `src/ttwo/retrieval/search.py`; ran 9 trainings (3 negative types
  x 3 seeds) and the dev evaluations. Write-up: `docs/PeriodTwin_results.md`.
- Verification: 5 unit tests pass; LoRA merge checked lossless on the real model (held-out metrics
  identical before/after merge); all numbers come from saved result JSONs with configs and seeds.
- Corrections during the work: OOM on MPS (fixed with gradient checkpointing, batch 16); twins that
  contain the answer value (prior-year columns) removed as negatives; noisy table facts (six-month,
  outlook tables, % values as claims) filtered; report's number-perturbation idea restricted to
  claim queries. Seed 1 looked much better than the 3-seed mean; the write-up uses the mean.
- Training labels are silver (template-generated from extracted facts). Dev results are DRAFT.

### 2026-12-12 - PeriodTwin round 2: LLM-written training questions (Claude + gemma3:4b)
- Claude wrote `src/ttwo/train/periodtwin_llmq.py` (question generator) and
  `experiments/periodtwin_llm_runs.sh`, and extended `periodtwin_train.py` (`--data`, `--eval-model`,
  LLM held-out metrics). A local LLM (gemma3:4b via Ollama, seed 0, temperature 0.7) wrote 3,366
  questions from corpus chunks; 1,976 passed automatic filters (period parse, format, BM25 round
  trip). These questions are **silver training data**, never used as evaluation gold; held-out
  questions come only from the held-out quarter Q3 FY2025.
- Ran 9 new trainings (3 negative types x 3 seeds), re-scored the 9 old models and 2 frozen
  baselines on the new held-out questions, and ran dev evals. Results:
  `experiments/results/periodtwin_llm_summary.md`, write-up in `docs/PeriodTwin_results.md` (round 2).
- Verification: questions sampled and read by Claude (most good, some vague, e.g. "as articulated in
  this document"); not yet read by Anuj. Honest finding recorded: varied questions help all arms,
  but the twin-specific advantage mostly disappears on varied questions.

### 2026-12-12 - Blind contradiction pairs: labels drafted by a separate AI instance (Claude subagent)
- Anuj said he lacks the domain knowledge and time to label the 60 blind pairs from scratch. A
  separate Claude subagent (not given the checker's code, results or training data; told not to
  open src/, experiments/, models/, data/train/, eval/drafts/) drafted label, confidence and a
  one-line reason for each pair ("AI draft: ..."), reading the source documents for context.
  It flagged 19 of 60 as low confidence. The Claude session that built the checker did not read
  the pairs or the draft before evaluation; it only checked the file's structure.
- Anuj reviewed the draft and accepted all 60 labels without changes. The file was installed as
  `eval/blind/claim_pairs_blind.csv` (unlabelled original kept as
  `claim_pairs_blind_unlabelled_original.csv`; draft kept as `claim_pairs_blind_ai_draft.csv`).
- Status for the report: **AI-drafted, human-accepted labels**, not independent human labels.
  Known weakness: the drafter was told to check "different period" before "different scope";
  the rule checker checks scope/terminology first, so pairs that differ in both are scored
  against the checker's ordering. Order-independent measures (false contradiction alarms) are
  reported alongside 6-way accuracy.
- Fixed a JSON-serialisation bug in `experiments/e_contradiction_blind.py` (tuple keys in the
  confusion table); the checker itself was not changed.

### 2026-12-12 - ScopeTwin-NLI (data builder, trainer, runs, summary) written by Claude
- Claude Code (Opus) wrote `src/ttwo/train/scopetwin_data.py`, `src/ttwo/train/scopetwin_train.py`,
  `experiments/scopetwin_runs.sh`, `experiments/scopetwin_summary.py`, `tests/test_scopetwin.py`
  and `docs/ScopeTwin_results.md`. Design from Claude's research report (Proposal 2).
- Training data is generated automatically from the corpus (silver, label-by-construction);
  blind-pair and draft-pair sentences are excluded. Held-out pairs come from Q3 FY2025 only.
- Corrections made during development: sentence splitter broke on decimals and PDF line breaks;
  table rows and noisy natural pairs filtered; "the the" in period edits; first model learned a
  shortcut (near-copy = edit; 0.997 held-out but 2/21 on draft pairs), fixed by adding claim-style
  restatements; claims built from change amounts removed; MPS memory growth fixed with
  `torch.mps.empty_cache()`.
- Ran 4 arms x 3 seeds + zero-shot. Honest result: 0.98 on synthetic held-out, 0.25-0.32 on natural
  blind pairs (beats zero-shot 0.12, not the rules on dev pairs); slot tags hurt on natural data.
  Rules stay the system default. Not yet reviewed by Anuj.

### 2026-12-12 - Final test-set evaluation (scripts by Claude; questions checked by Anuj)
- Anuj checked all 69 evaluation questions against their verbatim source quotes in a side-by-side
  sheet built by Claude (`eval/drafts/queries_check_simple.csv`); all 69 marked OK. Status set to
  checked; the build script now refuses to overwrite checked queries.
- Claude wrote `experiments/h_end_to_end_eval.py` (LLM-only vs basic RAG vs full system, automatic
  answer proxies, grading sheet) and added a `--split` option to G2/G5/G6. Ran B, D, F, H and G2/5/6
  once on the 50 test questions; configuration was not changed after seeing test numbers.
- The test run exposed a crash in the date parser (impossible dates such as "June 31"); fixed with a
  unit test and the verifier evaluation was re-run. Write-up: `docs/Final_test_results.md`, including
  negative results (router not better than BM25; full 4B system below basic RAG on number recall; verifier false alarms; unanswerables answered by 12B).

### 2026-12-12/13: TriGate (section F), built overnight by Claude (Opus 5.5) on Anuj's instruction "make decisions for me"
- **Generated:** `src/ttwo/gate/` (grading, bank, bank_extend, signals, run, trigate, ask), `experiments/trigate_*.py`,
  `scripts/ollama_lowmem.sh`, `tests/test_trigate_offline.py`, `docs/TriGate_results.md`; small edits to
  `retrieval/search.py` (hidden chunks) and `generation/llm.py` (`TTWO_OLLAMA_URL`, `p_yes`).
- **Decisions Claude made alone:** one retry instead of two; logistic regression (C=0.3) over tree models; a single
  policy-level LTT threshold; balanced 0.5 as the default mode (chosen on the bank before reading dev/test output);
  bank v2 gold repairs (5 aliases, 5 dropped), found by reading high-scoring answers graded wrong (disclosed).
- **Verified:** 111 tests pass; offline simulation of the LTT guarantee; live `ttwo.gate.ask` on 3 questions;
  all numbers from saved result files.
- **Corrected:** Q007 explanation in `Final_test_results.md` (real cause: `split_claims` drops short sentences).
- **Not verified / limits:** bank labels are automatic; the LTT guarantee is exceeded in 19-33% of bank splits;
  on the checked test set TriGate is about equal to the fixed old verifier (second look at the test set);
  Anuj has not graded `trigate_grading_sheet_*.csv`; laptop not tested.
- **2026-12-13, Anuj's decision:** TriGate balanced replaces the old verifier as the answer checker (README "Asking questions"; `GatedPipeline` defaults to balanced). Verified: 111 tests pass, live 4B question answered correctly.
- **2026-12-13, LangGraph (Anuj's request):** Claude wrote `src/ttwo/gate/graph.py` (TriGate loop as a LangGraph StateGraph), `tests/test_trigate_graph.py`, and refactored `trigate.finish`. Verified: 118 tests pass, incl. replay of 138 stored runs with identical decisions; 2 live questions. Installed langgraph 1.3.3 (+20 dependencies, none upgraded; lock file updated).
- **2026-12-13, classifier comparison (Anuj's question about neural networks):** Claude wrote `experiments/trigate_models.py` (LR vs random forest vs boosting vs 3 MLPs, 100 splits per LLM). Result: MLPs worse everywhere; LR kept. Replaces an earlier LR-vs-trees number that had no saved script.
- **2026-12-13, investigator agent (Anuj's request: "a proper agentic AI"):** Claude designed and wrote `src/ttwo/agent/` (LangGraph ReAct loop, JSON-constrained planner, tools wrapping our retrievers/investigator/calculator/contradiction checker, TriGate as stopping rule), `generate_json` in `generation/llm.py`, `experiments/agent_eval.py`, `tests/test_agent_offline.py`. Verified: 128 tests; live runs; dev/test evaluation (`docs/Agent_results.md`). Corrected: 3 dev-found weaknesses (invented calculator numbers, repeated answers, strategy not switched) and a termination bug found during the test run (disclosed). Result: on test the agent is as precise but answers fewer questions than the pipeline.

- **2026-12-13, agent warm start (Anuj's request):** Claude added the `warm_start` node to `src/ttwo/agent/agent.py` (pipeline's first stage, then the planner only after a TriGate retry), 4 offline tests, `--warm` in `experiments/agent_eval.py`. Rule frozen before the dev run. Dev result: 12B 0.678 vs pipeline 0.525 number recall; 4B worse (0.344 vs 0.431). Test run once on Anuj's decision (further look at the test set, disclosed): 12B 0.462 vs pipeline 0.532; 4B 0.357 vs 0.326; agent vs fixed second search flips between dev and test, so no reliable gain (`docs/Agent_results.md`).
- **2026-12-13, the app (Anuj's request: "build it" from his Claude Design prototype):** Claude wrote `src/ttwo/app/` (FastAPI server, live upload ingestion `live.py`, case view `view.py`, Lab cards `lab.py`, static front end), `StructuredIndex.add_doc` (incremental relationship index), live step callbacks in the agent and the TriGate graph, `tests/test_app_offline.py`. Installed fastapi 0.168 + uvicorn 0.56 (4 packages, none upgraded; lock updated). **Corrected from the prototype:** all its example numbers, sources and quotes (several invented, e.g. a "$7.8B outlook" news item, a 120-question test set, verifier and contradiction scores, MacBook Air timings) were removed; every screen now shows only run outputs or saved result files. **Verified:** 140 tests pass; in the browser: Desk, live agent and pipeline cases (accepted, declined, abstained), source drawer, Compare with gold marking, contradiction check, uploads (incl. near-duplicate detection) into a scratch folder, Lab. **Found, not fixed:** the automatic pair scan shows false "contradictions" (number parsing of "$8.0 to $8.2 billion", changes derived from multi-number sentences), consistent with the weak blind-pair score; the app shows a warning. Live 12B agent accepted an outdated answer ("Gearbox is owned by Embracer", P = 0.73). Not tested: the MacBook Air, PDF upload with OCR, two browsers at once.

- **2026-12-13, deep research on improving the agent (Anuj's request):** Claude ran a literature search (5 parallel topics: agent training, verifier-guided test-time search, adaptive retrieval/routing, evidence for small writers, financial temporal/table/relation errors) and wrote `reports/Improving the TTWO retrieval agent.md` from notes in `research_notes/Improving the TTWO retrieval agent/`. Each number is tagged by how it was checked (full text, abstract, recalled, snippet). Not verified: claims tagged abstract/recalled/snippet; none of the proposed methods has been built or run.

- **2026-12-13, bank check of agent vs fixed second search (Anuj's request: "run the check"):** Claude wrote `experiments/agent_bank_check.py` and ran it on 160 sent-back bank questions per model (seed 0, script frozen; restarted once to also save the agent's stage features, 15 partial rows discarded, disclosed in `experiments/frozen/README.txt`). Result: fixed second search beats the agent (4B 0.218 vs 0.145, 12B 0.250 vs 0.120); a perfect picker would add only +0.055 / +0.040; 71-80 % of answerable questions fail on both paths (`docs/Agent_results.md`). Not verified: bank labels are automatic; no human check.

- **2026-12-13, evidence diagnosis and PoolRank (Anuj's request: "fix the evidence and the writer"):** Claude wrote `experiments/evidence_diagnosis.py`, `src/ttwo/retrieval/poolrank.py` (learned passage picker, logistic regression over pooled retriever results), `experiments/poolrank_eval.py`, `experiments/poolrank_writer.py`, `tests/test_poolrank.py` (3 tests). Bank only. Result: most failures are search misses; PoolRank raises answer-passage coverage 0.67 -> 0.88 and correct drafts on sent-back bank questions +0.11 (4B) / +0.24 (12B), unanswerable declines unchanged (`docs/PoolRank_results.md`). **Corrected:** a bug in `agent_bank_check.py` counted "answer removed" items as answerable; re-scored, conclusion unchanged. Not verified: dev/test questions, integration into the pipeline/agent, human labels.

- **2026-12-13, PoolRank wired into pipeline and agent (Anuj's request "yes do it"):** Claude added the `picker` option to `StageRunner`, `poolrank=` to `GatedPipeline` / `build_agent` (CLI `--poolrank`), retry seeding in `ttwo.agent.agent`, `--system/--poolrank` in `experiments/agent_eval.py`, 3 tests (146 pass). Dev run (frozen first): 12B pipeline 0.525 -> 0.598, 4B 0.431 -> 0.422; agent + PoolRank 12B 0.678 -> 0.525, 4B 0.344 -> 0.422; all within 1-3 questions (`docs/PoolRank_results.md` section 5). Found in a live bank-question check: PoolRank stage let the 4B writer take the wrong table row (accepted at P = 0.73). Default stays off; app unchanged. Not run on test.

- **2026-12-13, PoolRank on test (Anuj's decision; further look at the test set, disclosed):** one run of pipeline + PoolRank with the frozen dev code. Result: 12B 0.532 -> 0.479, 4B 0.326 -> 0.310 number recall; losses on news/narrative questions. Recorded as a negative result in `docs/PoolRank_results.md` section 6; PoolRank stays off by default. No tuning after the run.

### Prior to this rebuild (June 2026 project)
- The June project was also developed with Claude assistance. Code in `legacy/june_reference/`
  is reference only; document what is reused if any of it is adopted.

- **2026-12-14, "newest source wins" fix (Anuj: "Yes, build the fix", after a wrong GTA VI release date in the laptop demo):** Claude diagnosed the failure (retrieval without a time filter returned mostly May 2025 news; TriGate accepted a supported-but-superseded date), wrote `recency_fuse` + `RECENCY_WEIGHT` in `src/ttwo/retrieval/search.py`, `recency_note` in `src/ttwo/generation/answer.py`, the `--recency` flag in `experiments/b_retrieval_eval.py`, the `_recency` run name in `experiments/agent_eval.py`, and `tests/test_recency.py` (152 tests pass). First attempt (prompt note only) did not fix the demo question; the retrieval part was added after that. Weight 0.25 chosen by a dev-only retrieval sweep; code frozen before the dev answer runs. Dev: 12B number recall 0.525 -> 0.635, 4B 0.431 -> 0.411 (5 of 19 questions changed). Not run on test. Results: `docs/Recency_fix_results.md`.

- **2026-12-14, ledger label fix (Anuj: "Yes, fix the label"):** the laptop demo showed "SUPPORTED" next to claim-model P(supported) = 0.06 (the core claim of an answer TriGate accepted as a whole is always shown). Claude added `basis` ("claim" if P >= 0.5, else "answer") in `src/ttwo/app/view.py`; `src/ttwo/app/static/app.js` now shows basis "answer" as "accepted, unsure" with an explanation and counts it separately. Display only: no decision or score changed. Test added to `tests/test_app_offline.py` (153 pass). Checked in the browser on the laptop by Anuj (pending).

- **2026-12-14, requirement check + D/E work (Anuj: "let's do this all now"):** Claude read the brief PDF sentence by sentence and wrote `docs/Requirements_check.md`.
  - **D:** wrote `experiments/d_combined_evidence.py` (answer-level take-one-evidence-away test, 8 dev questions; strict variant added after the first run and disclosed). Result: 12B strict ALL 0.73 vs best single item 0.52 (+0.21, CI +0.06..+0.35), 5/8 questions depend on combined evidence; 4B does not combine evidence reliably. `docs/D_combined_evidence_results.md`.
  - **E:** found that a planned date restated months later ("GTA VI May 26, 2026" in May 2025 vs "November 19, 2026" in Nov 2025) was labelled a contradiction. Added `_planned` / `PLAN_UPDATE_DAYS` to `src/ttwo/evidence/contradiction.py` (plan or forecast stated >30 days apart -> different_period; same-day disagreement still a contradiction) and `tests/test_contradiction_plan.py` (157 tests pass). 21 natural pairs unchanged (19/21, 4/5 contradictions found, 0 false); blind 60: accuracy 0.098 -> 0.137, false contradictions 9 -> 6 (rerun, only summary numbers read, pair contents not read by Claude). Sheet `eval/grading/check_contradiction_pairs.csv` made for Anuj to confirm the 21 pair labels.
  - **Grading sheets:** `eval/build/make_grading_sheet.py` (blind, shuffled, declines auto-scored), `eval/build/score_grading.py`. Error found by Claude: the first sheet used `trigate_grading_sheet_test_*.csv`, which holds STRICT-mode TriGate answers (48/50 declined), not the balanced pipeline; replaced by the balanced pipeline answers, 18 new answers in `grade_answers_part2.csv`.
  - **Returned grades (2026-12-14):** both returned sheets have a long explanatory note on every row, and one relation note refers to "the earlier reference-answer CSV supplied in this chat": they look AI-generated. Asked Anuj; until confirmed they are treated as silver (AI-assisted), not as human gold.
  - **Update (same day):** Anuj confirmed: "I graded myself". Both returned sheets are therefore recorded as his gold grades (`eval/drafts/a_relations_review_returned_2026-12-14.csv`, `eval/grading/grade_answers_returned_2026-12-14.csv`). One relation note (A-REL-038/039) mentions "the earlier reference-answer CSV supplied in this chat"; kept unchanged as returned.
- **2026-12-14, Anuj's grades scored:** answer grades (175 rows, blind) -> `docs/Manual_grading_results.md` (pipeline 12B 0.60, agent 12B 0.56, 12B vs 4B +0.17 CI +0.07..+0.28). Contradiction pair labels checked by Anuj (19 agreed, Q051-11/12 changed different_entity -> different_scope) -> `eval/drafts/claim_pairs_checked.jsonl`; checker 0.81 6-way, 4/5 contradictions, 0 false (`experiments/results/e_contradiction_checked21.json`). `experiments/e_contradiction.py --checked` added. Not tuned on any of these.
- **2026-12-14, two small app fixes (Anuj: "fix those two small things"):** no stray comma in the plan-update reason when the publisher is empty (`contradiction.py`, test added, 158 pass); Contradictions page warning now states both measured results (81% on 21 checked pairs, 14% on blind 60) instead of only "most labels were wrong" (`app.js`).

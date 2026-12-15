# Source manifest (provenance and legal status)

Status meanings: **Verified** = checked against the publisher's own terms in this project.
**To verify** = I believe it is usable, but you must read the terms before collecting.
Nothing marked "To verify" should be treated as cleared.

| ID | Source | Type / format | Access | Used for | Status |
|---|---|---|---|---|---|
| S1 | SEC EDGAR filings (10-K, 10-Q, 8-K and exhibits) | Official filings, HTML (iXBRL) | `data.sec.gov` submissions API + `sec.gov/Archives` | Primary facts, subsidiaries, press-release exhibits | **Verified**: public, no key, declared User-Agent required, max 10 requests/second (SEC "Accessing EDGAR Data") |
| S2 | SEC XBRL company facts | Structured JSON numbers | `data.sec.gov/api/xbrl/companyfacts` | Independent numeric ground truth for claim checking | **Verified** (same SEC terms) |
| S3 | Take-Two investor relations (releases, slide decks) | Official press releases / PDF | **Saved by hand by Anuj** + `ttwo.collect.take_two_ir` / `inbox` (no scripted download) | Results, guidance, management's call scripts | **Collected 2026-12-10: 43 PDFs** (11 quarters, Q4 FY24..Q2 FY27). Not scripted; not redistributed (URL list in `configs/sources/take_two_ir_links.csv`). s.60d confirmation from the professor still pending |
| S4 | Rockstar Newswire | Official announcements, HTML | RSS/HTML | Release dates, delays | **Checked 2026-12-10: restricted, not collected** (see note below) |
| S5 | Google News RSS and gaming-press RSS | News headlines/summaries | RSS | Cross-source news, conflicts | **Google News RSS checked 2026-12-10: do not collect by script** (see note). Individual outlets' feeds: not checked yet. **2026-12-11:** individual articles Anuj picks are fetched by `news_fetch.py` only where robots.txt allows and AI crawlers are not blocked; the rest are saved by hand |
| S6 | Earnings-call transcripts (Motley Fool) | Transcript HTML | Script | Management statements | To verify; copyrighted - ship URL list and script, not text |
| S7 | Steam reviews | Community text | Steam review API | Player sentiment (non-GTA VI titles; GTA VI has no PC release) | To verify; store without usernames |
| S8 | Wikipedia / Wikidata | Encyclopedic text, structured facts | API / dumps | Entity gazetteer, relation labels | To verify (CC BY-SA attribution) |
| S9 | GDELT | News metadata and events | DOC 2.0 API / open files | Finding news article URLs (shortlist for manual saving), timeline and volume | **Terms verified 2026-12-10: open** ("unlimited and unrestricted use ... academic, commercial, or governmental"; redistribution allowed with a citation and link to gdeltproject.org). API limit: 1 request per 5 s. On 2026-12-10 every request (script and browser, about 5 in total) got HTTP 429; not collected yet |
| S10 | Public training sets (MNLI, VitaminC, FEVER, FinQA and similar) | Labeled text | Hugging Face | Pretraining stages for NLI/verifier | To verify licenses individually (some are non-commercial) |

## S3 note: Take-Two investor relations (checked 2026-12-10 by Claude, not legal advice)

**What is there** (`take2games.com/ir/quarterly-earnings`, files served from
`ir.take2games.com/static-files/<uuid>`, all `application/pdf`): per earnings call since about
FY2020: Earnings Presentation (slides), Investor Presentation, Earnings Release, Prepared Remarks
(management's written call script, from Q1 FY2022 on), plus webcast links (audio/video, external
hosts). In our window (Q4 FY2024 call, May 2024, to Q2 FY2027, Nov 2026): 11 calls x 3 new PDFs
(presentation, investor presentation, prepared remarks) = about 33 PDFs. The earnings releases
duplicate the SEC 8-K EX-99.1 exhibits we already hold. Prepared remarks are **not** in the
SEC filings (our 8-Ks carry only EX-99.1).

**Terms** (`take2games.com/legal/`, "Take-Two Terms of Service", last updated 2025-02-28). The
agreement covers Take-Two's "games, apps, products, websites, and other services". No separate
IR-site terms were found. Relevant clauses:
- licence is for "personal, non-commercial" use;
- no "script, bot ... or other methods" that interact with the Services in breach of the
  agreement, "includ[ing] any such methods [used] to collect information";
- nothing in the licence authorises using the Services/Content to "develop, train, enhance, or
  provide source material for ... any Generative AI Tools". Our system feeds retrieved text to a
  local LLM, which plausibly falls under "source material for Generative AI Tools".

**robots.txt**: `www.take2games.com` disallows only /api/, /connect/, /scripts/, /store-*;
`ir.take2games.com` disallows admin/search/user paths and Meta's crawlers; `/static-files/` is not
disallowed. robots.txt does not override the terms above.

**Status:** restricted. Options for Anuj: (1) ask Take-Two IR in writing for permission for
academic, non-commercial use; (2) ask the university whether research text-and-data-mining
exceptions (e.g. German UrhG s.60d) apply; (3) skip S3 and meet the 3-format requirement with
other sources. **Decision (Anuj, 2026-12-10): skip S3 for now.** Nothing was downloaded.
Can be revisited if written permission is obtained.

**Update (same day):** the restriction concerns bots and generative-AI use. Anuj decided to save
the PDFs by hand (normal personal, non-commercial use of the website) for private, non-commercial
university research; the importer only reads local files. Use in the LLM pipeline relies on the
German research text-and-data-mining exception (UrhG s.60d), **to be confirmed with the
professor**. The texts are never redistributed; the repository ships the URL list only.
Collected: 11 quarters x (earnings deck, investor deck, prepared remarks) + 10 earnings releases
(Q2 FY27 release not saved; it duplicates SEC 8-K EX-99.1) = 43 PDFs, 821 pages, 242 pages via
OCR (Q1 FY25..Q4 FY25 decks are image-based).

## S4 note: Rockstar Newswire (checked 2026-12-10 by Claude, not legal advice)

**What is there:** `rockstargames.com/newswire`, HTML articles (e.g. "Grand Theft Auto VI Now
Available", 2026-11-19; GTA Online / Red Dead Online event posts; GTA VI album, pre-load dates).
Mostly game and live-ops marketing; few financial facts.

**Terms** (`rockstargames.com/legal`, Rockstar Terms of Service, last updated 2025-02-28): the
same text as Take-Two's terms (Rockstar is a Take-Two label). Covers "websites"; personal,
non-commercial use; no scripts/bots "that collect information"; and explicitly: use of the Content
"to develop, train, enhance, or provide source material for ... any Generative AI Tools" is
"hereby explicitly prohibited".

**robots.txt** disallows the whole site (`/`) for AI and archive crawlers: ia_archiver,
Applebot-Extended, CCBot, cohere-ai, cohere-training-data-crawler, ClaudeBot, GPTBot,
Meta-ExternalAgent. This is a clear signal against AI-related collection.

**Status:** restricted. Not collected. Rockstar's major announcements (e.g. GTA VI launch sales,
2026-11-20) also appear as Take-Two 8-K EX-99.1 exhibits, which we already hold from SEC EDGAR.

## S5 note: news RSS (checked 2026-12-10 by Claude, not legal advice)

**June design:** both June news collectors (`collect_gaming_press.py` and the news collector) used
Google News RSS search (`news.google.com/rss/search?q=...`), with `site:ign.com` etc. for "gaming
press". So in practice S5 was one source: Google News.

**Google News robots.txt:** `User-agent: *` -> `Disallow: /` with Allow only for /, /home,
/topics/, /publications/, /stories/, /swg/, /about. `/rss/` is **not** allowed. AI crawlers
(GPTBot, ClaudeBot, anthropic-ai, CCBot, PerplexityBot, ...) are disallowed completely.

**Google Terms of Service** (effective 2026-07-30) list as abuse: "using automated means to access
content from any of our services in violation of the machine-readable instructions on our web
pages (for example, robots.txt files that disallow crawling, training, or other activities)".

**Conclusion:** a script that queries Google News RSS conflicts with Google's terms. Not collected.
Also note: Google News items are only headline + outlet + date + a Google redirect link (no
article text), so their value for contradiction detection was limited anyway.

**Individual outlets' RSS feeds:** not checked yet. Each outlet has its own terms and robots.txt;
Anuj must name the outlets to check.

## S11 note: Guardian Open Platform API (checked 2026-12-10 by Claude, not legal advice)

**Offer:** free "Developer" key for non-commercial use (the access page names student
dissertations), 1 call/s, 500 calls/day, article text included.

**Terms** (`theguardian.com/open-platform/terms-and-conditions`; a newer clause 6(g) was added on
AI, text and data mining, scraping, bots and EU opt-outs): the content may not be used "for any
machine learning ... and/or artificial intelligence-related purposes (including the training or
development of such technologies)", nor for "text and data aggregation, analysis or mining";
content must be deleted or re-requested at least every 24 hours; content may not be altered; the
licence is for displaying content on a registered website.

**Conclusion:** not usable. Registering for a key means accepting these terms as a contract, and
the 24-hour deletion rule alone rules out a frozen evaluation snapshot. Not registered, nothing
collected.

## Distribution decision (Anuj, 2026-12-10)
- The GitHub repository ships **links only** (e.g. `configs/sources/take_two_ir_links.csv`),
  never the PDFs or their extracted text.
- Models trained or fine-tuned on S3 (Take-Two IR) data are **not published**. They stay local for
  the exam. Any future public model must be trained only on sources that allow it (e.g. SEC).

## Rules for everything we collect
1. Every document gets a provenance record (url, fetch time, content hash, license note).
2. Raw responses are never edited; cleaning happens in a later, versioned step.
3. A frozen snapshot is a dated list of content hashes. Evaluation names its snapshot.
4. If a source's terms forbid redistribution, the repository ships the collector and URL
   list, not the text. The brief explicitly accepts "lawful access instructions".


## News collection status (2026-12-11)

32 items saved by hand by Anuj (browser print to PDF; 2 copied texts): E8 4, E9 7, E12 5, E17 8,
E18 8. List with URLs, dates and notes: `configs/sources/news_links.csv`. Raw store:
`data/raw/news_manual/`. Not redistributed: GitHub gets the URL list only. Most large outlets block
AI crawlers in robots.txt (IGN, The Game Business, Investopedia, GamesIndustry.biz), so the script
downloader (`news_fetch.py`) was built and tested offline but not used for these.

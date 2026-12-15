# News search list (manual saving)

Every event below comes from Take-Two's own SEC filings or IR documents we already hold (source in
brackets). News coverage of these events is what we need: different outlets describing the same
facts, sometimes with different numbers, words or periods.

**Goal:** about 5-8 articles per event, about 100 in total. Quality over quantity.

## How to search (in your normal browser)

1. Open Google, type the search phrase, click **News**.
2. **Tools -> Any time -> Custom range**: from the event date to 3 days after.
3. Open the article. Save it only if you can read the **full text** (skip paywalls and pages
   that show only a teaser).

## How to save

1. In Chrome: **Cmd + P** -> Destination **Save as PDF**.
2. **More settings -> tick "Headers and footers"** (this prints the article's web address and date
   on each page, so the importer knows where it came from).
3. File name: **event ID + outlet**, e.g. `E12 Reuters.pdf`, `E12 VGC.pdf`.
4. Save everything into one folder, e.g. `Desktop/TTWO news/`.

## Which outlets

Prefer a **mix**, because differences between outlets are what we study:

- **Business / finance:** Reuters, AP, CNBC, Yahoo Finance, MarketWatch, Investopedia, Barron's
  and Bloomberg (only if the full text is readable).
- **Games industry:** GamesIndustry.biz, Video Games Chronicle (VGC), The Verge, IGN, GameSpot,
  Eurogamer, Kotaku, PC Gamer, Polygon.
- **Also useful:** a few automated stock-news sites (e.g. MarketBeat, Seeking Alpha news). They
  often mix up "revenue" and "net bookings", which is exactly what the contradiction detector must
  catch. Mark them in the file name, e.g. `E17 MarketBeat (auto).pdf`.

Skip: forums, Reddit, YouTube, social media posts, pages that need a login.

## Events

| ID | Date (search from) | What happened | Search phrases | Priority |
|---|---|---|---|---|
| E1 | 2024-03-28 | Take-Two agrees to buy Gearbox from Embracer [8-K 2024-04-01, agreement dated 2024-03-27] | `Take-Two Gearbox acquisition Embracer` | medium |
| E2 | 2024-04-16 | Cost-reduction plan: projects cancelled, headcount cut [8-K 2024-04-16, Item 2.05] | `Take-Two layoffs cost reduction` | high |
| E3 | 2024-05-16 | Q4 FY24 results; goodwill impairment $2,176M [8-K EX-99.1 2024-05-16] | `Take-Two fourth quarter results net bookings`, `Take-Two impairment` | high |
| E4 | 2024-06-12 | Embracer sells Take-Two shares (secondary offering) [8-K 2024-06-14] | `Embracer sells Take-Two shares` | low |
| E5 | 2024-08-08 | Q1 FY25 results [IR, 8-K] | `Take-Two first quarter results` | medium |
| E6 | 2024-11-06 | Q2 FY25 results [IR, 8-K] | `Take-Two second quarter results GTA 6` | medium |
| E7 | 2025-02-06 | Q3 FY25 results [IR, 8-K] | `Take-Two third quarter results` | medium |
| E8 | 2025-05-02 | GTA VI release date set: May 26, 2026 [8-K EX-99.1 2025-05-02] | `GTA 6 release date May 26 2026`, `GTA 6 delay Take-Two` | **very high** |
| E9 | 2025-05-15 | Q4 FY25 results; goodwill impairment $3,545M [8-K EX-99.1 2025-05-15] | `Take-Two results impairment`, `Take-Two net bookings outlook fiscal 2026` | **very high** |
| E10 | 2025-05-20 | Take-Two prices a public offering of common stock [8-K 2025-05-22] | `Take-Two stock offering` | low |
| E11 | 2025-08-07 | Q1 FY26 results [IR, 8-K] | `Take-Two first quarter results` | medium |
| E12 | 2025-11-06 | Q2 FY26 results; GTA VI moved to November 19, 2026 [8-K EX-99.1 2025-11-06] | `GTA 6 delayed November 19 2026`, `Take-Two earnings GTA 6 delay` | **very high** |
| E13 | 2026-02-03 | Q3 FY26 results [IR, 8-K] | `Take-Two third quarter results` | medium |
| E14 | 2026-05-21 | Q4 FY26 results [IR, 8-K] | `Take-Two fiscal 2027 outlook net bookings` | high |
| E15 | 2026-08-07 | Q1 FY27 results [IR, 8-K] | `Take-Two first quarter results GTA 6` | high |
| E16 | 2026-09-28 | New long-term Xbox publisher license agreement with Microsoft [8-K 2026-09-30] | `Take-Two Microsoft Xbox agreement` | low |
| E17 | 2026-11-09 | Q2 FY27 results: net bookings $1.60B, GAAP revenue $1.50B [8-K EX-99.1 2026-11-09] | `Take-Two revenue second quarter`, `Take-Two net bookings 1.6 billion` | **very high** |
| E18 | 2026-11-19 | GTA VI launch; $3.79B day-one retail sales, 32.5M units pre-release [8-K EX-99.1 2026-11-20] | `GTA 6 sales record`, `GTA 6 day one sales` | **very high** |

**Suggested order:** the "very high" events first (E8, E9, E12, E17, E18), then high, then the
rest if you still have energy. Even only the five "very high" events give us real cross-source
contradictions to work with.

## Why these events

- **Earnings days**: many outlets report the same numbers within hours, with different wording
  ("revenue" vs "net bookings", quarter vs year, GAAP vs non-GAAP). Ideal for contradiction and
  terminology cases.
- **GTA VI date changes (E8, E12)**: a fact that changes over time; good for the timeline and for
  "different period" vs real contradiction.
- **Impairments (E3, E9)**: big losses that need several documents to explain (multi-step
  questions).
- **Launch (E18)**: company figures vs third-party estimates (different sources and windows).

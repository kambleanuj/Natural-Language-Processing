# Scope and entity list (DRAFT - verify before freezing)

## Subject
Take-Two Interactive Software, Inc. (CIK 0000946581). Fiscal year ends **March 31**
(verified from the SEC filing index). GTA VI is the largest single event, but the system
covers the whole company, because the brief rewards connecting information across sources.

## Time window (proposal, you decide)
From fiscal year 2025 (2024-04-01) up to the snapshot date. Older filings may be added as
background but are not queried in evaluation unless noted.

## Business areas to cover
Each area needs enough documents from at least two source types, so that cross-source
questions and conflicts exist in the data:

| Area | Examples (from memory - confirm in 10-K and Exhibit 21.1) |
|---|---|
| Rockstar Games | GTA, Red Dead, launch events, delays |
| 2K and its studios | Sports titles, Borderlands, Civilization, others |
| Zynga / mobile | Mobile titles, recurrent consumer spending |
| Corporate and financial | Net bookings, GAAP revenue, guidance, executives, M&A, buybacks |

**Primary source for the entity list:** the subsidiary list in each 10-K (Exhibit 21.1) and
the business description in the 10-K. Do not rely on this table.

## Entity types (for NER)
COMPANY, STUDIO_OR_LABEL, GAME, PLATFORM, PERSON, METRIC, MONEY, PERCENT, DATE_OR_PERIOD,
EVENT (release, delay, earnings, acquisition).

## Relation types (for relationship extraction)
`parent_of`, `develops`, `publishes`, `released_on` (game -> platform), `release_date`,
`reports_metric` (company, metric, value, period), `guides_metric` (guidance for a period),
`executive_of`, `acquired`.

## Query types the system must support
exact terminology (tickers, figures, titles), semantic (why/how), temporal (when/what changed),
relationship (who/what is connected to), and multi-document (needs two or more sources).

## Contradiction labels (annotation taxonomy)
`contradiction` | `different_period` | `different_entity` | `different_scope` |
`terminology` | `consistent`. Example: "net bookings" versus "GAAP net revenue" is
`terminology`, not a conflict.

## Exclusions and data ethics
- No personal data beyond public statements by named executives in official or press sources.
- Community text (reviews, forums) is stored without usernames and used only in aggregate.
- Copyrighted pages (e.g. transcripts) are fetched by script for local use; the repository
  ships URLs and scripts, not redistributed text (see SOURCES.md).

## Known limitations (grow this list as we learn)
- Single company, English only.
- News outlets syndicate and rewrite each other, so near-duplicates are common.
- Third-party estimates (analysts, research firms) differ in method and period from company
  figures; the system must not treat them as the same kind of evidence.

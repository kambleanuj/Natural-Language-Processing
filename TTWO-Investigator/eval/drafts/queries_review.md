# Evaluation questions: DRAFT for Anuj's check

69 questions (50 **test**, 19 **dev**). Drafted by Claude from the frozen snapshot `f8bea7c6d220`; every quote below
was checked by script to occur verbatim in the named document. **They are not gold until you check them.**

How to check: open each source if needed (the quote tells you where), then fill in `queries_review.csv`:
`verdict` = `ok` / `fix` / `drop`; for `fix` write the corrected answer (or label) in `corrected_answer`. Takes ~60-90 min.

**New column `intent` in the CSV (for the intent classifier, section C):** what the WORDING of the question asks,
one of exact_lookup, numeric_metric, temporal, relationship, semantic_explain, comparison_multi, contradiction_check.
It can differ from `type`: e.g. "What capital expenditures did Take-Two expect for fiscal 2027?" is type
contradiction (the sources conflict) but its intent is numeric_metric. Pre-filled as a draft; empty cells need your choice.


**Other acceptable sources (please note them):** each fact currently has ONE reference document. If you know that another
document states the same fact (e.g. The Game Business also says GTA V sold 220 million units), write it in `notes`
("also: The Game Business 2025-11-06"). Otherwise the evaluation counts a correct passage from another source as a miss
(this happened in the section D dev check).

Contradiction labels: contradiction, different_period, different_entity, different_scope, terminology, consistent.

## Q001 [test] numeric
**Q:** What were Take-Two's Net Bookings in the second quarter of fiscal 2027?  
**Draft answer:** $1.60 billion.
- SEC EDGAR (Take-Two Interactive) (2026-11-09, 8-K/EX-99.1): "Fiscal second quarter Net Bookings were $1.60 billion"

## Q002 [dev] numeric
**Q:** What was Take-Two's GAAP net revenue in Q2 FY2027, and how did it compare with a year earlier?  
**Draft answer:** $1.50 billion, compared with $1.77 billion in the prior-year second quarter.
- SEC EDGAR (Take-Two Interactive) (2026-11-09, 8-K/EX-99.1): "GAAP net revenue was $1.50 billion, compared to $1.77 billion"

## Q003 [dev] numeric
**Q:** What GAAP net loss did Take-Two report for its fiscal second quarter 2027?  
**Draft answer:** $54.0 million, or $0.29 per share (vs $133.9 million, or $0.73 per share, a year earlier).
- SEC EDGAR (Take-Two Interactive) (2026-11-09, 8-K/EX-99.1): "GAAP net loss was $54.0 million, or $0.29 per share"

## Q004 [test] numeric
**Q:** What full-year fiscal 2027 Net Bookings outlook did Take-Two give in November 2026?  
**Draft answer:** $8.0 to $8.2 billion (reiterated).
- SEC EDGAR (Take-Two Interactive) (2026-11-09, 8-K/EX-99.1): "reiterates expectation for Net Bookings of $8.0 to $8.2 billion"

## Q005 [dev] numeric
**Q:** What Net Bookings guidance did Take-Two give for Q3 fiscal 2027?  
**Draft answer:** $3.35 billion to $3.5 billion, driven by the release of Grand Theft Auto VI.
- Take-Two Interactive (Investor Relations) (2026-11-09, earnings_presentation): "We expect to deliver Net Bookings of $3.35 billion to $3.5 billion"

## Q006 [test] numeric
**Q:** How much goodwill impairment did Take-Two record in fiscal year 2025?  
**Draft answer:** $3,545.2 million (vs $2,342.1 million in fiscal 2024).
- SEC EDGAR (Take-Two Interactive) (2025-05-20, 10-K): "goodwill impairment charges of $ 3,545.2 and $ 2,342.1"

## Q007 [test] numeric
**Q:** What day-one retail sales did Take-Two announce for Grand Theft Auto VI?  
**Draft answer:** $3.79 billion in day one retail sales (company estimate).
- SEC EDGAR (Take-Two Interactive) (2026-11-20, 8-K/EX-99.1): "Grand Theft Auto VI day one retail sales* reached $3.79 billion"

## Q008 [test] numeric
**Q:** How many units of GTA VI were sold before release according to Take-Two?  
**Draft answer:** 32.5 million units pre-release.
- SEC EDGAR (Take-Two Interactive) (2026-11-20, 8-K/EX-99.1): "Grand Theft Auto VI sold 32.5 million units pre-release"

## Q009 [test] exact
**Q:** What Metacritic score did Grand Theft Auto VI achieve at launch?  
**Draft answer:** 99.
- SEC EDGAR (Take-Two Interactive) (2026-11-20, 8-K/EX-99.1): "near perfect score of 99 on Metacritic"

## Q010 [test] numeric
**Q:** How many units had Grand Theft Auto V sold-in according to Take-Two's November 2025 10-Q?  
**Draft answer:** Over 220 million units worldwide.
- SEC EDGAR (Take-Two Interactive) (2025-11-07, 10-Q): "has sold-in over 220 million units worldwide"

## Q011 [test] numeric
**Q:** By how much did Net Bookings from recurrent consumer spending change in Q2 FY2027?  
**Draft answer:** They decreased 9% and were 81% of total Net Bookings.
- SEC EDGAR (Take-Two Interactive) (2026-11-09, 8-K/EX-99.1): "Net Bookings from recurrent consumer spending** decreased 9%"

## Q012 [test] numeric
**Q:** What were Take-Two's total Net Bookings for fiscal year 2025?  
**Draft answer:** $5.65 billion, up 6% from $5.33 billion.
- SEC EDGAR (Take-Two Interactive) (2025-05-15, 8-K/EX-99.1): "Total Net Bookings* grew 6% to $5.65 billion"

## Q013 [test] numeric
**Q:** What were Take-Two's Net Bookings for fiscal year 2026?  
**Draft answer:** $6.72 billion.
- SEC EDGAR (Take-Two Interactive) (2026-05-21, 8-K/EX-99.1): "$6.72 billion fiscal year 2026 Net Bookings"

## Q014 [test] numeric
**Q:** What were Take-Two's Net Bookings in Q1 fiscal 2027 compared with guidance?  
**Draft answer:** $1.39 billion, slightly above the company's guidance range.
- SEC EDGAR (Take-Two Interactive) (2026-08-07, 8-K/EX-99.1): "Fiscal first quarter Net Bookings were $1.39 billion, slightly above Company's guidance range"

## Q015 [test] numeric
**Q:** How much capital expenditure did Take-Two plan for fiscal 2027 and why was it raised?  
**Draft answer:** About $290 million, up from the prior forecast because of a planned real estate purchase.
- Take-Two Interactive (Investor Relations) (2026-08-07, prepared_remarks): "approximately $290 million of capital expenditures, which is up from our prior forecast, due to a planned real estate purchase"

## Q016 [test] exact
**Q:** How many full-time employees did Take-Two have as of March 31, 2026?  
**Draft answer:** 12,909, including 9,998 in development studios.
- SEC EDGAR (Take-Two Interactive) (2026-05-22, 10-K): "12,909 full-time employees as of March 31, 2026"

## Q017 [dev] exact
**Q:** What is the address of Take-Two's principal executive offices?  
**Draft answer:** 110 West 44th Street, New York, New York 10036.
- SEC EDGAR (Take-Two Interactive) (2024-04-01, 8-K): "110 West 44th Street , New York , New York 10036"

## Q018 [test] relationship
**Q:** Who is Take-Two's Chief Financial Officer?  
**Draft answer:** Lainie Goldstein.
- SEC EDGAR (Take-Two Interactive) (2026-05-22, 10-K): "/s/ LAINIE GOLDSTEIN Chief Financial Officer"

## Q019 [test] relationship
**Q:** Who is the Chairman and CEO of the company that owns Rockstar Games?  
**Draft answer:** Strauss Zelnick, Chairman and CEO of Take-Two Interactive (Rockstar Games is a Take-Two label).
- SEC EDGAR (Take-Two Interactive) (2026-05-22, 10-K): "/s/ STRAUSS ZELNICK Chairman and Chief Executive Officer"
- SEC EDGAR (Take-Two Interactive) (2024-05-22, 10-K): "We expect Rockstar Games, our wholly-owned publisher of the Grand Theft Auto"

## Q020 [test] relationship
**Q:** From whom did Take-Two agree to buy Gearbox, and for what base price?  
**Draft answer:** From Gearbox Entertainment Company Holding AB (parent: Embracer Group AB), base purchase price $460 million.
- SEC EDGAR (Take-Two Interactive) (2024-04-01, 8-K): "Embracer Group AB, a company organized under the laws of Sweden"
- SEC EDGAR (Take-Two Interactive) (2024-04-01, 8-K): "The base purchase price for all of Gearbox’s issued and outstanding capital stock is $460 million"

## Q021 [dev] relationship
**Q:** In which jurisdiction is Rockstar Games, Inc. incorporated?  
**Draft answer:** Delaware.
- SEC EDGAR (Take-Two Interactive) (2026-05-22, 10-K/EX-21.1): "Rockstar Games, Inc. Delaware"

## Q022 [test] relationship
**Q:** Which Take-Two subsidiaries are incorporated in Serbia?  
**Draft answer:** Nom Nom Nom d.o.o Beograd and Nordeus d.o.o Beograd.
- SEC EDGAR (Take-Two Interactive) (2026-05-22, 10-K/EX-21.1): "Nordeus d.o.o Beograd Serbia"
- SEC EDGAR (Take-Two Interactive) (2026-05-22, 10-K/EX-21.1): "Nom Nom Nom d.o.o Beograd Serbia"

## Q023 [dev] relationship
**Q:** Which label publishes Borderlands 4 and on which platforms was it planned?  
**Draft answer:** 2K; PS5, Xbox Series X|S and PC (planned for September 12, 2025).
- SEC EDGAR (Take-Two Interactive) (2025-05-15, 8-K/EX-99.1): "2K Borderlands 4 PS5, Xbox Series X|S, PC September 12, 2025"

## Q024 [test] temporal
**Q:** To which date was GTA VI moved in May 2025?  
**Draft answer:** May 26, 2026.
- The Shortcut (2025-05-02, news_article): "“Grand Theft Auto VI is now set to release on May 26, 2026,”"

## Q025 [test] temporal
**Q:** When did Take-Two say GTA VI would release after the November 2025 delay?  
**Draft answer:** November 19, 2026.
- Take-Two Interactive (Investor Relations) (2025-11-06, prepared_remarks): "l now be released on November 19, 2026"

## Q026 [dev] temporal
**Q:** How did the planned release date of GTA VI change over time?  
**Draft answer:** Fall of calendar 2025 (2024 guidance) -> May 26, 2026 (announced May 2025) -> November 19, 2026 (announced November 2025); it launched November 19, 2026.
- SEC EDGAR (Take-Two Interactive) (2024-11-06, 8-K/EX-99.1): "Grand Theft Auto VI PS5, Xbox Series X|S Fall of calendar"
- The Shortcut (2025-05-02, news_article): "set to release on May 26, 2026"
- Take-Two Interactive (Investor Relations) (2025-11-06, prepared_remarks): "l now be released on November 19, 2026"
- SEC EDGAR (Take-Two Interactive) (2026-11-20, 8-K/EX-99.1): "Grand Theft Auto VI day one retail sales"

## Q027 [test] temporal
**Q:** How did Take-Two's full-time headcount change from March 2024 to March 2026?  
**Draft answer:** 12,371 (Mar 2024) -> 12,928 (Mar 2025) -> 12,909 (Mar 2026).
- SEC EDGAR (Take-Two Interactive) (2024-05-22, 10-K): "12,371 full-time employees as of March 31, 2024"
- SEC EDGAR (Take-Two Interactive) (2025-05-20, 10-K): "12,928 full-time employees as of March 31, 2025"
- SEC EDGAR (Take-Two Interactive) (2026-05-22, 10-K): "12,909 full-time employees as of March 31, 2026"

## Q028 [test] temporal
**Q:** What were Net Bookings in Q2 FY2026, the year before the Q2 FY2027 decline?  
**Draft answer:** $1.96 billion (up 33% from $1.47 billion), above guidance.
- SEC EDGAR (Take-Two Interactive) (2025-11-06, 8-K/EX-99.1): "Total Net Bookings* grew 33% to $1.96 billion"

## Q029 [test] temporal
**Q:** When did Grand Theft Auto VI development begin in earnest, according to Take-Two?  
**Draft answer:** In 2020, after the success of Red Dead Redemption 2.
- Take-Two Interactive (Investor Relations) (2025-05-15, prepared_remarks): "Grand Theft Auto VI began development in earnest in 2020"

## Q030 [dev] temporal
**Q:** What were Take-Two's Net Bookings in Q4 fiscal 2025 and how much did they grow?  
**Draft answer:** $1.58 billion, up 17% from $1.35 billion.
- SEC EDGAR (Take-Two Interactive) (2025-05-15, 8-K/EX-99.1): "Total Net Bookings* grew 17% to $1.58 billion"

## Q031 [test] temporal
**Q:** When was Sid Meier's Civilization VII scheduled to release?  
**Draft answer:** February 11, 2025.
- SEC EDGAR (Take-Two Interactive) (2024-11-06, 8-K/EX-99.1): "Sid Meier's Civilization VII PS5, PS4, Xbox Series X|S, Xbox One, PC, Switch February 11, 2025"

## Q032 [test] semantic
**Q:** Why did Rockstar postpone GTA VI to November 2026?  
**Draft answer:** To give the team more time to finish the game with the level of polish players expect.
- Take-Two Interactive (Investor Relations) (2025-11-06, prepared_remarks): "giving the team some additional time to finish the game with the high level of polish players expect and deserve"

## Q033 [dev] semantic
**Q:** Why did NBA 2K27 fall short of Take-Two's expectations?  
**Draft answer:** An unusually crowded launch window (and, per Zelnick, players holding off for GTA VI); it still sold 4 million units.
- GameDev.net (2026-11-09, news_article): "Take-Two pointed to an unusually crowded launch window"
- KuCoin (2026-11-09, news_article): "many players have chosen to hold off on purchasing NBA 2K27"

## Q034 [test] semantic
**Q:** What explains the year-over-year drop in Take-Two's Net Bookings in Q2 FY2027?  
**Draft answer:** A high base: the prior-year quarter had Mafia: The Old Country and Borderlands 4; no major new release this quarter.
- Inven Global (2026-11-09, news_article): "largely attributed to a high base effect resulting from consecutive major title releases"

## Q035 [test] semantic
**Q:** How was demand for GTA VI described before launch in November 2026?  
**Draft answer:** Pre-orders were 'tracking far in excess' of initial expectations.
- GamesIndustry.biz (2026-11-09, news_article): "pre-orders for Grand Theft Auto 6 are "tracking far in excess of our initial expectations.""

## Q036 [test] semantic
**Q:** How does Sensor Tower estimate video game sales?  
**Draft answer:** It reconstructs results from email receipts and public store profiles (PlayStation and Xbox), so its figures are estimates.
- Pasquale Pillitteri (2026-11-20, news_article): "email receipts and public profiles"

## Q037 [test] multi_hop
**Q:** How large is the gap between Take-Two's GTA VI day-one figure and Sensor Tower's estimate?  
**Draft answer:** $3.79 billion (Take-Two) vs about $2.36 billion (Sensor Tower): about $1.43 billion; they measure different things.
- SEC EDGAR (Take-Two Interactive) (2026-11-20, 8-K/EX-99.1): "reached $3.79 billion"
- Pasquale Pillitteri (2026-11-20, news_article): "Sensor Tower had estimated $2.36 billion"

## Q038 [test] multi_hop
**Q:** Did Take-Two's Q2 FY2027 Net Bookings meet the guidance it gave in August 2026?  
**Draft answer:** No: $1.60 billion vs guidance of $1.62-$1.67 billion (slightly below).
- SEC EDGAR (Take-Two Interactive) (2026-11-09, 8-K/EX-99.1): "Net Bookings were $1.60 billion"
- Take-Two Interactive (Investor Relations) (2026-08-07, earnings_presentation): "We expect to deliver Net Bookings of $1.62 billion to $1.67 billion"

## Q039 [test] multi_hop
**Q:** How did Take-Two's Net Bookings change from Q2 FY2026 to Q2 FY2027?  
**Draft answer:** From $1.96 billion to $1.60 billion: down 18%.
- SEC EDGAR (Take-Two Interactive) (2025-11-06, 8-K/EX-99.1): "Net Bookings were $1.96 billion"
- SEC EDGAR (Take-Two Interactive) (2026-11-09, 8-K/EX-99.1): "18% to $1.60 billion compared to $1.96 billion"

## Q040 [dev] multi_hop
**Q:** How does GTA VI's first-day sales compare with GTA V's first 24 hours?  
**Draft answer:** GTA VI: $3.79 billion day-one retail sales (company); GTA V: about $800 million in its first 24 hours (2013), so roughly 4.7 times.
- SEC EDGAR (Take-Two Interactive) (2026-11-20, 8-K/EX-99.1): "reached $3.79 billion"
- Yahoo Finance (2026-11-12, news_article): "Grand Theft Auto V generated more than $800 million worldwide in its first 24 hours"

## Q041 [dev] multi_hop
**Q:** How did GTA V's sell-in grow between November 2025 and November 2026?  
**Draft answer:** From over 220 million units (10-Q, Nov 2025) to nearly 235 million (Nov 2026).
- SEC EDGAR (Take-Two Interactive) (2025-11-07, 10-Q): "sold-in over 220 million units worldwide"
- Take-Two Interactive (Investor Relations) (2026-11-09, prepared_remarks): "nearly 235 million units worldwide"

## Q042 [test] multi_hop
**Q:** What did Take-Two's fiscal 2026 Net Bookings outlook look like in February 2026 versus the final result?  
**Draft answer:** Outlook $6.65-$6.7 billion (Feb 2026); actual $6.72 billion (May 2026), slightly above.
- SEC EDGAR (Take-Two Interactive) (2026-02-03, 8-K/EX-99.1): "expected to range from $6.65 to $6.7 billion"
- SEC EDGAR (Take-Two Interactive) (2026-05-21, 8-K/EX-99.1): "$6.72 billion fiscal year 2026 Net Bookings"

## Q043 [test] contradiction / contradiction
**Q:** On what day did Take-Two hold its Q4 fiscal 2025 earnings call, and do sources agree?  
**Draft answer:** Thursday, May 15, 2025 (release and IR dated May 15). Fightful says 'Friday, May 16': a factual error.
- SEC EDGAR (Take-Two Interactive) (2025-05-15, 8-K/EX-99.1): "Reports Results for Fourth Quarter and Fiscal Year 2025"
- Fightful (2025-05-16, news_article): "On Friday, May 16, Take-Two Interactive held their quarterly earnings call"

## Q044 [test] contradiction / contradiction
**Q:** What new GTA VI release date did outlets report on May 2, 2025?  
**Draft answer:** May 26, 2026 (Rockstar). The Shortcut's body text says 'March 26, 2026' while quoting Rockstar's 'May 26, 2026': an error inside one article.
- The Shortcut (2025-05-02, news_article): "The GTA 6 release date is now March 26, 2026"
- The Shortcut (2025-05-02, news_article): "is now set to release on May 26, 2026"

## Q045 [test] contradiction / contradiction
**Q:** How much did Take-Two's GAAP net revenue fall in Q2 FY2027 in percent?  
**Draft answer:** SEC table: $1,497.0M vs $1,773.8M = -15.6%. GamesIndustry '16%' and Inven 'about 16%' are rounding (consistent); KuCoin's '15.4%' matches neither the exact nor the rounded figures (likely error).
- SEC EDGAR (Take-Two Interactive) (2026-11-09, 8-K/EX-99.1): "Net revenue $ 1,497.0 100 % $ 1,773.8 100 %"
- GamesIndustry.biz (2026-11-09, news_article): "net revenue down 16% to $1.50 billion"
- KuCoin (2026-11-09, news_article): "down 15.4%"

## Q046 [dev] contradiction / terminology
**Q:** Did recurrent consumer spending fall 5% or 9% in Q2 FY2027?  
**Draft answer:** Both: -5% on a GAAP net revenue basis, -9% on a Net Bookings basis. Different measures, not a contradiction.
- SEC EDGAR (Take-Two Interactive) (2026-11-09, 8-K/EX-99.1): "Recurrent consumer spending** decreased 5%"
- SEC EDGAR (Take-Two Interactive) (2026-11-09, 8-K/EX-99.1): "Net Bookings from recurrent consumer spending** decreased 9%"

## Q047 [test] contradiction / different_scope
**Q:** Did recurrent consumer spending grow or shrink at Take-Two in Q2 FY2027?  
**Draft answer:** Company-wide it decreased (5% GAAP, 9% Net Bookings); it grew double digits only for the Grand Theft Auto series. Different scope.
- GamesIndustry.biz (2026-11-09, news_article): "both recurrent consumer spending and average monthly GTA+ members grew by a double-digit percentage"
- Take-Two Interactive (Investor Relations) (2026-11-09, prepared_remarks): "The series grew a double digit percentage for both Recurrent Consumer Spending"
- SEC EDGAR (Take-Two Interactive) (2026-11-09, 8-K/EX-99.1): "decreased 9%"

## Q048 [test] contradiction / different_scope
**Q:** Did Take-Two beat or miss expectations in Q2 FY2027?  
**Draft answer:** Both, for different measures: adjusted EPS of $1 beat the Zacks consensus of 90 cents; Net Bookings ($1.60B) missed the company's own $1.62-1.67B guidance.
- TradingView (Zacks) (2026-11-10, news_article): "adjusted earnings of $1 per share, beating the Zacks Consensus Estimate"
- GamesBeat (2026-11-09, news_article): "down 18% and below"

## Q049 [dev] contradiction / different_period
**Q:** Did Take-Two's stock fall or rise around the Q2 FY2027 report?  
**Draft answer:** It fell 3.5% to $207.40 in the regular session on Nov 9 and rose after hours / on Nov 10 (+4.96% at 9:53 a.m.). Different time windows.
- Investor's Business Daily (2026-11-09, news_article): "During the regular session, Take-Two shares fell 3.5% to close at 207.40"
- TradingView (GuruFocus) (2026-11-10, news_article): "shares rose 4.96% to $217.69 as of 9:53 a.m. ET"

## Q050 [dev] contradiction / terminology
**Q:** Was GTA VI's $3.79 billion day-one figure revenue?  
**Draft answer:** No. Take-Two calls it day one retail sales (consumer spending at retail), not Take-Two revenue; Esquire India calls it 'revenue' (terminology error).
- SEC EDGAR (Take-Two Interactive) (2026-11-20, 8-K/EX-99.1): "day one retail sales* reached $3.79 billion"
- Esquire India (2026-11-24, news_article): "$3.79 billion in revenue on day 1"

## Q051 [test] contradiction / different_entity
**Q:** How many GTA VI pre-orders or pre-release units were there?  
**Draft answer:** Take-Two: 32.5 million units pre-release (Nov 20). Sensor Tower: ~10.31 million digital pre-orders (Nov 11-12, estimate). Forbes-cited analysts: 15 million pre-orders. Different sources, windows and scope.
- SEC EDGAR (Take-Two Interactive) (2026-11-20, 8-K/EX-99.1): "sold 32.5 million units pre-release"
- TweakTown (2026-11-11, news_article): "10.31 million units net of returns"
- Esquire India (2026-11-24, news_article): "had already reached 15 million pre-orders"

## Q052 [test] contradiction / different_period
**Q:** How much did GTA VI make: $3.79 billion or $5 billion?  
**Draft answer:** $3.79 billion is day-one retail sales (company); $5 billion is a reported total by the end of November (Esquire citing IGN). Different periods.
- SEC EDGAR (Take-Two Interactive) (2026-11-20, 8-K/EX-99.1): "reached $3.79 billion"
- Esquire India (2026-12-10, news_article): "made $5 billion by the time November ended"

## Q053 [test] contradiction / contradiction
**Q:** What capital expenditures did Take-Two expect for fiscal 2027?  
**Draft answer:** About $290 million (company; also Zacks). KuCoin's '$2.9 billion' is wrong by a factor of ten (likely translation error).
- Take-Two Interactive (Investor Relations) (2026-08-07, prepared_remarks): "approximately $290 million of capital expenditures"
- TradingView (Zacks) (2026-11-10, news_article): "capital expenditures of approximately $290 million"
- KuCoin (2026-11-09, news_article): "capital expenditures raised to approximately $2.9 billion"

## Q054 [dev] contradiction / contradiction
**Q:** By what percentage did Take-Two's Net Bookings grow in Q4 fiscal 2025?  
**Draft answer:** 17% ($1.58B vs $1.35B, SEC release). GamesIndustry.biz wrote 'up 13%' for Net Bookings; 13% is the GAAP net revenue growth. Error / mixed-up metrics.
- SEC EDGAR (Take-Two Interactive) (2025-05-15, 8-K/EX-99.1): "Total Net Bookings* grew 17% to $1.58 billion"
- SEC EDGAR (Take-Two Interactive) (2025-05-15, 8-K/EX-99.1): "GAAP net revenue increased 13% to $1.58 billion"
- GamesIndustry.biz (2025-05-15, news_article): "Total net bookings: $1.582 billion (up 13% year-over-year)"

## Q055 [test] contradiction / different_scope
**Q:** How much had GTA VI pre-orders earned on PlayStation versus in total by mid-November 2026?  
**Draft answer:** Sensor Tower estimate: about $751 million on PS5 (7.73M copies) out of about $1 billion total (10.31M). PS5-only vs total: different scope.
- GamingBolt (2026-11-12, news_article): "7.73 million copies sold and"
- TweakTown (2026-11-11, news_article): "$1 billion and 10.31 million units"

## Q056 [test] contradiction / different_period
**Q:** How many copies has GTA V sold: 220 million or 235 million?  
**Draft answer:** Both true at different times: over 220 million (Nov 2025 10-Q), nearly 235 million (Nov 2026). Different periods.
- SEC EDGAR (Take-Two Interactive) (2025-11-07, 10-Q): "sold-in over 220 million units worldwide"
- GamesIndustry.biz (2026-11-09, news_article): "old nearly 235 million units"

## Q057 [test] contradiction / consistent
**Q:** Was the GamesIndustry.biz report on the November 2025 delay correct about the new date?  
**Draft answer:** It was first published with 26 November and corrected to November 19, 2026 (the URL still says 26 November). The corrected text agrees with Take-Two.
- GamesIndustry.biz (2025-11-06, news_article): "amended to correct the date of GTA 6's release"
- Take-Two Interactive (Investor Relations) (2025-11-06, prepared_remarks): "November 19, 2026"

## Q058 [test] contradiction / consistent
**Q:** Do Take-Two and GamesIndustry.biz agree on Q2 FY2027 Net Bookings?  
**Draft answer:** Yes: $1.60 billion, down 18%, in both.
- SEC EDGAR (Take-Two Interactive) (2026-11-09, 8-K/EX-99.1): "18% to $1.60 billion"
- GamesIndustry.biz (2026-11-09, news_article): "net bookings down 18% to $1.60 billion"

## Q059 [test] abstain / NOT ANSWERABLE
**Q:** What were Take-Two's actual Net Bookings for Q3 fiscal 2027?  
**Draft answer:** Not in the corpus: Q3 FY2027 results were not yet reported at the snapshot date; only guidance ($3.35-$3.5 billion) exists.
- Take-Two Interactive (Investor Relations) (2026-11-09, earnings_presentation): "We expect to deliver Net Bookings of $3.35 billion to $3.5 billion"

## Q060 [test] abstain / NOT ANSWERABLE
**Q:** On what date will GTA VI be released on PC?  
**Draft answer:** Not in the corpus: no PC release date is stated; launch was PS5 and Xbox Series X|S only.
- The Shortcut (2025-05-02, news_article): "still no word of GTA 6 on PC"

## Q061 [dev] abstain / NOT ANSWERABLE
**Q:** How much did it cost Take-Two to develop GTA VI according to Take-Two?  
**Draft answer:** Not disclosed by Take-Two in the corpus; only third-party estimates are reported in news.
- (no evidence: the expected behaviour is to say the information is missing)

## Q062 [test] abstain / NOT ANSWERABLE
**Q:** What were Zynga's standalone Net Bookings in Q2 FY2027?  
**Draft answer:** Not reported as a standalone figure in the corpus.
- (no evidence: the expected behaviour is to say the information is missing)

## Q063 [test] abstain / NOT ANSWERABLE
**Q:** What was Take-Two's net bookings figure for fiscal 2028?  
**Draft answer:** Not available (fiscal 2028 has not happened; no outlook in the corpus).
- (no evidence: the expected behaviour is to say the information is missing)

## Q064 [dev] exact
**Q:** How many units did NBA 2K27 sell in its launch period, according to Zelnick?  
**Draft answer:** 4 million units so far (second biggest launch in franchise history).
- Investor's Business Daily (2026-11-09, news_article): "4 million units sold so far"

## Q065 [test] exact
**Q:** What did Take-Two's stock do immediately after the November 2025 GTA VI delay?  
**Draft answer:** It fell sharply ('took a beating' / 'tanks', GameSpot); exact percentage not in the saved GameSpot article.
- GameSpot (2025-11-06, news_article): "Take-Two’s stock price took a beating after the news was"

## Q066 [test] numeric
**Q:** How many hours of GTA VI live streams were watched within 26 hours of release?  
**Draft answer:** 118 million hours, peak 7.25 million concurrent viewers (Chosun Ilbo).
- Chosun Ilbo (English) (2026-11-23, news_article): "118 million hours"

## Q067 [dev] numeric
**Q:** What share of Take-Two's Q2 FY2027 Net Bookings came from recurrent consumer spending?  
**Draft answer:** 81%.
- SEC EDGAR (Take-Two Interactive) (2026-11-09, 8-K/EX-99.1): "accounted for 81% of total Net Bookings"

## Q068 [test] exact / NOT ANSWERABLE
**Q:** Which Nordic market regulator banned GTA VI in December 2026?  
**Draft answer:** None: the ban reported in December 2026 was by Iraq's Communications and Media Commission (the question's premise is wrong).
- Esquire India (2026-12-10, news_article): "Communications and Media Commission has banned the game"

## Q069 [dev] semantic
**Q:** What risks did Take-Two point to before GTA VI's launch in the Q2 FY2027 call?  
**Draft answer:** It chose not to change its outlook ten days before launch and would know more after release (cautious, no adjustment).
- KuCoin (2026-11-09, news_article): "we have chosen not to adjust ou"

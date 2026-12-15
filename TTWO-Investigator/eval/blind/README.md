# Blind claim pairs: how to label (about 45-60 minutes)

`claim_pairs_blind.csv` has **60 pairs of statements** sampled by script from the corpus
(seed 20261212). **Claude has not read them and has not labelled them**, so your labels are an
independent test of the contradiction checker. Please don't show them to Claude until you are done.

For each row read `claim_a` and `claim_b` (with source, date and document) and fill in:

- `label`: one of the six labels below
- `confidence`: `high` / `low`
- `comment`: optional (why, or what is unclear)

| label | use it when ... | example from the development set |
|---|---|---|
| `contradiction` | both talk about the same thing, same scope, same period, same kind of source, and the numbers/facts disagree | SEC: Net Bookings grew 17% vs GamesIndustry.biz: Net Bookings up 13% (same quarter) |
| `different_period` | the difference is explained by different times or time windows | stock -3.5% at the Nov 9 close vs +4.96% on Nov 10 morning |
| `different_entity` | a company figure vs a third-party estimate (Sensor Tower, analysts) | 32.5M units (Take-Two) vs 10.31M (Sensor Tower estimate) |
| `different_scope` | different subject or measure: company vs one game series / one platform; EPS vs bookings | recurrent spending of the GTA series grew vs company total fell |
| `terminology` | related but different metrics or bases | RCS -5% (GAAP revenue basis) vs -9% (Net Bookings basis); retail sales called "revenue" |
| `consistent` | they agree (rounding allowed: "16%" vs -15.6% is consistent) | $290M vs "approximately $290 million" |
| `unrelated` | the two statements are not about the same thing at all (sampling noise) | (new label, only for the blind set) |

Notes
- Many pairs come from company documents (IR/SEC), so expect many `consistent`, `different_period`
  and `unrelated` pairs and only a few real contradictions; that is normal.
- If one statement is a forecast/guidance and the other an actual result for the same period,
  use `different_scope` and say so in `comment`.
- When unsure between two labels, pick one and set `confidence` to `low`.

After labelling, tell Claude; it then runs `python experiments/e_contradiction_blind.py` (which
refuses to run while any label is empty).

# Prompt for Claude Design: "TTWO Investigator: The Evidence Desk"

Copy everything below the line into Claude Design.

---

Design a desktop web app called **TTWO Investigator**, subtitled **"The Evidence Desk"**. It is an evidence-first investigation tool for Take-Two Interactive (Rockstar Games, 2K, Zynga). It reads SEC filings, investor-relations PDFs and news articles, and answers questions with sources. It shows which statements are supported, which conflict, what it inferred and what is missing.

The main user is a **CEO**: busy, not technical, wants the answer and how far to trust it in 10 seconds. The second user is a **university examiner** grading the NLP system. They must be able to upload new documents, ask unseen questions, inspect evidence and compare retrieval strategies. Both must be served by the same app, through a **Briefing / Analyst** mode switch.

## 1. The concept (what makes it unique)

It must NOT look like another AI website. Forbidden:
- chat bubbles or a ChatGPT-style chat layout;
- purple/blue gradients, aurora or shader backgrounds, glassmorphism, glowing orbs;
- sparkle "✨ AI" icons, "Ask me anything" hero text, robot or brain illustrations.

Instead, the metaphor is a **financial investigator's desk / case file**. Think of an editorial financial broadsheet crossed with a forensic evidence board:
- Warm paper background (off-white, about #F4F1EA), ink-black text (about #1A1A1A), thin hairline rules, generous margins, a clear typographic hierarchy.
- Typography:
  - a characterful serif for headlines and the answer (e.g. Fraunces, Newsreader or Source Serif);
  - a clean grotesk for UI labels (e.g. IBM Plex Sans or Geist);
  - a monospace for every number, date, fiscal period and citation (e.g. IBM Plex Mono or JetBrains Mono). Numbers are the heroes of this product.
- Evidence states have their own "ink" colours. Colour is never the only signal: each state also has a stamp word and a line style.

  | State | Colour | Line style | Stamp |
  |---|---|---|---|
  | **Supported** | deep green ink | solid underline | SUPPORTED |
  | **Conflicting** | vermilion red | double rule | CONFLICT |
  | **Inferred** (computed from supported facts) | blue pencil | dotted underline | INFERRED |
  | **Missing** | grey hatching, dashed outline | dashed outline | MISSING |
  | **Uncertain / low confidence** | amber | hatched marker | LOW CONFIDENCE |

- Light "Paper" theme by default, plus a dark "Night desk" theme (charcoal paper, cream ink, same state colours adjusted for WCAG AA contrast).
- Small details that make it feel like a real case file:
  - case numbers like "CASE 2026-0412";
  - a document count and snapshot stamp in the header ("Snapshot 2026-12-11 · 131 documents · frozen");
  - citation chips styled like library reference cards;
  - paper-clip / pin icons for evidence.

  Keep these subtle and professional, not cartoonish.

## 2. Signature element: the Fiscal Timeline Ribbon

A thin horizontal ribbon is pinned under the header on every screen. It shows Take-Two's **fiscal quarters**.

- The fiscal year ends **31 March**, so Q1 = Apr–Jun, Q2 = Jul–Sep, Q3 = Oct–Dec, Q4 = Jan–Mar. The ribbon shows FY2025 Q1 to FY2027 Q3, labelled like "Q2 FY27", with the calendar months in small text underneath.
- When a question mentions a period, that quarter lights up.
- Every evidence item drops a small pin onto its quarter. Pins are coloured by source type: filled square = SEC filing, ring = company IR, triangle = news.
- When the system says two statements differ "because of different periods", draw a thin arc between the two quarters on the ribbon.
- A vertical marker shows the snapshot date. Events such as "GTA VI launch, 19 Nov 2026" appear as small flags.

This ribbon is the visual identity of the product. It explains the problem the system solves: near-identical quarterly reports that differ only in period.

## 3. Screens

Use a left rail with 6 sections and simple line icons:
1. Desk
2. Case (answer)
3. Compare strategies
4. Contradictions
5. Intake (upload)
6. Lab & Evaluation

At the top right are the mode switch (**Briefing | Analyst**), the theme toggle and the snapshot stamp.

### 3.1 Desk (home)
- A large serif prompt line, styled like a typed memo line rather than a chat box: "What do you want to investigate?". It has a blinking caret and a mono hint underneath: "e.g. Why did Q2 FY27 net bookings fall, and is the full-year outlook still $8.0–8.2B?"
- Under it, 4 "case starters" styled as index cards, one per query type the system supports:
  - Exact terms ("Item 1A risk factors in the latest 10-K")
  - Semantic ("How does Take-Two explain recurrent consumer spending?")
  - Temporal ("Net Bookings Q2 FY27 vs Q2 FY26")
  - Relationship ("Who leads Rockstar Games and who owns it?")
- On the right, "Recent cases": a list of past questions, each with its verdict stamp and date.
- No marketing hero. This is a work tool.

### 3.2 Case (the answer page): the most important screen

**Briefing mode (CEO):**
- **Headline answer:** 2–3 sentences in large serif. Each sentence is underlined in its verification style (solid green = supported, wavy amber = unsupported, red strike = contradicted).
- **Confidence strip:** a single horizontal bar split into supported / inferred / conflicting / missing proportions, with a plain-language verdict, e.g. "Answer verified: 4 of 4 claims supported by 3 documents".
- **Key figures:** big mono numbers with their period and source underneath. For example:
  - "Net Bookings $1.60B · Q2 FY27 · 8-K EX-99.1, 9 Nov 2026"
  - "GAAP net revenue $1.50B (prior year $1.77B)"
- **The Evidence Ledger:** four stacked sections, **Supported facts**, **Conflicting evidence**, **Inferences**, **Missing information**, plus an **Uncertainty** note. Each row has:
  - a stamp label;
  - the statement;
  - a citation chip (source, date, document type, passage id).

  Clicking a citation opens the source passage in a right-side drawer, with the exact sentence highlighted in yellow marker and the surrounding paragraph greyed out.
- **Abstention state:** when evidence is insufficient, the headline area becomes a calm, honest card: "The desk declines to answer: the evidence does not cover Q3 FY27 yet". It lists what is missing and has two buttons: "Search deeper" (another retrieval round) and "Show what we found". This state must look deliberate and trustworthy, not like an error.

**Analyst mode (examiner)** adds, below the briefing:
- **Investigation trail:** the multi-step decomposition drawn as a horizontal "route map" (like a metro line). Each station is a sub-question (e.g. ① "Q2 FY27 Net Bookings" ② "Q2 FY26 Net Bookings" ③ "compute change"). Each station shows its retrieval strategy, the top passages found and the evidence it extracted. The final station shows the combined answer.
- **Dependency check:** each evidence row in the ledger has a toggle "remove this evidence". Turning it off animates the dependent inference from INFERRED to MISSING. This demonstrates that the answer depends on combining several documents, not one passage.
- **Verification panel:** a table of every answer sentence with columns:
  - Numbers found in evidence ✓/✗
  - Entities found ✓/✗
  - NLI entailment score (0–1, small bar)
  - Final label
  - Cited passage

  Put a note on top: "Verified independently of the language model (rules + NLI cross-encoder)".
- **Router explanation:** a small card, "Why these retrievers?". It lists detected query features (exact term ✓, fiscal period "Q2 FY27" ✓, entity "Rockstar Games" ✓, semantic cue ✗) and the resulting weights as small horizontal bars (BM25 1.5, Dense 1.0, LSA 0.5, Entity graph 1.0), plus "Time filter: Q2 FY27".

### 3.3 Compare strategies
- The same question run through five strategies, shown as five narrow columns: **BM25 (built from scratch)**, **Dense (bge-small)**, **LSA**, **Entity graph**, **Auto (router + rank fusion)**.
- Each column lists the top 10 passages as compact cards (doc type badge, period, first line, score).
- **Bump-chart lines** connect the same passage across columns, so you can see how its rank moves between strategies. Passages marked as relevant evidence have a green pin.
- Per column footer: latency in ms, and whether the right evidence was found in the top 5.
- A strategy selector lets the examiner re-run with any strategy and any depth k (5 / 10 / 20).

### 3.4 Contradictions
- A list of statement pairs about the same topic, each shown as a **split card**: statement A on the left, statement B on the right, each with source, date and publisher.
- Between them is the **Slot Comparison Strip**, five slots in a row: **Period · Source type · Scope (company / game / platform) · Metric · Value**.
  - Matching slots are joined by a straight line.
  - The slot that differs is pulled apart with a gap and highlighted.
- Under the strip is the verdict, in one of 6 labels with a plain-English reason:
  - **Contradiction**
  - **Different period** ("A is Q2 FY27, B is Q2 FY26: both can be true")
  - **Different entity** (company figure vs analyst estimate)
  - **Different scope**
  - **Terminology** ("Net Bookings vs GAAP revenue are different metrics")
  - **Consistent** ("16% is the rounded −15.6%")
- Filters by label, and a counter row: "1 genuine contradiction · 4 explained differences · 3 consistent".

### 3.5 Intake (upload new documents)
- A large drop zone styled as an **in-tray**. It accepts PDF, HTML and TXT, and has a field to paste a URL.
- After dropping, each file moves through a visible **processing conveyor** of 5 stations, each lighting up with a result:
  1. "Read & cleaned"
  2. "Classified: 10-Q / earnings release / news article" (with confidence)
  3. "Duplicate check: 1 near-duplicate found (93% similar to 8-K 2026-11-09)", with a link to compare
  4. "Entities & relations: 12 entities, 4 metric values, 1 role"
  5. "Added to index: no rebuild needed (incremental)"
- Show the metadata the system stored as a small editable card: title, publisher, date, source type, fiscal period.
- A clear banner separates **Live mode** (uploaded documents, for demos) from the **Frozen snapshot** (used for evaluation). Uploaded documents never change evaluation results.

### 3.6 Lab & Evaluation (for the examiner)
- **Configuration panel** (resource-constrained optimisation): controls for
  - chunk size (200 / 400 words);
  - retrieval depth k;
  - embedding model;
  - exact vs approximate (IVF) index;
  - LLM size (gemma3 4B vs 12B);
  - context length.

  Next to each control, show its **measured trade-off** as a tiny chart (quality vs latency vs memory). A badge marks the chosen final configuration, with a one-line justification.
- **Evaluation dashboard:**
  - retrieval metrics (MRR, Hit@k, nDCG) per strategy, with 95% confidence-interval whiskers;
  - answer-quality metrics;
  - verifier precision/recall;
  - contradiction accuracy;
  - runtime per stage on the MacBook Air;
  - an **ablation table** (full system vs minus router, minus time filter, minus verifier).
- **Failure gallery:** cards of questions the system got wrong, each with "what went wrong" and the retrieved vs correct evidence side by side.
- Use calm, editorial charts (thin lines, direct labels, no legends where avoidable, mono numerals). No neon dashboard look.

## 4. Motion (purposeful, restrained, under 400 ms, respects prefers-reduced-motion)
- **Stamp press:** ledger labels (SUPPORTED, CONFLICT, INFERRED, MISSING) press in with a tiny scale-down and ink-spread when the answer arrives.
- **Pin drop:** evidence pins fall onto the fiscal ribbon one by one as retrieval steps finish. Period arcs draw themselves like a pen stroke.
- **Investigation in progress:** while the system works, the route map draws station by station, with the current step's name shown ("Searching filings for Q2 FY26 Net Bookings…"). No generic spinner, no typing dots.
- **Shape morph between states:** the confidence strip morphs smoothly between verdicts. The dependency toggle morphs an INFERRED stamp into a dashed MISSING outline.
- **Slot strip:** in the contradiction view, matching slots click into alignment; the differing slot slides apart with a small elastic gap.
- **Bump chart:** lines re-route smoothly when the strategy or k changes.
- **Number ticker:** key figures count up once on first load. Mono digits roll like a split-flap board, briefly and subtly.
- **Underline draw:** verification underlines draw left-to-right under each answer sentence after the check completes.

## 5. Content to use in the mockups (realistic, from the real corpus)
- Question: "Why did Take-Two's Q2 FY27 net bookings fall, and is the full-year outlook unchanged?"
- Answer facts:
  - Net Bookings $1.60B in Q2 FY27;
  - GAAP net revenue $1.50B vs $1.77B;
  - recurrent consumer spending down 5% on a GAAP-revenue basis;
  - FY27 Net Bookings outlook of $8.0–8.2B reiterated (8-K EX-99.1, 9 Nov 2026).
- An explained difference for the Contradictions screen: one news outlet called $1.60B "revenue" (terminology: it is Net Bookings; GAAP revenue was $1.50B).
- A second one: "recurrent consumer spending down 5%" vs "down 9%" (terminology: GAAP basis vs Net Bookings basis).
- A different-entity example: "32.5M units sold pre-release (Take-Two)" vs "10.31M units (Sensor Tower estimate)".
- Event flag on the ribbon: GTA VI launch, 19 Nov 2026.
- Sources look like: "SEC EDGAR · 10-Q · 2026-11-09", "Take-Two IR · Q2 FY27 Earnings Release", "GamesIndustry.biz · 2026-11-09".

## 6. Practical constraints
- Desktop-first at 1440 px wide. It must also work well on a **13-inch MacBook Air (1470×956)**, which is the demo machine. Tablet width is nice-to-have; no phone layout needed.
- The front-end will talk to a local Python backend (FastAPI) running on a laptop. Design every screen with clear **loading, empty, error and abstention states**.
- Everything runs offline at the demo: no remote images, use system or self-hosted fonts, simple SVG icons (e.g. Lucide).
- Accessibility: WCAG AA contrast in both themes; full keyboard navigation (⌘K opens the question line from anywhere); evidence states always shown by text + line style, never by colour alone; visible focus rings.
- Keep the component set small and consistent (cards, stamps, chips, ribbon, strip, drawer, tables) so it can be implemented by one student.

Deliver the six screens above in Paper theme. Show the Case screen in Briefing mode, Analyst mode, Night-desk theme and the Abstention state. Also include a one-page style sheet (colours, type scale, stamps, chips, ribbon, motion notes).

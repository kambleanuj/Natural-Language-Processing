agent.py changed only by the termination fix (GraphRecursionError) found during the test run; see docs/Agent_results.md.
20261213T1424 warm start: rule fixed before the dev run (accept->finish, abstain->finish, retry->agent). Not tuned afterwards.
20261213T1454 warm-start TEST run. Differs from the dev freeze only by optional on_step/on_stage callbacks (agent.py, gate/graph.py, gate/ask.py) added for the app; unused by agent_eval (callback None -> same invoke path). Agent/graph tests pass incl. replay of 138 stored runs.
20261213T1611 bank oracle-gap check (experiments/agent_bank_check.py, n=160 per LLM, seed 0); bank only, no evaluation questions.
20261213T1613 restart of the bank check: only change = also store the agent's stage-2 draft features (for refitting TriGate later); first 15 rows moved aside and re-run.

- poolrank_writer_20261213.sha256 (2026-12-13): PoolRank picker + writer check on the bank-check sample, frozen before the writer run. agent_bank_check.py changed only in how rows are counted: "answer removed" items are now unanswerable (bug found 2026-12-13; LLM rows unchanged, re-scored with --score-only).
- poolrank_dev_20261213.sha256 (2026-12-13): PoolRank wired into the pipeline (stage 2) and the warm-start agent (retry seeding), frozen before the first dev run. Not tuned after it.
- recency_dev_20261214.sha256 (2026-12-14): "newest source wins" (writer date note + recency RRF, weight 0.25 chosen on dev retrieval sweep 0/0.25/0.5/1), frozen before the dev answer runs. Motivating example "when was gta 6 released" is a demo question, not an evaluation item.
- d_combined_20261214.sha256 (2026-12-14): answer-level take-one-evidence-away experiment (section D), frozen before the first run. Measurement only, nothing tuned on it.
  (+ strict variant added after the first run, hash appended before the strict run)

# Running TTWO Investigator on the MacBook Air (step by step)

Goal of this first laptop session: prove that a fresh copy installs, passes the tests and runs the
app end to end on the demo machine. Timing/memory measurements (section G) are a second session,
after the result files get a machine tag (see Part 2).

Terminal commands are run from the project folder on the laptop unless said otherwise.

## Part 0. On the Mac mini: copy the project (about 4.7 GB)

Copy everything **except** `.venv` (its paths point to the Mac mini; it is rebuilt on the laptop)
and `.pytest_cache`. With an external drive mounted as `/Volumes/USB`:

```bash
rsync -a --exclude .venv --exclude .pytest_cache ~/Documents/Claude/ttwo-investigator /Volumes/USB/
```

What travels: `data/` (616 MB: snapshot, indexes), `models/` (3.3 GB: Hugging Face models,
intent classifier, TriGate, PeriodTwin), code, docs, results, `.env`.
AirDrop of a zipped folder also works.

## Part 1. On the MacBook: install the tools (once)

1. Homebrew: see https://brew.sh (skip if `brew --version` works).
2. Ollama app: https://ollama.com, install, open it once.
3. Copy the folder to e.g. `~/Documents/ttwo-investigator`, then:

```bash
cd ~/Documents/ttwo-investigator
```

```bash
bash scripts/setup_mac.sh
```

This installs `uv` and `tesseract`, builds `.venv` with Python 3.12 and the exact package versions,
skips the Hugging Face models (already copied) and pulls the Ollama models gemma3:12b, 4b and 1b
(about 11 GB download; needs internet). At the end it runs the tests.

**Check:** the last line says `146 passed`. Also check the Ollama digests it prints:
gemma3:12b `b92b218582c5`, gemma3:4b `68ceab7e468a`, gemma3:1b `97558784bdc9`.
If the tests fail, stop and send me the output.

## Part 2. Start the low-memory Ollama (every session)

Terminal 1 (leave it running):

```bash
./scripts/ollama_lowmem.sh
```

Terminal 2 (every new terminal needs this line):

```bash
export TTWO_OLLAMA_URL=http://127.0.0.1:11435
```

## Part 3. Command-line smoke test

```bash
.venv/bin/python -m ttwo.gate.ask "What was Take-Two's goodwill as of March 31, 2025?" --llm gemma3:4b
```

```bash
.venv/bin/python -m ttwo.gate.ask "What was Take-Two's goodwill as of March 31, 2025?" --llm gemma3:12b
```

```bash
.venv/bin/python -m ttwo.agent.ask "Which company owns the studio that develops Borderlands, and who is its CEO?" --llm gemma3:12b
```

**Check:** each prints an answer with citations (or a clear decline), and no error. Note roughly
how many seconds each takes and whether the laptop gets hot or the 12B run feels much slower
than on the mini. Open Activity Monitor → Memory and note "Memory Pressure" (green/yellow/red)
and "Swap Used" during the 12B run.

## Part 4. The app (what the examiner will see)

```bash
.venv/bin/python -m ttwo.app.server
```

Open http://127.0.0.1:8000 in the browser and go through every screen:

| Screen | What to do | Check |
|---|---|---|
| Desk | Ask 2-3 questions: once with the agent, once with the pipeline; once 4B, once 12B | an answer appears |
| Case | Open an answer | citations, the evidence sections (supported / conflicting / inferred / missing), Analyst view shows steps |
| Compare | Run one question | all six strategies listed |
| Contradictions | Check two statements, e.g. "$1.60B revenue" vs "$1.50B GAAP net revenue" | a label with a reason |
| Intake | Upload one new PDF or HTML file (not from the corpus) | it is classified, checked for duplicates, indexed; then a question about it finds it |
| Lab | Open it | result tables load |

Also try it **without internet** (Wi-Fi off) once: the exam room may have bad Wi-Fi. Everything
should still work, because all models are local.

Write down anything that breaks or looks wrong (a screenshot is enough) and send it to me.

## Part 5. Measurements (second session, after the machine tag is added)

The timing scripts (`experiments/g3_exact_vs_ivf.py`, `g4_context_latency.py`,
`g7_llm_size.py`) currently write to fixed file names, so laptop runs would overwrite the
Mac mini numbers. Claude adds a machine tag first so laptop results are saved as separate files.
Conditions for fair laptop numbers: plugged in, all other apps closed, low-memory Ollama
running, one script at a time, room temperature noted. These runs take roughly 1-2 hours in total
(12B is the slowest).

Uploads made during the demo test go to `data/live/`; the frozen evaluation snapshot is never
changed by the app.

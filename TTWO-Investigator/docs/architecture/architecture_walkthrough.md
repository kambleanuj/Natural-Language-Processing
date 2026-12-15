# Architecture diagram: how to read it and explain it

Files: `architecture.pdf` / `architecture.png` / `architecture.svg`, made by `make_architecture.py` (re-run it after any change).
The diagram shows the system as it runs. Development, training and evaluation are not part of it.

## The notation (FMC block diagram)
- **White rectangle** = active component: a program or model that *does* something (classify.py, TriGate, Ollama).
- **Rounded rectangle** = storage: something that *holds* data (raw store, indexes, snapshot, model files).
- **Grey box** = boundary: the machine or a module (local Mac, retrieval engine, web application).
- **Plain arrow** = reads or writes data.
- **Circle with R** = request channel: one component *calls* another and gets an answer back (HTTP, LLM, search call).
FMC rule: storages never talk to each other directly; there is always an active component in between.

## Walkthrough in 2 minutes (left to right)
1. **External sources (top left)**: SEC EDGAR (HTML/iXBRL filings + XBRL JSON), Take-Two IR PDFs, news articles.
2. **Document processing**: collectors -> raw store (never overwritten) -> extract + clean (OCR for scanned pages) -> classify
   (9 document types) -> near-duplicates (MinHash/LSH) -> NER (gazetteer) -> relations -> 200-word chunks -> **document snapshot**.
3. **Indexes**: BM25, dense bge-small vectors, LSA, structured entity/relation index. Built once per snapshot; uploads are added
   in memory.
4. **Adaptive retrieval engine**: the router reads the question's features (exact words, why/how, who/owns, metric, period) and
   sets weights; temporal.py understands fiscal periods; four retrievers search their index; weighted RRF fuses the rankings
   (+ recency when the question names no period). The strategy comparison runs each retriever separately (Compare view).
5. **Investigation, answering, verification**: LangGraph runs either the fixed pipeline or the agent. investigate.py splits
   multi-part questions. The writer (gemma3 via Ollama) answers only from numbered passages with citations. **TriGate** checks
   every claim (numbers, entities, periods, NLI, LLM yes/no, table column, agreement) with a calibrated logistic regression:
   accept, search again, or decline. contradiction.py types conflicts. Everything goes to the case store.
6. **Web application**: FastAPI server + one web page with 6 views. view.py builds the evidence ledger with separate sections.
   live.py handles uploads without rebuilding. lab.py shows stored evaluation results.
7. **Model files and evaluation results (bottom)**: loaded at start / read by the Lab view.

## Likely questions and where the answer is in the diagram
| question | answer (box) |
|---|---|
| Where is the algorithm implemented from scratch? | BM25 inverted index (formula in the box); also LSA and MinHash/LSH |
| How does the system pick a retrieval method? | router.py weights from query features + weighted RRF in "fusion" |
| Why is this more than basic RAG? | router + 4 retrievers, decomposition, TriGate retry/decline, contradiction typing, evidence ledger |
| How is a document added without rebuilding? | Intake -> live.py -> add() into all four indexes, saved in data/live |
| How is self-checking more than asking the LLM? | TriGate: the LLM yes/no is one of many features in a calibrated logistic regression |
| Where does the answer's evidence come from? | case store -> view.py: every claim keeps its [n] citation to a passage |
| How are time questions handled? | temporal.py (fiscal year ends 31 March) + recency fusion + the writer's newest-source rule |
| Which LLM, and why local? | Ollama gemma3 4B / 12B on a 16 GB Mac; no data leaves the machine |
| What does LangGraph do? | only the controller (state graph); the nodes (search, write, check) are our own code |
| Where are the fine-tuned transformers? | trained models are stored in model files; the trained intent, period and scope models are evaluated separately and are not in the default answer path (explain in the report) |

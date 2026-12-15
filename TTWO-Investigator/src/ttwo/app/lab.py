"""Lab screen: measured results, read from the saved result files (experiments/results/*.json).

No number is typed here. Each card names its file and the file's own label ("result" = run once on the test split,
"DRAFT dev only" = development split, "later look" = a repeated look at the test split, disclosed in the docs).
A missing file gives a card that says so instead of a number.
"""
from __future__ import annotations

import json
from pathlib import Path

RES = Path("experiments/results")


def _load(name: str):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def _ci(m: dict) -> str:
    return f"{m['mean']:.3f} [{m['lo']:.2f}, {m['hi']:.2f}]" if isinstance(m, dict) and "lo" in m else (f"{m:.3f}" if isinstance(m, (int, float)) else str(m))


def _card(cid, req, title, file, label, cols, rows, note="", chart=None):
    return {"id": cid, "req": req, "title": title, "file": f"experiments/results/{file}", "label": label,
            "cols": cols, "rows": rows, "note": note, "chart": chart}


def _missing(cid, req, title, file):
    return _card(cid, req, title, file, "missing", [], [], f"{file} not found: run the experiment script first.")


def retrieval() -> dict:
    f = "b_retrieval_test_w200.json"
    d = _load(f)
    if not d:
        return _missing("retrieval", "B", "Retrieval strategies (test)", f)
    rows, chart = [], []
    for s in ("bm25", "dense", "lsa", "structured", "hybrid", "auto"):
        o = d["summary"][s]["overall"]
        rows.append([s, _ci(o["MRR"]), _ci(o["Hit@5"]), _ci(o["nDCG@10"]), _ci(o["EvidenceCoverage@10"]), d["summary"][s]["latency_ms"]["median"]])
        chart.append({"name": s, "mean": o["MRR"]["mean"], "lo": o["MRR"]["lo"], "hi": o["MRR"]["hi"]})
    return _card("retrieval", "B", "Retrieval strategies on the test questions", f, d.get("label", "result"),
                 ["strategy", "MRR [95% CI]", "Hit@5", "nDCG@10", "Evidence cov.@10", "median ms"], rows,
                 f"{d['n_evaluated']} answerable test questions, k = {d['k']}, bootstrap B = {d['bootstrap']['B']}. "
                 "BM25 is written from scratch; auto = router + reciprocal rank fusion.", chart)


def classification() -> dict:
    f = "a_doc_classification_snap_2026-12-11b.json"
    d = _load(f)
    if not d:
        return _missing("classify", "A", "Document classification", f)
    rows = [[m, f"{d['cv'][m]['accuracy']['mean']:.3f}", f"{d['cv'][m]['macro_f1']['mean']:.3f}"] for m in ("majority", "rules", "tfidf_lr")]
    ts = d["time_split"]
    rows.append([f"tfidf_lr, time split ({ts['n_train']} train / {ts['n_test']} test)", f"{ts['tfidf_lr']['accuracy']:.3f}", f"{ts['tfidf_lr']['macro_f1']:.3f}"])
    rows.append([f"rules, time split", f"{ts['rules']['accuracy']:.3f}", f"{ts['rules']['macro_f1']:.3f}"])
    return _card("classify", "A", "Document type classification (9 classes)", f, "result", ["model", "accuracy", "macro-F1"], rows,
                 f"{d['n_docs']} documents, grouped 3-fold cross-validation (copies never split across folds).")


def intent() -> dict:
    f = "c_intent_classification.json"
    d = _load(f)
    if not d:
        return _missing("intent", "C", "Intent classification", f)
    rows = []
    for m, v in d["results"].items():
        t, o = v.get("test", {}), v.get("ood", {})
        g = lambda x, k: (f"{x[k]['mean']:.3f}" if isinstance(x.get(k), dict) else f"{x[k]:.3f}") if k in x else "-"
        rows.append([m, g(t, "macro_f1"), g(o, "macro_f1")])
    return _card("intent", "C", "Query intent classifier (fine-tuned bge-small vs baselines)", f, "result",
                 ["model", "macro-F1 held-out templates", "macro-F1 real questions (OOD)"], rows,
                 f"{d['n_train']} synthetic training questions; the {d['n_ood']} real questions have labels marked: {d['ood_label_status']}.")


def verifier() -> dict:
    f = "f_verifier_test.json"
    d = _load(f)
    if not d:
        return _missing("verifier", "F", "Claim verifier", f)
    rows = []
    for k in ("verifier_all", "nli_only_all", "numbers_only_all", "llm_selfcheck_all"):
        v = d["systems"][k]
        rows.append([k.replace("_all", ""), f"{v['precision_flag']:.3f}", f"{v['recall_flag']:.3f}", f"{v['f1_flag']:.3f}", v["false_alarms_on_correct"]])
    return _card("verifier", "F", "Claim verifier, evaluated on its own", f, d.get("label", "result"),
                 ["system", "precision (flag wrong)", "recall", "F1", "false alarms on correct claims"], rows,
                 f"{d['n']} claims: {d['kinds']['original']} original, the rest with one changed number, period, entity or direction.")


def contradiction() -> dict:
    f = "e_contradiction_blind.json"
    d = _load(f)
    if not d:
        return _missing("contra", "E", "Contradiction typing (blind pairs)", f)
    acc = d["accuracy_6way"]
    rows = [["6-way accuracy", _ci(acc)], ["contradiction precision", f"{d['contradiction']['precision']:.2f} ({d['contradiction']['tp']} TP, {d['contradiction']['fp']} FP)"],
            ["look-alike pairs flagged as contradiction", d["lookalikes_flagged"]], ["pairs", d["n"]]]
    return _card("contra", "E", "Contradiction checker on blind pairs", f, "result", ["metric", "value"], rows,
                 "Weak result, reported as measured: most errors are different-period pairs labelled as different scope. See docs/Final_test_results.md.")


def multistep() -> dict:
    f = "d_multistep_test.json"
    d = _load(f)
    if not d:
        return _missing("multi", "D", "Multi-step retrieval", f)
    s = d["summary"]
    rows = [["one search (single query)", _ci(s["single_cov"]), _ci(s["single_all"])],
            ["decomposition, 10 per step", _ci(s["multi10_cov"]), _ci(s["multi10_all"])],
            ["union of both", _ci(s["union_cov"]), _ci(s["union_all"])]]
    return _card("multi", "D", "Multi-step questions: evidence found", f, d.get("label", "result"),
                 ["retrieval", "evidence coverage", "all evidence found"], rows, f"{s['single_cov']['n']} multi-step test questions.")


def end_to_end() -> list[dict]:
    cards = []
    for tag, name in (("gemma312b", "gemma3 12B"), ("gemma34b", "gemma3 4B")):
        f = f"agent_test_{tag}.json"
        d = _load(f)
        if not d:
            cards.append(_missing(f"e2e_{tag}", "F", f"Answers end to end ({name})", f))
            continue
        rows = []
        for k, v in d["summary"].items():
            rows.append([k, f"{v['number_recall_all']:.3f}", v.get("answerable_shown", "-"), v.get("mean_number_recall_among_shown", "-"),
                         v["correct_declines"], v["median_seconds"]])
        h = _load(f"h_end_to_end_test_{tag}.json")
        if h:
            for k in ("llm_only", "basic_rag"):
                if k in h["summary"]:
                    v = h["summary"][k]
                    rows.append([f"baseline: {k} (first run)", f"{v['number_recall_all']:.3f}", "-", "-", v["correct_declines"], v["median_seconds"]])
        cards.append(_card(f"e2e_{tag}", "F", f"Answers end to end, {name} (50 test questions)", f, d["label"],
                           ["system", "number recall (decline = 0)", "answerable shown", "recall among shown", "unanswerables declined", "median s"], rows,
                           "Automatic proxy: share of the reference answer's numbers found in the shown answer. The agent run is a later look at the test set."))
    return cards


def g_cards() -> list[dict]:
    out = []
    d = _load("g2_depth_chunks_test.json")
    if d:
        rows = [[k.replace("|", " · "), *[f"{v[str(n)]['hit']:.2f} / {v[str(n)]['tokens_median']}" for n in (1, 3, 5, 10, 20)]] for k, v in d.items()]
        out.append(_card("g2", "G", "Retrieval depth k and chunk size: hit rate / median prompt tokens", "g2_depth_chunks_test.json", "result",
                         ["chunks · retriever", "k=1", "k=3", "k=5", "k=10", "k=20"], rows))
    d = _load("g3_exact_vs_ivf.json")
    if d:
        rows = [[f"{int(n):,}", m, f"{v['recall@10']:.3f}", v["ms_per_query"]] for n, c in d["collections"].items() for m, v in c.items()]
        out.append(_card("g3", "G", "Exact vs approximate (IVF) vector search", "g3_exact_vs_ivf.json", "result",
                         ["vectors", "index", "recall@10 vs exact", "ms / query"], rows, f"{d['n_queries']} queries, {d['dims']} dimensions."))
    d = _load("g5_lsa_dims_test.json")
    if d:
        out.append(_card("g5", "G", "LSA dimensions", "g5_lsa_dims_test.json", "result", ["dims", "MRR", "evidence cov.@10", "explained variance", "fit s"],
                         [[k, v["MRR"], v["EvidenceCov@10"], v["explained_variance"], v["fit_s"]] for k, v in d.items()]))
    d = _load("g6_embeddings_test.json")
    if d:
        out.append(_card("g6", "G", "Embedding model", "g6_embeddings_test.json", "result", ["model", "dims", "MB", "query ms", "dense MRR", "auto MRR"],
                         [[k, v["dims"], v["vectors_MB"], v["query_encode_ms_median"], v["dense"]["MRR"], v["auto"]["MRR"]] for k, v in d.items()]))
    d = _load("DRAFT_g7_llm_size.json")
    if d:
        out.append(_card("g7", "G", "LLM size (Mac mini)", "DRAFT_g7_llm_size.json", d.get("label", "DRAFT"), ["model", "memory (ollama ps)", "median s", "tokens/s"],
                         [[k, " ".join(v["ollama_ps"]), v["median_seconds"], v["tokens_per_s_median"]] for k, v in d["models"].items()],
                         "Measured on the Mac mini, not the MacBook Air. The laptop measurements are still to do."))
    d = _load("DRAFT_g4_context_latency.json")
    if d:
        out.append(_card("g4", "G", "Context length vs latency (12B)", "DRAFT_g4_context_latency.json", d.get("label", "DRAFT"),
                         ["chunks | passages", "median s", "prompt tokens", "verifier pass rate"],
                         [[k, v["median_seconds"], v["median_prompt_tokens"], v["verifier_pass_rate_answerable"]] for k, v in d["settings"].items()]))
    d = _load("g1_chunk_index_stats.json")
    if d:
        out.append(_card("g1", "G", "Index size by chunk size", "g1_chunk_index_stats.json", "result", ["chunks", "count", "median tokens", "BM25 MB", "dense MB"],
                         [[k, v["chunks"], v["median_tokens"], v["bm25_index_MB"], v["dense_MB"]] for k, v in d.items()]))
    return out


def trigate_models() -> dict:
    f = "trigate_models_gemma312b.json"
    d = _load(f)
    if not d:
        return _missing("trigate_models", "F", "TriGate classifier comparison", f)
    rows = [[m, f"{v['AUROC stage 1']['mean']:.3f}", f"{v['AUROC stage 2']['mean']:.3f}"] for m, v in d["models"].items()]
    return _card("trigate_models", "F", "Which classifier for TriGate? (12B)", f, d["label"], ["model", "AUROC stage 1", "AUROC stage 2"], rows,
                 f"{d['splits']} random splits of the calibration bank.")


def all_cards() -> list[dict]:
    cards = [classification(), retrieval(), intent(), multistep(), contradiction(), verifier(), trigate_models(), *end_to_end(), *g_cards()]
    for name in ("agent_dev_gemma312b_warm.json", "agent_dev_gemma34b_warm.json", "agent_test_gemma312b_warm.json", "agent_test_gemma34b_warm.json"):
        d = _load(name)
        if d:
            rows = [[k, f"{v['number_recall_all']:.3f}", v.get("answerable_shown"), v["correct_declines"], v["median_seconds"]] for k, v in d["summary"].items()]
            cards.append(_card(name[:-5], "F", f"Agent with warm start ({d['llm']}, {'dev' if '_dev_' in name else 'test'})", name, d["label"],
                               ["system", "number recall (decline = 0)", "answerable shown", "unanswerables declined", "median s"], rows))
    return cards

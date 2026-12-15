"""TriGate step 3: fit, calibrate and evaluate on the calibration bank by replaying the stored drafts.

Protocol: groups (measure / document / company) are split 45% fit, 30% calibration, 25% evaluation, 200 times with
different seeds; every policy is scored on the same evaluation groups. Reported: mean over splits and the 5th-95th
percentile range over splits (NOT independent samples: splits share data). The saved gate uses split seed 0's
procedure refitted on fit+evaluation groups, with thresholds from its untouched calibration groups.
alpha = 0.10 and delta = 0.10 were fixed before any run. Usage: python experiments/trigate_eval.py --llm gemma3:4b
"""
from __future__ import annotations

import argparse
import json
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ttwo.gate.grading import grade
from ttwo.gate.signals import ANSWER_FEATURES, CLAIM_FEATURES, MORE_FEATURES, STAGE2_FEATURES, position_signals
from ttwo.gate.trigate import EXTRA, LR, TriGate, low_threshold, shown_text, stage_row

warnings.filterwarnings("ignore")
D = Path("data/train/trigate")
ALPHA, DELTA = 0.10, 0.10
ALL = ANSWER_FEATURES + MORE_FEATURES + EXTRA          # stage 2 also gets STAGE2_FEATURES (agreement with stage 1)
SELF = ["core_self", "min_self", "ans_self", "suff_self", "core_p", "min_p", "mean_p"]
DROP = {"no table position checks": MORE_FEATURES, "no row check": ["row_known", "row_prec", "row_rec"], "no column check": ["col_ok", "col_bad", "cite_period"], "no stage agreement": STAGE2_FEATURES, "no self-check": SELF, "no fact table": ["fact_agree", "fact_disagree"], "no rules+NLI": ["core_rule_ok", "rule_frac", "core_missing", "core_entail", "core_contra", "core_p", "min_p", "mean_p"],
        "no period/name/metric": ["period_ok", "asked_period", "period_clash", "metric_ok", "name_cover"], "no retrieval": ["top_score", "top_margin", "bm25_top1", "q_cover"]}


def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    if y.all() or not y.any():
        return None
    from scipy.stats import rankdata
    r = rankdata(s)
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def aurc(s, y):
    """Area under risk-coverage: mean error rate among the k most confident answers, over all k (lower = better)."""
    o = np.argsort(-np.asarray(s, float), kind="stable")
    e = 1 - np.asarray(y, float)[o]
    return float(np.mean(np.cumsum(e) / np.arange(1, len(e) + 1)))


def ece(s, y, bins=10):
    s, y = np.asarray(s), np.asarray(y, float)
    b = np.minimum((s * bins).astype(int), bins - 1)
    return float(sum(abs(s[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any()))


def load(llm):
    bank = {i["id"]: i for i in map(json.loads, (D / "bank.jsonl").read_text().splitlines())}
    runs = [json.loads(l) for l in (D / f"runs_bank_{llm.replace(':', '')}.jsonl").read_text().splitlines()]
    claims = [json.loads(l) for l in (D / f"claims_{llm.replace(':', '')}.jsonl").read_text().splitlines()]
    return bank, [r for r in runs if r["id"] in bank], claims


def add_positions(question, stages, chunks):
    """Position clues are computed from the stored drafts (pure text functions, no model)."""
    for k, st in enumerate(stages):
        st["position"] = position_signals(question, st, [chunks[c] for c in st["passages"]], stages[0] if k else None)


def chunk_map():
    return {c["chunk_id"]: c for c in map(json.loads, Path("data/snapshots/snap_2026-12-11b/processed/chunks_w200_o40.jsonl").read_text().splitlines())}


def prepare(bank, runs, claim_lr):
    out = []
    chunks = chunk_map()
    for r in runs:
        it = bank[r["id"]]
        rec = {"id": r["id"], "group": it["group"], "stratum": it["stratum"], "answerable": bool(it.get("gold")) and not it.get("removed"), "st": []}
        add_positions(it["query"], r["stages"], chunks)
        for st in r["stages"]:
            row = stage_row(st, claim_lr)
            txt = shown_text(st, row["_p"])[0] if row else ""
            full = st["answer"] if not st["insufficient"] else ""
            rec["st"].append({"row": row, "ok_full": grade(it, full)["correct"] if full else False, "ok_trim": grade(it, txt)["correct"] if txt else False,
                              "insuff": st["insufficient"], "old": st["old_verdict"] == "pass", "stage": st["stage"], "sec": st["draft_seconds"] + st["check_seconds"], "draft": st["draft_seconds"]})
        out.append(rec)
    return out


def fit_gate(fit, cal, names=ALL, alpha=ALPHA, single=False, trim=True, without=(), retry=True):
    key = "ok_trim" if trim else "ok_full"
    S = {k: [(r["st"][k]["row"], r["st"][k][key]) for r in fit if r["st"][k]["row"]] for k in (0, 1)}
    if single:
        S = {0: S[0] + S[1], 1: S[0] + S[1]}
    nm = {0: names, 1: names if single else names + [x for x in STAGE2_FEATURES if x not in without]}
    m = [LR.fit([a for a, _ in S[k]], [b for _, b in S[k]], nm[k]) for k in (0, 1)]
    def sc(recs, k):
        x = [r for r in recs if r["st"][k]["row"]]
        return x, m[k].predict([r["st"][k]["row"] for r in x])
    f1, sf = sc(fit, 0)
    lo = low_threshold(sf, [r["st"][1][key] for r in f1])
    # One threshold t for both stages, tested on the WHOLE policy (accept at stage 1, else retry, else abstain): the guarantee is
    # about what the user sees, and one test uses all calibration questions (two separate tests would split delta).
    t = policy_threshold(cal, m, lo, alpha, trim, retry)
    return m, t, t, min(lo, t)


def policy_threshold(cal, m, lo, alpha, trim, retry=True):
    from ttwo.gate.trigate import certify
    # precompute both scores, then replay the policy for each threshold
    key = "ok_trim" if trim else "ok_full"
    S = [(float(m[0].predict([r["st"][0]["row"]])[0]) if r["st"][0]["row"] else -1.0, float(m[1].predict([r["st"][1]["row"]])[0]) if r["st"][1]["row"] else -1.0,
          r["st"][0][key], r["st"][1][key]) for r in cal]

    def shown_errors(t):
        n = e = 0
        for a, b, ya, yb in S:
            if a >= t:
                n += 1; e += not ya
            elif retry and (a < 0 or a >= min(lo, t)) and b >= t:
                n += 1; e += not yb
        return n, e
    return certify(shown_errors, alpha, DELTA)


def apply_gate(recs, g, retry=True, trim=True):
    m, hi1, hi2, lo = g
    key = "ok_trim" if trim else "ok_full"
    out = []
    for r in recs:
        a, b = r["st"]
        s = float(m[0].predict([a["row"]])[0]) if a["row"] else 0.0
        if a["row"] and s >= hi1:
            out.append((True, a[key], 1, s)); continue
        if retry and (not a["row"] or s >= lo):
            s = float(m[1].predict([b["row"]])[0]) if b["row"] else 0.0
            out.append((bool(b["row"]) and s >= hi2, b[key], 2, s)); continue
        out.append((False, False, 1, s))
    return out


def rule_policy(recs, f, retry=True):
    out = []
    for r in recs:
        a, b = r["st"]
        if a["row"] is not None and not a["insuff"] and f(a) or (f is OLD and a["old"]):
            out.append((True, a["ok_full"], 1, 1.0))
        elif retry:
            out.append((bool((b["row"] is not None and f(b))), b["ok_full"], 2, 1.0))
        else:
            out.append((False, False, 1, 0.0))
    return out


OLD = lambda s: s["old"]                                                      # noqa: E731
RULE = lambda s: s["row"]["rule_frac"] == 1                                    # noqa: E731
SELFC = lambda s: s["row"]["min_self"] > 0                                     # noqa: E731
ANSSELF = lambda s: s["row"]["ans_self"] > 0                                   # noqa: E731
NLI = lambda s: s["row"]["core_entail"] >= 0.5                                 # noqa: E731
RULES = {"answer everything (no gate)": (lambda s: True, False), "old verifier": (OLD, True), "old verifier + short-answer fix": (RULE, True), "NLI only": (NLI, True),
         "LLM self-check only": (SELFC, True), "rules AND self-check": (lambda s: RULE(s) and SELFC(s), True), "rules OR self-check": (lambda s: RULE(s) or SELFC(s), True),
         "answer-level self-check": (ANSSELF, True), "all three agree": (lambda s: RULE(s) and SELFC(s) and ANSSELF(s), True)}


def metrics(recs, dec):
    shown = [d[0] for d in dec]
    ok = [d[0] and d[1] for d in dec]
    A = [i for i, r in enumerate(recs) if r["answerable"]]
    U = [i for i, r in enumerate(recs) if not r["answerable"]]
    n = sum(shown)
    return {"shown": n / len(recs), "error_shown": (n - sum(ok)) / n if n else np.nan, "correct_answerable": sum(ok[i] for i in A) / len(A),
            "wrong_answerable": sum(shown[i] and not ok[i] for i in A) / len(A), "unans_declined": sum(not shown[i] for i in U) / len(U), "retry": sum(d[2] == 2 for d in dec) / len(dec)}


def split(recs, seed):
    by = defaultdict(list)
    for r in recs:
        by[r["group"]].append(r)
    # balance the strata: shuffle groups inside each stratum family, then deal them out by cumulative size
    fam = defaultdict(list)
    for g, v in by.items():
        fam[v[0]["stratum"] if v[0]["stratum"] != "un_removed" else ("xbrl" if g.startswith("xbrl") else "qa")].append(g)
    rng, out = np.random.default_rng(seed), ([], [], [])
    for f in sorted(fam):
        gs = sorted(fam[f]); rng.shuffle(gs)
        tot, c = sum(len(by[g]) for g in gs), 0
        for g in gs:
            k = 0 if c < 0.45 * tot else 1 if c < 0.75 * tot else 2
            out[k].extend(by[g]); c += len(by[g])
    return out


def agg(v):
    v = np.array([x for x in v if x is not None and not np.isnan(x)])
    return {"mean": round(float(v.mean()), 3), "p5": round(float(np.percentile(v, 5)), 3), "p95": round(float(np.percentile(v, 95)), 3)} if len(v) else None


def claim_eval(claims):
    """5-fold by document: claim scorer vs each single checker."""
    docs = sorted({c["doc"] for c in claims}); np.random.default_rng(0).shuffle(docs)
    fold = {d: i % 5 for i, d in enumerate(docs)}
    p = np.zeros(len(claims))
    for k in range(5):
        tr, te = [c for c in claims if fold[c["doc"]] != k], [i for i, c in enumerate(claims) if fold[c["doc"]] == k]
        p[te] = LR.fit(tr, [c["y"] for c in tr], CLAIM_FEATURES).predict([claims[i] for i in te])
    y = np.array([c["y"] for c in claims], bool)
    sysm = {"old verifier": [c["old_label"].startswith("supported") for c in claims], "NLI only": [c["entail"] > .5 for c in claims], "LLM self-check": [c["self_yes"] > 0 for c in claims],
            "claim scorer (TriGate)": list(p >= .5)}
    res = {"n": len(claims), "kinds": dict(Counter(c["kind"] for c in claims)), "auroc": {"claim scorer": auroc(p, y), "self-check": auroc([c["self_yes"] for c in claims], y), "NLI": auroc([c["entail"] for c in claims], y)}}
    for n, s in sysm.items():
        s = np.array(s, bool)
        res[n] = {"errors_caught": round(float((~s[~y]).mean()), 3), "false_alarms": round(float((~s[y]).mean()), 3), "accuracy": round(float((s == y).mean()), 3),
                  "caught_by_kind": {k: f"{sum(not a for a, c in zip(s, claims) if c['kind'] == k)}/{sum(c['kind'] == k for c in claims)}" for k in sorted({c["kind"] for c in claims})}}
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True); ap.add_argument("--splits", type=int, default=200)
    a = ap.parse_args()
    bank, runs, claims = load(a.llm)
    clr = LR.fit(claims, [c["y"] for c in claims], CLAIM_FEATURES)
    recs = prepare(bank, runs, clr)
    R, Q = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    viol, ths = Counter(), []
    for seed in range(a.splits):
        fit, cal, ev = split(recs, seed)
        for n, (f, retry) in RULES.items():
            for k, v in metrics(ev, rule_policy(ev, f, retry)).items():
                R[n][k].append(v)
        G = {"TriGate": (fit_gate(fit, cal), {}), "TriGate, fixed 0.5 threshold": None, "TriGate, no retry": None,
             "TriGate, one scorer for both stages": (fit_gate(fit, cal, single=True), {}), "TriGate, no back-off": (fit_gate(fit, cal, trim=False), {"trim": False})}
        g = G["TriGate"][0]; ths.append((g[1], g[2], g[3]))
        G["TriGate, fixed 0.5 threshold"] = ((g[0], .5, .5, g[3]), {}); G["TriGate, no retry"] = (fit_gate(fit, cal, retry=False), {"retry": False})
        for n, dr in DROP.items():
            G["TriGate, " + n] = (fit_gate(fit, cal, [x for x in ALL if x not in dr], without=dr), {})
        for al in (0.05, 0.15, 0.2, 0.25, 0.3):
            G[f"TriGate, alpha {al}"] = (fit_gate(fit, cal, alpha=al), {})
        for n, (gg, kw) in G.items():
            m = metrics(ev, apply_gate(ev, gg, **kw))
            for k, v in m.items():
                R[n][k].append(v)
            if not np.isnan(m["error_shown"]):
                viol[n, "n"] += 1; viol[n, "over"] += m["error_shown"] > (float(n.split()[-1]) if "alpha" in n else ALPHA)
        x = [r for r in ev if r["st"][0]["row"]]; y = [r["st"][0]["ok_trim"] for r in x]
        s = g[0][0].predict([r["st"][0]["row"] for r in x])
        for n, v in {"TriGate score": s, "claim self-check": [r["st"][0]["row"]["min_self"] for r in x], "answer self-check": [r["st"][0]["row"]["ans_self"] for r in x],
                     "rules": [r["st"][0]["row"]["rule_frac"] for r in x], "NLI": [r["st"][0]["row"]["core_entail"] for r in x], "retrieval score": [r["st"][0]["row"]["top_score"] for r in x]}.items():
            Q["AUROC " + n].append(auroc(v, y)); Q["AURC " + n].append(aurc(v, y))
        Q["ECE TriGate score"].append(ece(s, y))
    base = {"stage1_correct_answerable": np.mean([r["st"][0]["ok_full"] for r in recs if r["answerable"]]), "stage2_correct_answerable": np.mean([r["st"][1]["ok_full"] for r in recs if r["answerable"]]),
            "either_stage": np.mean([r["st"][0]["ok_full"] or r["st"][1]["ok_full"] for r in recs if r["answerable"]]), "stage1_insufficient_answerable": np.mean([r["st"][0]["insuff"] for r in recs if r["answerable"]]),
            "unanswerable_model_declines_s1": np.mean([r["st"][0]["insuff"] for r in recs if not r["answerable"]])}
    strat = {s: {"n": sum(r["stratum"] == s for r in recs), "stage1_ok": round(float(np.mean([r["st"][0]["ok_full"] for r in recs if r["stratum"] == s])), 3)} for s in sorted({r["stratum"] for r in recs})}
    # final gate: calibration groups of split 0 stay untouched by the fit
    fit, cal, ev = split(recs, 0)
    m, hi1, hi2, lo = fit_gate(fit + ev, cal)
    gate = TriGate(clr, m[0], m[1], hi1, hi2, lo, {"llm": runs[0]["llm"], "alpha": ALPHA, "delta": DELTA, "n_fit": len(fit + ev), "n_cal": len(cal)})
    tag = a.llm.replace(":", "")
    Path("models/trigate").mkdir(parents=True, exist_ok=True)
    gate.save(Path(f"models/trigate/gate_{tag}.json"))
    out = {"label": "calibration bank (automatic labels), NOT the test set", "llm": runs[0]["llm"], "n": len(recs), "strata": strat, "drafts": {k: round(float(v), 3) for k, v in base.items()}, "alpha": ALPHA, "delta": DELTA,
           "splits": a.splits, "policies": {n: {k: agg(v) for k, v in d.items()} for n, d in R.items()}, "share_of_splits_over_alpha": {n: round(viol[n, "over"] / viol[n, "n"], 3) for (n, k) in list(viol) if k == "n"},
           "splits_answering_nothing": {n: a.splits - viol[n, "n"] for (n, k) in list(viol) if k == "n"}, "ranking": {k: agg(v) for k, v in Q.items()}, "claims": claim_eval(claims),
           "final_gate": {"hi1": hi1, "hi2": hi2, "lo": lo, "weights_stage1": dict(sorted(zip(ALL, np.round(m[0].w, 2).tolist()), key=lambda x: -abs(x[1])))},
           "seconds": {"draft_median": float(np.median([s["draft"] for r in recs for s in r["st"]])), "check_median": float(np.median([s["sec"] - s["draft"] for r in recs for s in r["st"]]))}}
    Path(f"experiments/results/trigate_bank_{tag}.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("n", "strata", "drafts", "final_gate", "seconds")}, default=float))
    for n, d in out["policies"].items():
        print(f"{n:38s} shown {d['shown']['mean']:.2f} err {d['error_shown']['mean'] if d['error_shown'] else None} [{d['error_shown'] and d['error_shown']['p5']},{d['error_shown'] and d['error_shown']['p95']}]"
              f" correct {d['correct_answerable']['mean']:.2f} unans-declined {d['unans_declined']['mean']:.2f} retry {d['retry']['mean']:.2f} over-alpha {out['share_of_splits_over_alpha'].get(n)} empty {out['splits_answering_nothing'].get(n)}")
    print({k: v["mean"] for k, v in out["ranking"].items()})
    print(json.dumps(out["claims"], indent=0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

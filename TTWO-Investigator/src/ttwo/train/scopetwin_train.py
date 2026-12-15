"""ScopeTwin-NLI: fine-tune the NLI cross-encoder to say WHY two financial statements differ.

Model: cross-encoder/nli-deberta-v3-xsmall (the checkpoint the system already uses), full
fine-tuning (22M backbone parameters; small enough for the Mac mini). Its 3-way NLI head is
replaced by a 7-way head initialised from the old rows (consistent <- entailment,
contradiction <- contradiction, the five "explained difference" labels and unrelated <- neutral),
so training starts from the NLI model's knowledge instead of from random.

Input (optional parts switched by flags, used for the ablations):
  [P=Q2 FY2027][S=company][M=net_bookings][B=-][K=report] statement A  [SEP]  [P=...] statement B
  slot tags = output of the symbolic fact extractor (`build_fact`), canonical numbers
  ("$1.35 billion" -> "1,350.0 million USD") so the same value always looks the same.

Loss  L = CE with label smoothing (eps)                                     calibration out of domain
        + alpha * mean max(0, m - (z_cons(x) - z_cons(x~)))                   counterfactual twins: x = anchor vs
                                                                            value-preserving rewrite, x~ = anchor vs
                                                                            an edited copy; "consistent" must drop
                                                                            by margin m once a slot is changed
        + beta * mean max(0, p_contra(x~_period) - p_contra(x))               a period swap must not raise
                                                                            "contradiction"
(MNLI replay from the design is NOT used: it would need a new download; forgetting is not measured.)

Evaluation: held-out fiscal quarter Q3 FY2025 (synthetic pairs, never trained on) and the 21 DRAFT
hand-built pairs (`eval/drafts/claim_pairs_draft.jsonl`, dev only). Baselines in the same run: the
rule-based checker (`ttwo.evidence.contradiction.compare`), zero-shot NLI, and two hybrids
(rules first with the model as fallback; model with a symbolic gate).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

from ttwo.evidence.claims import Fact
from ttwo.evidence.contradiction import compare
from ttwo.ingest import entities as E
from ttwo.train.scopetwin_data import LABELS, OUT as DATA

LOOKALIKE = {"different_period", "different_entity", "different_scope", "terminology"}


# ----------------------------------------------------------------------------- input encoding
def tags(f: dict) -> str:
    short = lambda s: (s or "-").split(":")[-1]
    return (f"[P={' '.join(f['period']) or '?'}][S={f['scope']}:{short(f['subject'])}][M={short(f['metric'])}]"
            f"[B={f['basis'] or '-'}][K={f['source_kind']}]")


def canonical(text: str) -> str:
    out, last = [], 0
    for v in E.find_values(text):
        if v.type == "MONEY" and v.entity_id.startswith("USD "):
            x = float(v.entity_id.split()[1])
            rep = f"{x / 1e6:,.1f} million USD" if abs(x) >= 1e5 else f"{x:,.2f} USD"
        elif v.type == "PERCENT":
            rep = v.entity_id.split()[1] + "%"
        else:
            continue
        out += [text[last:v.start], rep]
        last = v.end
    return "".join(out) + text[last:]


def encode_side(s: dict, a) -> str:
    t = canonical(s["text"]) if a.canon else s["text"]
    return (tags(s["fact"]) + " " + t) if a.tags else t


def to_fact(d: dict) -> Fact:
    d = dict(d)
    d["period"] = set(d["period"])
    d["values"] = [tuple(v) for v in d["values"]]
    d["change"] = tuple(d["change"]) if d["change"] else None
    return Fact(**d)


# ----------------------------------------------------------------------------- metrics
def score(gold: list[str], pred: list[str]) -> dict:
    labs = sorted(set(gold) | set(pred))
    f1 = {}
    for l in labs:
        tp = sum(g == l and p == l for g, p in zip(gold, pred))
        fp = sum(g != l and p == l for g, p in zip(gold, pred))
        fn = sum(g == l and p != l for g, p in zip(gold, pred))
        pr, rc = (tp / (tp + fp) if tp + fp else 0.0), (tp / (tp + fn) if tp + fn else 0.0)
        f1[l] = round(2 * pr * rc / (pr + rc), 3) if pr + rc else 0.0
    gl = sorted(set(gold))
    look = [p for g, p in zip(gold, pred) if g in LOOKALIKE]
    c = "contradiction"
    tp = sum(g == c and p == c for g, p in zip(gold, pred)); fp = sum(g != c and p == c for g, p in zip(gold, pred))
    fn = sum(g == c and p != c for g, p in zip(gold, pred))
    return {"n": len(gold), "accuracy": round(float(np.mean([g == p for g, p in zip(gold, pred)])), 3),
            "macro_f1": round(float(np.mean([f1[l] for l in gl])), 3), "f1": f1,
            "contradiction_P": round(tp / (tp + fp), 3) if tp + fp else None,
            "contradiction_R": round(tp / (tp + fn), 3) if tp + fn else None,
            "lookalike_called_contradiction": round(sum(p == c for p in look) / len(look), 3) if look else None,
            "confusion": {f"{g}->{p}": n for (g, p), n in Counter(zip(gold, pred)).items()}}


def combine(rule: list[str], model: list[str], how: str) -> list[str]:
    if how == "rules_then_model":       # rules decide; the model only answers what rules cannot
        return [m if r in ("insufficient", "unrelated") else r for r, m in zip(rule, model)]
    if how == "model_with_gate":        # model decides; rules override only after a numeric comparison
        return [r if r in ("contradiction", "consistent") else m for r, m in zip(rule, model)]
    raise ValueError(how)


# ----------------------------------------------------------------------------- draft pairs (dev)
def draft_pairs() -> list[dict]:
    """The 21 hand-built DRAFT pairs, rebuilt exactly like experiments/e_contradiction.py."""
    from ttwo.evidence.claims import build_fact
    docs = {json.loads(l)["doc_id"]: json.loads(l) for l in Path("data/snapshots/snap_2026-12-11b/processed/docs.jsonl").read_text().splitlines()}
    qs = {json.loads(l)["id"]: json.loads(l) for l in Path("eval/drafts/queries_draft.jsonl").read_text().splitlines()}
    pairs = [json.loads(l) for l in Path("eval/drafts/claim_pairs_draft.jsonl").read_text().splitlines()]
    matcher = E.GazetteerMatcher(E.load_gazetteer())
    meta = lambda d: {"published": d["published"], "publisher": d["publisher"], "source_family": d["norm"]["source_family"],
                      "reported_period": d["norm"].get("reported_period")}
    win = lambda t, sp: t[max(0, sp[0] - 300):sp[1] + 300]
    cnt, out = Counter(), []
    for p in pairs:
        q = qs[p["query_id"]]
        cnt[p["query_id"]] += 1
        sides = []
        for e in (q["evidence"][0], q["evidence"][cnt[p["query_id"]]]):
            d = docs[e["doc_id"]]
            quote = " ".join(e["quote"].split())
            sides.append({"text": quote, "fact": build_fact(quote, win(d["text"], e["span"]), meta(d), matcher).as_dict()})
        out.append({"pair_id": p["pair_id"], "label": p["label6"], "a": sides[0], "b": sides[1]})
    return out


def blind_pairs() -> list[dict]:
    """The 60 blind pairs (labels drafted by a separate AI instance, reviewed by Anuj), rebuilt exactly
    like experiments/e_contradiction_blind.py. Empty list while any label is missing."""
    import csv
    from ttwo.evidence.claims import build_fact
    path = Path("eval/blind/claim_pairs_blind.csv")
    rows = list(csv.DictReader(open(path, encoding="utf-8"))) if path.exists() else []
    if not rows or any(not r["label"].strip() for r in rows):
        return []
    meta = {json.loads(l)["pair_id"]: json.loads(l) for l in open("eval/blind/claim_pairs_blind_meta.jsonl")}
    docs = {json.loads(l)["doc_id"]: json.loads(l) for l in Path("data/snapshots/snap_2026-12-11b/processed/docs.jsonl").read_text().splitlines()}
    matcher = E.GazetteerMatcher(E.load_gazetteer())
    md = lambda d: {"published": d["published"], "publisher": d["publisher"], "source_family": d["norm"]["source_family"],
                    "reported_period": d["norm"].get("reported_period")}
    out = []
    for r in rows:
        sides = []
        for s in ("a", "b"):
            m = meta[r["pair_id"]][s]
            d = docs[m["doc_id"]]
            s0, s1 = m["sentence"]
            text = " ".join(d["text"][s0:s1].split())
            sides.append({"text": text, "fact": build_fact(d["text"][s0:s1], d["text"][max(0, s0 - 300):s1 + 300], md(d), matcher).as_dict()})
        out.append({"pair_id": r["pair_id"], "label": r["label"].strip(), "a": sides[0], "b": sides[1]})
    return out


# ----------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tags", action=argparse.BooleanOptionalAction, default=True, help="slot tags from the fact extractor")
    ap.add_argument("--canon", action=argparse.BooleanOptionalAction, default=True, help="canonical number format")
    ap.add_argument("--natural", action=argparse.BooleanOptionalAction, default=True, help="use natural (real-real) pairs")
    ap.add_argument("--alpha", type=float, default=0.5, help="counterfactual margin loss weight (0 = off)")
    ap.add_argument("--beta", type=float, default=0.2, help="period-swap must-not-raise-contradiction weight")
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--smooth", type=float, default=0.1, help="label smoothing")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--groups-per-batch", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--zero-shot", action="store_true", help="evaluate the untrained 3-way NLI model (baseline)")
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args(argv)

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from ttwo.nlu.nli import NLI_DIR
    from ttwo.retrieval.dense import pick_device
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = pick_device()
    tok = AutoTokenizer.from_pretrained(str(NLI_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(NLI_DIR))
    nli_labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]

    load = lambda n: [json.loads(l) for l in (DATA / f"{n}.jsonl").read_text().splitlines() if l.strip()]
    train, heldout, draft, blind = load("train"), load("heldout"), draft_pairs(), blind_pairs()
    if not a.natural:
        train = [r for r in train if r["kind"] != "natural"]

    def rule_preds(rows):
        return [compare(to_fact(r["a"]["fact"]), to_fact(r["b"]["fact"]))["label"] for r in rows]

    def probs(rows, bs=32) -> np.ndarray:
        """Symmetric: average of P(label | A,B) and P(label | B,A)."""
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(rows), bs):
                ch = rows[i:i + bs]
                A, B = [encode_side(r["a"], a) for r in ch], [encode_side(r["b"], a) for r in ch]
                p = 0
                for x, y in ((A, B), (B, A)):
                    enc = tok(x, y, padding=True, truncation=True, max_length=a.max_len, return_tensors="pt").to(device)
                    p = p + torch.softmax(model(**enc).logits.float(), -1) / 2
                out.append(p.cpu().numpy())
        return np.vstack(out)

    def evaluate(labels):
        res = {}
        for name, rows in (("heldout", heldout), ("draft21", draft), ("blind60", blind)):
            if not rows:
                continue
            gold = [r["label"] for r in rows]
            rp = rule_preds(rows)
            rp_u = ["unrelated" if x == "insufficient" else x for x in rp]
            mp = [labels[i] for i in probs(rows).argmax(1)]
            if a.zero_shot:     # 3-way NLI mapped onto our labels
                mp = [{"entailment": "consistent", "contradiction": "contradiction"}.get(x, "unrelated") for x in mp]
            res[name] = {"rules": score(gold, rp_u), "model": score(gold, mp),
                         "rules_then_model": score(gold, combine(rp_u, mp, "rules_then_model")),
                         "model_with_gate": score(gold, combine(rp_u, mp, "model_with_gate")),
                         "rows": [{"gold": g, "rule": r, "model": m} for g, r, m in zip(gold, rp_u, mp)] if name != "heldout" else None}
        return res

    result = {"tag": a.tag, "config": vars(a), "device": device, "n_train": len(train), "n_heldout": len(heldout),
              "data_stats": json.loads((DATA / "stats.json").read_text())}
    Path("experiments/results").mkdir(exist_ok=True)
    if a.zero_shot:
        model.to(device)
        result["eval"] = evaluate(nli_labels)
        Path(f"experiments/results/scopetwin_{a.tag}.json").write_text(json.dumps(result, indent=1))
        show(result)
        return 0

    # ---- 7-way head initialised from the NLI head
    old = model.classifier
    new = torch.nn.Linear(old.in_features, len(LABELS))
    src = {"consistent": "entailment", "contradiction": "contradiction"}
    with torch.no_grad():
        for i, l in enumerate(LABELS):
            j = nli_labels.index(src.get(l, "neutral"))
            new.weight[i] = old.weight[j] + 0.01 * torch.randn_like(old.weight[j])
            new.bias[i] = old.bias[j]
    model.classifier = new
    model.num_labels = model.config.num_labels = len(LABELS)
    model.config.id2label = dict(enumerate(LABELS)); model.config.label2id = {l: i for i, l in enumerate(LABELS)}
    model.to(device)
    L = {l: i for i, l in enumerate(LABELS)}

    groups: dict[str, list[dict]] = {}
    for r in train:
        groups.setdefault(r["group"], []).append(r)
    gkeys = list(groups)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(gkeys) + a.groups_per_batch - 1) // a.groups_per_batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / (0.06 * steps)) * max(0.0, (steps - s) / steps))
    log, t0, step = [], time.time(), 0
    for ep in range(a.epochs):
        random.shuffle(gkeys)
        model.train()
        tot = Counter()
        for gi in range(0, len(gkeys), a.groups_per_batch):
            batch = [r for g in gkeys[gi:gi + a.groups_per_batch] for r in groups[g]]
            # random direction per pair (the task is symmetric)
            A, B = zip(*[(encode_side(r["a"], a), encode_side(r["b"], a)) if random.random() < 0.5 else
                         (encode_side(r["b"], a), encode_side(r["a"], a)) for r in batch])
            enc = tok(list(A), list(B), padding=True, truncation=True, max_length=a.max_len, return_tensors="pt").to(device)
            z = model(**enc).logits.float()
            y = torch.tensor([L[r["label"]] for r in batch], device=device)
            loss = F.cross_entropy(z, y, label_smoothing=a.smooth)
            tot["ce"] += loss.item()
            # counterfactual-consistency terms, inside each edited group
            marg, per = [], []
            for g in {r["group"] for r in batch}:
                idx = [i for i, r in enumerate(batch) if r["group"] == g and r["kind"] in ("edit", "claim")]
                cons = [i for i in idx if batch[i]["label"] == "consistent"]
                if not cons:
                    continue
                c = cons[0]
                for i in idx:
                    if batch[i]["label"] not in ("consistent", "unrelated"):
                        marg.append(F.relu(a.margin - (z[c, L["consistent"]] - z[i, L["consistent"]])))
                    if batch[i]["label"] == "different_period":
                        p = torch.softmax(z, -1)
                        per.append(F.relu(p[i, L["contradiction"]] - p[c, L["contradiction"]]))
            if a.alpha and marg:
                lm = torch.stack(marg).mean(); loss = loss + a.alpha * lm; tot["margin"] += lm.item()
            if a.beta and per:
                lp = torch.stack(per).mean(); loss = loss + a.beta * lp; tot["period"] += lp.item()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            tot["n"] += 1
            # MPS keeps a cache block for every new padded shape; free it so memory does not
            # grow past the 16 GB machine (does not change the maths, only memory use)
            if str(device).startswith("mps") and step % 25 == 0:
                torch.mps.empty_cache()
        hp = probs(heldout).argmax(1)
        acc = float(np.mean([LABELS[i] == r["label"] for i, r in zip(hp, heldout)]))
        entry = {"epoch": ep + 1, **{k: round(v / tot["n"], 4) for k, v in tot.items() if k != "n"},
                 "heldout_acc": round(acc, 3), "sec": round(time.time() - t0)}
        log.append(entry); print(entry, flush=True)
    result["log"] = log
    result["train_seconds"] = round(time.time() - t0, 1)
    result["eval"] = evaluate(LABELS)
    if a.save:
        out = Path("models") / f"scopetwin_{a.tag}"
        model.save_pretrained(out); tok.save_pretrained(out)
        (out / "scopetwin_config.json").write_text(json.dumps({"tag": a.tag, "labels": LABELS, "config": vars(a)}, indent=1))
        result["saved_to"] = str(out)
    Path(f"experiments/results/scopetwin_{a.tag}.json").write_text(json.dumps(result, indent=1))
    show(result)
    return 0


def show(result: dict) -> None:
    for split, d in result["eval"].items():
        for k, s in d.items():
            if isinstance(s, dict) and "accuracy" in s:
                print(f"{split:8s} {k:17s} acc {s['accuracy']:.3f} macroF1 {s['macro_f1']:.3f} "
                      f"contraP {s['contradiction_P']} R {s['contradiction_R']} lookalike->contra {s['lookalike_called_contradiction']}")


if __name__ == "__main__":
    import sys
    sys.exit(main())

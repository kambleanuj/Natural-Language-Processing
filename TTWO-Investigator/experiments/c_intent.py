"""Section C: query-intent classification - fine-tuned transformer vs baselines.

Data: silver template questions (src/ttwo/nlu/intent_data.py), split BY TEMPLATE (5 of 20
templates per intent held out), plus an out-of-distribution test on the real evaluation
questions (labels = their drafted types; DRAFT until Anuj checks them; never used for training).
Models: majority, keyword rules, TF-IDF (word 1-2 + char 3-5 grams) + logistic regression,
bge-small-en-v1.5 fine-tuned with a linear classification head (all layers trained).
Seeds 0,1,2; learning curve at 10/25/50/100% of the training set. Hyperparameters are fixed in
CONFIG before the run (no tuning on the test sets).
"""
from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline, make_union

from ttwo.nlu.intent_data import EVAL_TYPE_TO_INTENT, INTENTS, generate, leakage_filter, rule_intent
from ttwo.retrieval.dense import MODEL_DIR, MODEL_REVISION, pick_device

CONFIG = {"n_per_intent": 250, "data_seed": 0, "heldout_templates_per_intent": 5, "split_seed": 1,
          "leakage_threshold": 0.6, "seeds": [0, 1, 2], "fractions": [0.1, 0.25, 0.5, 1.0],
          "ft": {"base": f"BAAI/bge-small-en-v1.5@{MODEL_REVISION}", "lr": 5e-5, "epochs": 4, "batch_size": 32,
                 "max_len": 48, "warmup_frac": 0.1, "weight_decay": 0.01},
          "lr_baseline": {"C": 10.0, "max_iter": 3000}}
L2I = {l: i for i, l in enumerate(INTENTS)}


def scores(y, p):
    return {"macro_f1": round(f1_score(y, p, average="macro", labels=INTENTS, zero_division=0), 4),
            "accuracy": round(accuracy_score(y, p), 4)}


def tfidf_lr():
    feats = make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                       TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True))
    return make_pipeline(feats, LogisticRegression(C=CONFIG["lr_baseline"]["C"], max_iter=CONFIG["lr_baseline"]["max_iter"]))


def finetune(train_x, train_y, seed, device):
    """Plain PyTorch loop so every step is visible: tokenise -> encoder -> [CLS] -> linear layer ->
    softmax cross-entropy; AdamW with linear warm-up and decay."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    c = CONFIG["ft"]
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR), num_labels=len(INTENTS)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    steps = c["epochs"] * ((len(train_x) + c["batch_size"] - 1) // c["batch_size"])
    sched = get_linear_schedule_with_warmup(opt, int(c["warmup_frac"] * steps), steps)
    y = torch.tensor([L2I[l] for l in train_y])
    model.train()
    g = torch.Generator().manual_seed(seed)
    for _ in range(c["epochs"]):
        order = torch.randperm(len(train_x), generator=g)
        for i in range(0, len(order), c["batch_size"]):
            idx = order[i:i + c["batch_size"]]
            enc = tok([train_x[j] for j in idx], padding=True, truncation=True, max_length=c["max_len"], return_tensors="pt").to(device)
            loss = model(**enc, labels=y[idx].to(device)).loss
            loss.backward()
            opt.step(); sched.step(); opt.zero_grad()
    model.eval()
    return tok, model


@torch.no_grad()
def predict(tok, model, xs, device):
    out = []
    for i in range(0, len(xs), 64):
        enc = tok(xs[i:i + 64], padding=True, truncation=True, max_length=CONFIG["ft"]["max_len"], return_tensors="pt").to(device)
        out += model(**enc).logits.argmax(-1).tolist()
    return [INTENTS[i] for i in out]


def main() -> int:
    t_start = time.time()
    device = pick_device()
    data = generate(CONFIG["n_per_intent"], CONFIG["data_seed"])
    evq = [json.loads(l) for l in Path("eval/drafts/queries_draft.jsonl").read_text().splitlines()]
    data, dropped = leakage_filter(data, [q["query"] for q in evq], CONFIG["leakage_threshold"])
    rng = random.Random(CONFIG["split_seed"])
    held = set()
    for intent in INTENTS:
        ts = sorted({r["template"] for r in data if r["label"] == intent})
        held |= set(rng.sample(ts, CONFIG["heldout_templates_per_intent"]))
    train = [r for r in data if r["template"] not in held]
    test = [r for r in data if r["template"] in held]
    ood = [q for q in evq if q["type"] in EVAL_TYPE_TO_INTENT]
    ood_x, ood_y = [q["query"] for q in ood], [EVAL_TYPE_TO_INTENT[q["type"]] for q in ood]
    te_x, te_y = [r["text"] for r in test], [r["label"] for r in test]
    res = {"config": CONFIG, "device": device, "n_train": len(train), "n_test_heldout_templates": len(test),
           "n_ood": len(ood), "ood_label_status": "DRAFT (types drafted by Claude, not yet checked)",
           "leakage_dropped": len(dropped), "results": {}}
    maj = Counter(r["label"] for r in train).most_common(1)[0][0]
    res["results"]["majority"] = {"test": scores(te_y, [maj] * len(te_y)), "ood": scores(ood_y, [maj] * len(ood_y))}
    res["results"]["rules"] = {"test": scores(te_y, [rule_intent(x) for x in te_x]), "ood": scores(ood_y, [rule_intent(x) for x in ood_x])}
    curve = {"tfidf_lr": {}, "finetuned_bge_small": {}}
    for frac in CONFIG["fractions"]:
        for name in curve:
            runs = []
            for seed in CONFIG["seeds"]:
                sub = random.Random(seed).sample(train, max(len(INTENTS), int(frac * len(train))))
                x, y = [r["text"] for r in sub], [r["label"] for r in sub]
                t0 = time.time()
                if name == "tfidf_lr":
                    m = tfidf_lr().fit(x, y)
                    pt, po = list(m.predict(te_x)), list(m.predict(ood_x))
                else:
                    tok, model = finetune(x, y, seed, device)
                    pt, po = predict(tok, model, te_x, device), predict(tok, model, ood_x, device)
                    if frac == 1.0 and seed == 0:
                        out_dir = Path("models/intent_bge_small")
                        out_dir.mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(out_dir); tok.save_pretrained(out_dir)
                        (out_dir / "labels.json").write_text(json.dumps(INTENTS))
                        res["ood_confusion_seed0"] = {"labels": INTENTS, "matrix": confusion_matrix(ood_y, po, labels=INTENTS).tolist()}
                        res["ood_errors_seed0"] = [{"q": ood_x[i], "true": ood_y[i], "pred": po[i]} for i in range(len(po)) if po[i] != ood_y[i]]
                runs.append({"seed": seed, "n": len(sub), "test": scores(te_y, pt), "ood": scores(ood_y, po), "seconds": round(time.time() - t0, 1)})
            agg = lambda split, k: (round(float(np.mean([r[split][k] for r in runs])), 4), round(float(np.std([r[split][k] for r in runs])), 4))
            curve[name][str(frac)] = {"runs": runs, "test_macro_f1": agg("test", "macro_f1"), "ood_macro_f1": agg("ood", "macro_f1")}
            print(f"{name:<20} frac {frac:<5} n={runs[0]['n']:<5} test F1 {curve[name][str(frac)]['test_macro_f1'][0]:.3f}±{curve[name][str(frac)]['test_macro_f1'][1]:.3f}"
                  f"   OOD F1 {curve[name][str(frac)]['ood_macro_f1'][0]:.3f}±{curve[name][str(frac)]['ood_macro_f1'][1]:.3f}"
                  f"   ({np.mean([r['seconds'] for r in runs]):.1f}s/run)", flush=True)
    res["learning_curve"] = curve
    for k in ("majority", "rules"):
        print(f"{k:<20} test F1 {res['results'][k]['test']['macro_f1']:.3f}   OOD F1 {res['results'][k]['ood']['macro_f1']:.3f}")
    res["total_minutes"] = round((time.time() - t_start) / 60, 1)
    out = Path("experiments/results/c_intent_classification.json")
    out.write_text(json.dumps(res, indent=1))
    print("OOD errors (fine-tuned, seed 0):")
    for e in res.get("ood_errors_seed0", []):
        print(f"   true={e['true']:<20} pred={e['pred']:<20} {e['q']}")
    print("saved", out, "| model saved to models/intent_bge_small | minutes", res["total_minutes"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

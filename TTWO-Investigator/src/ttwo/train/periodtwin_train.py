"""PeriodTwin: contrastive LoRA fine-tuning of bge-small with wrong-period twin negatives.

What is trained
  The pretrained encoder (BAAI/bge-small-en-v1.5) stays frozen. Small LoRA matrices are added to
  the attention layers (implemented below, ~30 lines) and only those are trained, then merged
  back into the weights, so the result is a normal bge-small-sized model (same speed).

LoRA in one line: a frozen weight W (d_out x d_in) gets a low-rank update  W + (alpha/r) * B @ A
  with A (r x d_in), B (d_out x r), r = 8. B starts at zero, so training starts exactly from the
  pretrained model; only r*(d_in+d_out) numbers per layer are learned (Hu et al. 2021).

Loss (per batch of B training queries)
  L = L_contrastive + lambda_d * L_distill [+ lambda_p * L_period]
  * L_contrastive (InfoNCE / "multiple negatives ranking"): for query i the candidates are every
    positive and every hard negative in the batch; softmax over cosine/tau, maximise the
    probability of its own positive. Candidates that are ALSO correct for query i (copies of its
    chunk, or the same chunk serving another query) are masked out (no false negatives).
    Hard negatives depend on --negatives:
      twin  = the same paragraph from another quarter's release (our idea; label known by construction)
      bm25  = top BM25 hits that are not positives (the standard published recipe; baseline)
      none  = in-batch negatives only
  * L_distill (forgetting guard, as in TMRL): on period-free pseudo-queries (a sentence -> its
    chunk), keep the student's in-batch similarity distribution close to the frozen model's:
    KL( softmax(S_teacher/tau) || softmax(S_student/tau) ).
  * L_period (optional, TMRL-style subspace): InfoNCE on the first D_T dimensions only, where every
    candidate from the query's period counts as positive.

Model selection uses ONLY the synthetic held-out quarter (Q3 FY2025, never trained on). The
evaluation questions are not touched here.

Usage:  python -m ttwo.train.periodtwin_train --tag twin_s1 --negatives twin --seed 1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ttwo.train import periodtwin_data as D

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


# ----------------------------------------------------------------------------- LoRA from scratch
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.1):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))       # zero -> starts as the pretrained model
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + self.scale * (self.drop(x) @ self.A.T @ self.B.T)

    def merged(self) -> nn.Linear:
        lin = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        lin.weight.data = self.base.weight.data + self.scale * (self.B @ self.A).data
        if self.base.bias is not None:
            lin.bias.data = self.base.bias.data.clone()
        return lin


TARGETS = ("query", "key", "value")       # attention projections in every BERT layer


def add_lora(model: nn.Module, r: int, alpha: int) -> list[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad = False
    params = []
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if child_name in TARGETS and isinstance(child, nn.Linear):
                lora = LoRALinear(child, r, alpha)
                setattr(mod, child_name, lora)
                params += [lora.A, lora.B]
    return params


def merge_lora(model: nn.Module) -> None:
    for mod in list(model.modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, LoRALinear):
                setattr(mod, child_name, child.merged())


# ----------------------------------------------------------------------------- encoding
def encode(st, texts: list[str], max_len: int, grad: bool) -> torch.Tensor:
    """CLS pooling + L2 normalisation (what bge does), with or without gradients."""
    tok = st.tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(st.device)
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        out = st[0].auto_model(**tok).last_hidden_state[:, 0]
        return F.normalize(out, dim=-1)


def encode_all(st, texts: list[str], max_len: int, bs: int = 64) -> torch.Tensor:
    st.eval()
    return torch.cat([encode(st, texts[i:i + bs], max_len, False) for i in range(0, len(texts), bs)])


# ----------------------------------------------------------------------------- evaluation on held-out quarter
def evaluate(st, heldout: list[dict], doc_ids: list[str], doc_texts: list[str], periods: dict[str, str],
             max_len: int) -> dict:
    E = encode_all(st, doc_texts, max_len)
    Q = encode_all(st, [QUERY_PREFIX + e["query"] for e in heldout], 64)
    S = (Q @ E.T).cpu().numpy()
    pos_idx = {cid: i for i, cid in enumerate(doc_ids)}
    rr, h1, h10, wrong1, ranks = [], [], [], [], []
    for qi, e in enumerate(heldout):
        order = np.argsort(-S[qi])
        pos = {pos_idx[p] for p in e["pos"]}
        rank = next(r for r, j in enumerate(order, 1) if j in pos)
        ranks.append(rank)
        rr.append(1 / rank)
        h1.append(rank == 1)
        h10.append(rank <= 10)
        top_period = periods.get(doc_ids[order[0]])
        if e.get("query_period", e["chunk_period"]) is not None:      # only questions that name a period
            wrong1.append(rank != 1 and top_period is not None and top_period != e["chunk_period"])
    return {"n": len(heldout), "MRR": round(float(np.mean(rr)), 4), "Hit@1": round(float(np.mean(h1)), 4),
            "Hit@10": round(float(np.mean(h10)), 4), "median_rank": float(np.median(ranks)),
            "wrong_period@1": round(float(np.mean(wrong1)), 4) if wrong1 else None}


# ----------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--negatives", choices=["twin", "bm25", "none"], default="twin")
    ap.add_argument("--prefix", action=argparse.BooleanOptionalAction, default=True, help="metadata prefix on chunks")
    ap.add_argument("--lambda-distill", type=float, default=0.1)
    ap.add_argument("--lambda-period", type=float, default=0.0)
    ap.add_argument("--period-dims", type=int, default=64)
    ap.add_argument("--n-neg", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=288)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--eval-only", action="store_true", help="evaluate the untrained model (baseline row)")
    ap.add_argument("--eval-model", default=None, help="with --eval-only: evaluate a saved model dir instead")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--data", choices=["template", "llm", "both"], default="template",
                    help="training questions: templates, LLM-written (periodtwin_llmq), or both")
    a = ap.parse_args(argv)

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    from sentence_transformers import SentenceTransformer
    from ttwo.retrieval.dense import model_dir, pick_device
    device = pick_device()
    st = SentenceTransformer(a.eval_model or str(model_dir("bge-small")), device=device)

    chunks = [json.loads(l) for l in (D.SNAP / "chunks_w200_o40.jsonl").read_text(encoding="utf-8").splitlines()]
    by_id = {c["chunk_id"]: c for c in chunks}
    doc_text = {c["chunk_id"]: (D.meta_prefix(c) if a.prefix else "") + c["text"] for c in chunks}
    periods = {c["chunk_id"]: D.period_label(*p) for c in chunks if (p := D.chunk_period(c))}
    ids = [c["chunk_id"] for c in chunks]
    texts = [doc_text[i] for i in ids]
    load = lambda n: [json.loads(l) for l in (D.OUT / f"{n}.jsonl").read_text().splitlines() if l.strip()]
    train, heldout, pseudo = load("train"), load("heldout"), load("pseudo")
    has_llm = (D.OUT / "llm_train.jsonl").exists()
    llm_train = [e for e in load("llm_train") if e.get("query")] if has_llm else []
    llm_heldout = [e for e in load("llm_heldout") if e.get("query")] if has_llm else []
    if a.data == "llm":
        train = llm_train
    elif a.data == "both":
        train = train + llm_train

    t0 = time.time()
    base_metrics = evaluate(st, heldout, ids, texts, periods, a.max_len)
    print("before training (held-out quarter):", base_metrics, f"{time.time() - t0:.0f}s")
    evals = lambda: {"template": evaluate(st, heldout, ids, texts, periods, a.max_len),
                     **({"llm": evaluate(st, llm_heldout, ids, texts, periods, a.max_len)} if llm_heldout else {})}
    result = {"tag": a.tag, "config": vars(a), "device": device, "data_stats": json.loads((D.OUT / "stats.json").read_text()),
              "heldout_before": base_metrics, "n_train_queries": len(train)}
    if llm_heldout:
        result["heldout_llm_before"] = evaluate(st, llm_heldout, ids, texts, periods, a.max_len)
        print("before training (LLM held-out):", result["heldout_llm_before"])
    if a.eval_only:
        Path("experiments/results").mkdir(exist_ok=True)
        Path(f"experiments/results/periodtwin_{a.tag}.json").write_text(json.dumps(result, indent=1))
        return 0

    bm25 = None
    if a.negatives == "bm25":
        from ttwo.retrieval.bm25 import BM25Index
        bm25 = BM25Index.load(Path("data/indexes/snap_2026-12-11b/bm25_chunks_w200_o40.json"))

    def negatives(e: dict) -> list[str]:
        pos = set(e["pos"])
        if a.negatives == "twin":
            pool = e["twin_negs"]
        elif a.negatives == "bm25":
            pool = [c for c, _ in bm25.search(e["query"], 20) if c not in pos][:10]
        else:
            return []
        return random.sample(pool, min(a.n_neg, len(pool)))

    # teacher similarities for the forgetting guard (frozen model, computed once)
    teacher_q = encode_all(st, [QUERY_PREFIX + p["query"] for p in pseudo], 64)
    teacher_d = encode_all(st, [doc_text[p["pos"][0]] for p in pseudo], a.max_len)

    params = add_lora(st[0].auto_model, a.r, a.alpha)
    # recompute activations in the backward pass instead of storing them (fits 16 GB unified memory)
    st[0].auto_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    st.to(device)
    n_train = sum(p.numel() for p in params)
    print(f"LoRA parameters trained: {n_train:,} (model total {sum(p.numel() for p in st.parameters()):,})")
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    steps = a.epochs * math.ceil(len(train) / a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.1 * steps)) * max(0.0, (steps - s) / steps))
    log = []
    step = 0
    for ep in range(a.epochs):
        st.train()
        random.shuffle(train)
        for b0 in range(0, len(train), a.bs):
            batch = train[b0:b0 + a.bs]
            q_txt = [QUERY_PREFIX + e["query"] for e in batch]
            cand_ids, cand_txt, own = [], [], []
            for e in batch:                                   # positives first (one per query)
                p = random.choice(e["pos"])
                own.append(len(cand_ids)); cand_ids.append(p); cand_txt.append(doc_text[p])
            for e in batch:                                   # then hard negatives
                for n in negatives(e):
                    cand_ids.append(n); cand_txt.append(doc_text[n])
                if a.negatives == "twin" and e.get("num_neg_text"):
                    cand_ids.append("__num__"); cand_txt.append(doc_text[e["pos"][0]].replace(by_id[e["pos"][0]]["text"], e["num_neg_text"]))
            Q = encode(st, q_txt, 64, True)
            C = encode(st, cand_txt, a.max_len, True)
            logits = Q @ C.T / a.tau
            mask = torch.zeros_like(logits, dtype=torch.bool)
            for i, e in enumerate(batch):
                pos = set(e["pos"])
                for j, cid in enumerate(cand_ids):
                    if j != own[i] and cid in pos:
                        mask[i, j] = True                     # another correct chunk: not a negative
            logits = logits.masked_fill(mask, -1e4)
            loss_c = F.cross_entropy(logits, torch.tensor(own, device=logits.device))
            loss = loss_c
            if a.lambda_period > 0:
                d = a.period_dims
                lp = F.normalize(Q[:, :d], dim=-1) @ F.normalize(C[:, :d], dim=-1).T / a.tau
                same = torch.tensor([[(e["query_period"] is not None and periods.get(cid) == e["query_period"]) or j == own[i]
                                      for j, cid in enumerate(cand_ids)] for i, e in enumerate(batch)], device=lp.device)
                loss_p = -(torch.logsumexp(lp.masked_fill(~same, -1e4), 1) - torch.logsumexp(lp, 1)).mean()
                loss = loss + a.lambda_period * loss_p
            if a.lambda_distill > 0:
                pi = random.sample(range(len(pseudo)), a.bs)
                Sq = encode(st, [QUERY_PREFIX + pseudo[i]["query"] for i in pi], 64, True)
                Sd = encode(st, [doc_text[pseudo[i]["pos"][0]] for i in pi], a.max_len, True)
                s_student = Sq @ Sd.T / a.tau
                s_teacher = teacher_q[pi] @ teacher_d[pi].T / a.tau
                loss_d = F.kl_div(F.log_softmax(s_student, 1), F.log_softmax(s_teacher, 1), log_target=True,
                                  reduction="batchmean")
                loss = loss + a.lambda_distill * loss_d
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); step += 1
            if step % 10 == 0:
                log.append({"step": step, "loss": round(loss.item(), 4), "loss_contrastive": round(loss_c.item(), 4)})
                print(f"ep {ep} step {step}/{steps} loss {loss.item():.4f} (contrastive {loss_c.item():.4f})")
        m = evals()
        log.append({"epoch": ep + 1, "heldout": m})
        print(f"epoch {ep + 1} held-out:", m)

    merge_lora(st[0].auto_model)
    st.to(device)
    allm = evals()                                                       # merged model (merge is lossless)
    final = allm["template"]
    result.update({"heldout_after": final, "heldout_llm_after": allm.get("llm"), "log": log, "trainable_params": n_train,
                   "train_seconds": round(time.time() - t0, 1)})
    if not a.no_save:
        out = Path("models") / f"periodtwin_{a.tag}"
        st.save(str(out))
        (out / "periodtwin_config.json").write_text(json.dumps({"tag": a.tag, "prefix": a.prefix, "config": vars(a)}, indent=1))
        result["saved_to"] = str(out)
    Path(f"experiments/results/periodtwin_{a.tag}.json").write_text(json.dumps(result, indent=1))
    print("after (merged):", allm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

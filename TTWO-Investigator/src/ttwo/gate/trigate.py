"""TriGate: a calibrated three-zone decision (accept / search again / abstain) with claim back-off.

Parts (all small enough to explain on a whiteboard)
  ClaimScorer   logistic regression: P(claim supported) from 9 clues (rules, NLI, LLM self-check, ...)
  AnswerScorer  one logistic regression per stage: P(answer correct) from the answer clues in signals.py + 3 claim-scorer clues
  thresholds    not learned but TESTED on separate data (Learn-then-Test, Angelopoulos et al. 2021): walk down from the
                strictest threshold; for each one ask "could the true error rate among accepted answers still be above
                alpha?" with an exact binomial test; stop at the first threshold where the answer is "yes, possibly".
                The last one that passed is tau_hi. Then: error among accepted answers <= alpha with probability >= 1-delta
                (for questions like the calibration questions). The test replays the complete two-stage policy.
  tau_lo        first-stage scores so low that a second search (almost) never helped on the fit data -> abstain at once
  back-off      a non-core claim with P(supported) < 0.5 is removed from the shown answer; the CORE claim (the first
                one, which answers the question) is never removed: if it is weak, the whole answer scores low instead.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ttwo.gate.signals import ANSWER_FEATURES, MORE_FEATURES, STAGE2_FEATURES, logit

EXTRA = ["core_p", "min_p", "mean_p"]


# ---------------------------------------------------------------- logistic regression (numpy at run time)
@dataclass
class LR:
    names: list[str]
    mean: np.ndarray
    std: np.ndarray
    w: np.ndarray
    b: float

    @classmethod
    def fit(cls, rows: list[dict], y, names: list[str], C: float = 0.3) -> "LR":
        from sklearn.linear_model import LogisticRegression
        X = np.array([[float(r[n]) for n in names] for r in rows])
        mu, sd = X.mean(0), X.std(0)
        sd[sd < 1e-6] = 1.0
        m = LogisticRegression(C=C, max_iter=2000).fit((X - mu) / sd, np.asarray(y, int))
        return cls(names, mu, sd, m.coef_[0], float(m.intercept_[0]))

    def predict(self, rows: list[dict]) -> np.ndarray:
        if not rows:
            return np.zeros(0)
        X = np.array([[float(r[n]) for n in self.names] for r in rows])
        return 1 / (1 + np.exp(-(((X - self.mean) / self.std) @ self.w + self.b)))

    def to_json(self) -> dict:
        return {"names": self.names, "mean": self.mean.tolist(), "std": self.std.tolist(), "w": self.w.tolist(), "b": self.b}

    @classmethod
    def from_json(cls, d: dict) -> "LR":
        return cls(d["names"], np.array(d["mean"]), np.array(d["std"]), np.array(d["w"]), d["b"])


# ---------------------------------------------------------------- features per stage
def stage_row(stage: dict, claim_lr: LR | None) -> dict | None:
    """Flat feature row of one stage; None when the model itself said INSUFFICIENT EVIDENCE."""
    f = stage["features"]
    if not f or not f["claims"]:
        return None
    p = claim_lr.predict(f["claims"]) if claim_lr else np.full(len(f["claims"]), 0.5)
    return {**{k: f[k] for k in ANSWER_FEATURES}, **{k: stage.get("position", {}).get(k, 0) for k in MORE_FEATURES + STAGE2_FEATURES}, "core_p": logit(p[0]), "min_p": logit(p.min()), "mean_p": float(p.mean()), "_p": p}


def shown_text(stage: dict, p) -> tuple[str, list[str]]:
    """Back-off: the core claim plus every other claim that is more likely supported than not."""
    kept, dropped = [], []
    for i, (c, pi) in enumerate(zip(stage["features"]["claims"], p)):
        cite = "".join(f"[{n}]" for n in c["cites"][:3])
        (kept if i == 0 or pi >= 0.5 else dropped).append(f"{c['claim'].rstrip('.')} {cite}.")
    return " ".join(kept), dropped


# ---------------------------------------------------------------- conformal threshold (Learn-then-Test)
def binom_cdf(k: int, n: int, p: float) -> float:
    from math import lgamma, log, exp
    return sum(exp(lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) + i * log(p) + (n - i) * log(1 - p)) for i in range(k + 1))


def certify(shown_errors, alpha: float, delta: float) -> float:
    """Learn-then-Test with fixed-sequence testing. `shown_errors(t)` replays the policy with threshold t on the
    calibration questions and returns (answers shown, wrong ones). Thresholds are tried on a fixed grid, strictest first;
    p-value = P(Binomial(n, alpha) <= errors), i.e. how likely so few errors would be if the true rate were alpha.
    Returns the last threshold with p <= delta before the first failure, or inf if none passes."""
    best = float("inf")
    for t in np.arange(0.99, 0.0, -0.01):
        n, e = shown_errors(t)
        if (1 - alpha) ** n > delta:                # even zero errors would prove nothing yet: go on
            continue
        if binom_cdf(int(e), int(n), alpha) <= delta:
            best = float(round(t, 2))
        else:
            break
    return best


def ltt_threshold(scores, correct, alpha: float, delta: float) -> float:
    s, c = np.asarray(scores, float), np.asarray(correct, bool)
    return certify(lambda t: (int((s >= t).sum()), int((~c[s >= t]).sum())), alpha, delta)


def low_threshold(s1, recovered, max_loss: float = 0.05) -> float:
    """Largest t such that questions scoring below t were rescued by stage 2 in at most max_loss of cases."""
    s, r = np.asarray(s1, float), np.asarray(recovered, bool)
    best = 0.0
    for t in np.arange(0.01, 0.6, 0.01):
        b = s < t
        if b.sum() >= 10 and r[b].mean() <= max_loss:
            best = float(round(t, 2))
    return best


@dataclass
class TriGate:
    claim: LR
    ans1: LR
    ans2: LR
    hi1: float
    hi2: float
    lo: float
    meta: dict

    def score(self, stage: dict) -> tuple[float, dict | None]:
        r = stage_row(stage, self.claim)
        if r is None:
            return 0.0, None
        return float((self.ans1 if stage["stage"] == 1 else self.ans2).predict([r])[0]), r

    def decide(self, stage: dict) -> dict:
        s, r = self.score(stage)
        hi = self.hi1 if stage["stage"] == 1 else self.hi2
        if r is not None and s >= hi:
            text, dropped = shown_text(stage, r["_p"])
            return {"action": "accept", "score": s, "text": text, "dropped": dropped}
        # an explicit INSUFFICIENT EVIDENCE always gets the second search: the passages may simply have been wrong
        if stage["stage"] == 1 and (r is None or s >= self.lo):
            return {"action": "retry", "score": s}
        return {"action": "abstain", "score": s}

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"claim": self.claim.to_json(), "ans1": self.ans1.to_json(), "ans2": self.ans2.to_json(),
                                          "hi1": self.hi1, "hi2": self.hi2, "lo": self.lo, "meta": self.meta}, indent=1))

    @classmethod
    def load(cls, path: Path) -> "TriGate":
        d = json.loads(Path(path).read_text(), parse_constant=float)
        return cls(LR.from_json(d["claim"]), LR.from_json(d["ans1"]), LR.from_json(d["ans2"]), float(d["hi1"]), float(d["hi2"]), d["lo"], d["meta"])


def answer_text(gate: TriGate, runner, query: str) -> dict:
    """The run-time controller."""
    s1 = runner.stage1(query)
    d = gate.decide(s1)
    stages = [(s1, d)]
    if d["action"] == "retry":
        s2 = runner.stage2(query, s1)
        d = gate.decide(s2)
        stages.append((s2, d))
    return finish(query, stages)


def finish(query: str, stages: list) -> dict:
    """Turn the decided stages into the user-facing result (shared by answer_text and the LangGraph controller)."""
    last, d = stages[-1]
    if d["action"] == "accept":
        text, status = d["text"], "answered" if len(stages) == 1 else "answered_after_retry"
    else:
        best = max(stages, key=lambda x: x[1]["score"])
        text = "I cannot answer this reliably from the documents."
        status = "abstained"
        d["best_unverified"] = best[0]["answer"]
    return {"query": query, "status": status, "answer": text, "score": d["score"], "dropped": d.get("dropped", []), "stages": stages, "searched": last["passages"]}

"""Which classifier should TriGate use? Logistic regression vs tree models vs small neural networks (calibration bank only).

Same clues, same 200-style group splits as trigate_eval.py (split(recs, seed)). Each model is trained on the fit+cal parts of a
split and judged on the evaluation part, both per stage (ranking: AUROC, AURC; probability quality: Brier, ECE) and as the
balanced policy (accept at P >= 0.5, else search once more, else abstain; lo = 0 like the frozen gates).
Neural-network settings are fixed in advance, or chosen by 3-fold cross-validation INSIDE the training part ("NN tuned").
Usage: python experiments/trigate_models.py --llm gemma3:12b --splits 100
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from trigate_eval import ALL, agg, apply_gate, auroc, aurc, ece, load, metrics, prepare, split  # noqa: E402

from ttwo.gate.signals import CLAIM_FEATURES, STAGE2_FEATURES  # noqa: E402
from ttwo.gate.trigate import LR  # noqa: E402

warnings.filterwarnings("ignore")


class Sk:
    """Wraps a scikit-learn classifier so apply_gate can call .predict(rows) -> P(correct)."""

    def __init__(self, make, names, rows, y):
        self.names = names
        X = self._x(rows)
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd < 1e-6] = 1.0                      # standardise: neural nets need it, trees do not care
        self.m = make().fit((X - self.mu) / self.sd, np.asarray(y, int))

    def _x(self, rows):
        return np.array([[float(r[n]) for n in self.names] for r in rows])

    def predict(self, rows):
        return self.m.predict_proba((self._x(rows) - self.mu) / self.sd)[:, 1] if rows else np.zeros(0)


def makers(seed):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.model_selection import GridSearchCV
    from sklearn.neural_network import MLPClassifier
    mlp = lambda h, a: MLPClassifier(hidden_layer_sizes=h, alpha=a, max_iter=2000, early_stopping=True, n_iter_no_change=20, random_state=seed)  # noqa: E731
    return {
        "logistic regression (TriGate)": None,
        "random forest": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=seed, n_jobs=-1),
        "gradient boosting": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=seed),
        "NN 1 layer (16)": lambda: mlp((16,), 1e-2),
        "NN 2 layers (64, 32)": lambda: mlp((64, 32), 1e-2),
        "NN tuned (inner 3-fold CV)": lambda: GridSearchCV(mlp((32,), 1e-2), {"hidden_layer_sizes": [(16,), (32,), (64, 32)], "alpha": [1e-2, 1e-1, 1.0, 10.0]},
                                                         cv=3, scoring="neg_log_loss", n_jobs=-1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True); ap.add_argument("--splits", type=int, default=100)
    a = ap.parse_args()
    t0 = time.time()
    bank, runs, claims = load(a.llm)
    clr = LR.fit(claims, [c["y"] for c in claims], CLAIM_FEATURES)
    recs = prepare(bank, runs, clr)
    names = {0: ALL, 1: ALL + STAGE2_FEATURES}
    R = defaultdict(lambda: defaultdict(list))
    for seed in range(a.splits):
        fit, cal, ev = split(recs, seed)
        train = fit + cal
        for name, make in makers(seed).items():
            m = []
            for k in (0, 1):
                rows = [(r["st"][k]["row"], r["st"][k]["ok_trim"]) for r in train if r["st"][k]["row"]]
                X, y = [x for x, _ in rows], [b for _, b in rows]
                m.append(LR.fit(X, y, names[k]) if make is None else Sk(make, names[k], X, y))
            for k in (0, 1):
                e = [r for r in ev if r["st"][k]["row"]]
                y = np.array([r["st"][k]["ok_trim"] for r in e], int)
                s = m[k].predict([r["st"][k]["row"] for r in e])
                R[name][f"AUROC stage {k + 1}"].append(auroc(s, y)); R[name][f"AURC stage {k + 1}"].append(aurc(s, y))
                R[name][f"Brier stage {k + 1}"].append(float(np.mean((s - y) ** 2))); R[name][f"ECE stage {k + 1}"].append(ece(s, y))
            for key, v in metrics(ev, apply_gate(ev, (m, 0.5, 0.5, 0.0))).items():
                R[name]["balanced: " + key].append(v)
        if seed % 10 == 9:
            print(f"{seed + 1}/{a.splits} splits, {time.time() - t0:.0f}s", flush=True)
    out = {"label": "calibration bank (automatic labels), NOT the test set", "llm": a.llm, "splits": a.splits, "train": "fit+cal parts of each split", "seconds": round(time.time() - t0),
           "models": {n: {k: agg(v) for k, v in d.items()} for n, d in R.items()}}
    tag = a.llm.replace(":", "")
    Path(f"experiments/results/trigate_models_{tag}.json").write_text(json.dumps(out, indent=1))
    cols = ["AUROC stage 1", "AUROC stage 2", "Brier stage 1", "ECE stage 1", "balanced: shown", "balanced: error_shown", "balanced: correct_answerable", "balanced: unans_declined"]
    print("model".ljust(30), " | ".join(c.replace("balanced: ", "") for c in cols))
    for n, d in out["models"].items():
        print(n.ljust(30), " | ".join(f"{d[c]['mean']:.3f}" if d[c] else "-" for c in cols))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

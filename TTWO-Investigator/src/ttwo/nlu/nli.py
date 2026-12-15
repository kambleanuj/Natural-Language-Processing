"""Natural language inference (NLI) with a pretrained cross-encoder (section C task "NLI /
contradiction detection"; used by section E).

Model: cross-encoder/nli-deberta-v3-xsmall (DeBERTa-v3 xsmall, 22M backbone parameters +
embeddings, 283 MB, Apache-2.0; trained on SNLI + MultiNLI by the sentence-transformers team;
He et al. 2021 for DeBERTa-v3). Revision pinned; loaded offline from models/hf.

A cross-encoder reads BOTH statements together ("[CLS] A [SEP] B [SEP]"), so attention can
compare words across them, and outputs 3 logits: contradiction, entailment, neutral.
NLI is directional (A -> B). For "do these two claims conflict?" we score both directions and
take the larger contradiction probability (symmetric).

Known limit, and the reason section E does more than NLI: NLI was trained on everyday sentence
pairs. Two true statements about DIFFERENT periods ("fell 3.5% on Nov 9" / "rose 4.96% on Nov 10")
look like a contradiction to it; deciding that they are not needs period, scope and metric.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

NLI_ID = "cross-encoder/nli-deberta-v3-xsmall"
NLI_REVISION = "a150876415327c80daeff35ca6f68f5ed8cf5c24"
NLI_DIR = Path("models/hf/models--cross-encoder--nli-deberta-v3-xsmall/snapshots") / NLI_REVISION


class NLIModel:
    def __init__(self, model_dir: Path = NLI_DIR, device: str | None = None):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from ttwo.retrieval.dense import pick_device
        if not Path(model_dir).exists():
            raise FileNotFoundError(f"{model_dir} missing: run scripts/setup_mac.sh")
        self.torch = torch
        self.device = device or pick_device()
        self.tok = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(self.device).eval()
        self.labels = [self.model.config.id2label[i].lower() for i in range(self.model.config.num_labels)]

    def probs(self, premises: list[str], hypotheses: list[str], batch: int = 16) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(premises), batch):
                enc = self.tok(premises[i:i + batch], hypotheses[i:i + batch], padding=True, truncation=True,
                               max_length=256, return_tensors="pt").to(self.device)
                out.append(self.torch.softmax(self.model(**enc).logits, -1).cpu().numpy())
        return np.vstack(out)

    def pair_scores(self, a: list[str], b: list[str]) -> list[dict]:
        """Symmetric scores per pair: max contradiction / max entailment over both directions."""
        p_ab, p_ba = self.probs(a, b), self.probs(b, a)
        ci, ei = self.labels.index("contradiction"), self.labels.index("entailment")
        return [{"contradiction": float(max(x[ci], y[ci])), "entailment": float(max(x[ei], y[ei])),
                 "ab": dict(zip(self.labels, map(float, x))), "ba": dict(zip(self.labels, map(float, y)))}
                for x, y in zip(p_ab, p_ba)]

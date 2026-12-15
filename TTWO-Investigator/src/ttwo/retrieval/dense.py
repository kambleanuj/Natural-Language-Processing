"""Dense (embedding) retrieval with a pretrained transformer sentence encoder.

Model: BAAI/bge-small-en-v1.5 (33M parameters, 384-dimensional vectors, MIT licence; Xiao et
al. 2023, "C-Pack"). Pinned revision below; files live in models/hf inside the project and are
loaded OFFLINE, so the laptop demo needs no internet and gets exactly the same model.

How it works
1. The encoder (a 12-layer BERT-style transformer) reads a text and outputs one vector per
   token; bge uses the [CLS] token's vector as the text embedding, then L2-normalises it.
2. It was trained contrastively: a query and its relevant passage are pushed close together,
   unrelated passages apart. So cosine similarity ≈ "does this passage answer this query".
3. bge expects queries (not passages) to start with an instruction:
   "Represent this sentence for searching relevant passages: ".
4. Search = one matrix-vector product with all chunk vectors (exact, "flat" search; for 4,579
   chunks this takes well under a millisecond; approximate indexes are compared in section G).

Embeddings are cached per snapshot + chunk file + model revision (data/indexes/...npy) and new
chunks are encoded and appended (incremental).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

MODEL_ID = "BAAI/bge-small-en-v1.5"
MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
MODEL_DIR = Path("models/hf/models--BAAI--bge-small-en-v1.5/snapshots") / MODEL_REVISION
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Models compared in section G6 (all pinned, stored in models/hf, loaded offline).
# (Hugging Face id, revision, query prefix, licence)
MODELS = {
    "bge-small": ("BAAI/bge-small-en-v1.5", MODEL_REVISION, QUERY_PREFIX, "MIT"),
    "bge-base": ("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a", QUERY_PREFIX, "MIT"),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "", "Apache-2.0"),
}


def model_dir(key: str) -> Path:
    hf_id, rev, _, _ = MODELS[key]
    return Path("models/hf") / ("models--" + hf_id.replace("/", "--")) / "snapshots" / rev


def pick_device() -> str:
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


class DenseIndex:
    def __init__(self, model_dir: Path = MODEL_DIR, device: str | None = None, batch_size: int = 64,
                 query_prefix: str = QUERY_PREFIX):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")             # never reach out to the internet
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer
        if not Path(model_dir).exists():
            raise FileNotFoundError(f"{model_dir} missing: run scripts/setup_mac.sh (downloads the pinned model)")
        self.device = device or pick_device()
        self.model = SentenceTransformer(str(model_dir), device=self.device)
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self.ids: list[str] = []
        self.mat: np.ndarray | None = None

    def encode(self, texts: list[str], query: bool = False) -> np.ndarray:
        if query:
            texts = [self.query_prefix + t for t in texts]
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False).astype(np.float32)

    def add(self, ids: list[str], texts: list[str]) -> None:
        v = self.encode(texts)
        self.ids += list(ids)
        self.mat = v if self.mat is None else np.vstack([self.mat, v])

    def load_or_build(self, ids: list[str], texts: list[str], cache: Path) -> float:
        """Load cached vectors for ids already encoded, encode only the new ones. Returns seconds spent encoding."""
        import time
        cache = Path(cache)
        have_ids: list[str] = []
        if cache.exists() and cache.with_suffix(".ids").exists():
            have_ids = cache.with_suffix(".ids").read_text().split("\n")
            self.mat = np.load(cache)
            self.ids = list(have_ids)
        known = set(self.ids)
        new = [(i, t) for i, t in zip(ids, texts) if i not in known]
        t0 = time.perf_counter()
        if new:
            self.add([i for i, _ in new], [t for _, t in new])
            np.save(cache, self.mat)
            cache.with_suffix(".ids").write_text("\n".join(self.ids))
        return time.perf_counter() - t0

    def search(self, query: str, k: int = 10, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        q = self.encode([query], query=True)[0]
        sims = self.mat @ q
        out = []
        for i in np.argsort(-sims):
            if allowed is None or self.ids[i] in allowed:
                out.append((self.ids[i], float(sims[i])))
                if len(out) == k:
                    break
        return out

#!/usr/bin/env bash
# One-time setup on a Mac (Mac mini for development, MacBook Air for the demo).
# Run from the project root:  bash scripts/setup_mac.sh
# Safe to run again: every step skips what is already installed.
set -euo pipefail
cd "$(dirname "$0")/.."

# 1. System tools (outside the project, so they are listed here explicitly)
command -v brew >/dev/null || { echo "Homebrew missing: see https://brew.sh"; exit 1; }
command -v uv   >/dev/null || brew install uv
command -v tesseract >/dev/null || brew install tesseract    # OCR for image-only PDF pages

# 2. Python environment inside the project (.venv, Python 3.12)
[ -d .venv ] || uv venv --python 3.12 .venv
# exact versions used on the Mac mini (requirements-lock.txt); requirements.txt has the ranges
uv pip install --python .venv/bin/python -r requirements-lock.txt
uv pip install --python .venv/bin/python -e .

# 3. Embedding model, pinned to an exact revision, stored INSIDE the project (models/, git-ignored)
#    so the laptop uses exactly the same weights and needs no internet afterwards (~133 MB).
MODEL_REV=5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
if [ ! -d "models/hf/models--BAAI--bge-small-en-v1.5/snapshots/$MODEL_REV" ]; then
  HF_HUB_DISABLE_TELEMETRY=1 .venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-small-en-v1.5', revision='$MODEL_REV', cache_dir='models/hf', allow_patterns=['*.json','*.txt','model.safetensors','1_Pooling/*'])"
fi

# NLI cross-encoder for contradiction detection (Apache-2.0, ~283 MB), pinned revision
NLI_REV=a150876415327c80daeff35ca6f68f5ed8cf5c24
if [ ! -d "models/hf/models--cross-encoder--nli-deberta-v3-xsmall/snapshots/$NLI_REV" ]; then
  HF_HUB_DISABLE_TELEMETRY=1 .venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('cross-encoder/nli-deberta-v3-xsmall', revision='$NLI_REV', cache_dir='models/hf', allow_patterns=['*.json','*.txt','model.safetensors','spm.model'])"
fi

# Embedding models compared in section G6 (pinned): MiniLM (Apache-2.0, ~91 MB), bge-base (MIT, ~438 MB)
for spec in "sentence-transformers/all-MiniLM-L6-v2:1110a243fdf4706b3f48f1d95db1a4f5529b4d41" \
            "BAAI/bge-base-en-v1.5:a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"; do
  repo="${spec%%:*}"; rev="${spec##*:}"
  dir="models/hf/models--${repo//\//--}/snapshots/$rev"
  [ -d "$dir" ] || HF_HUB_DISABLE_TELEMETRY=1 .venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('$repo', revision='$rev', cache_dir='models/hf', allow_patterns=['*.json','*.txt','model.safetensors','1_Pooling/*'])"
done

# Local LLMs (Ollama stores them in ~/.ollama, OUTSIDE the project, so they are pulled explicitly).
# Digests used on the Mac mini: gemma3:12b b92b218582c5, gemma3:4b 68ceab7e468a, gemma3:1b 97558784bdc9.
if command -v ollama >/dev/null; then
  for m in gemma3:12b gemma3:4b gemma3:1b; do ollama list | grep -q "^$m " || ollama pull "$m"; done
  ollama list | grep gemma3
else
  echo "NOTE: install Ollama (https://ollama.com) for answer generation; retrieval works without it"
fi

# 4. Check
.venv/bin/python --version
tesseract --version | head -1
.venv/bin/python -m pytest -q

# 5. Reminder: SEC collection needs a contact in .env (git-ignored), e.g.
#    TTWO_USER_AGENT="Your Name your.email@example.com"
[ -f .env ] || echo "NOTE: create .env with TTWO_USER_AGENT before running the SEC collector"

#!/bin/zsh
# Private Ollama server for this project (port 11435) without llama.cpp's host-RAM prompt cache.
# Why: the cache keeps old prompts in up to 8 GB of extra RAM (seen: 18 GB for the 8 GB gemma3:12b), which
# makes a 16 GB Mac swap. Uses the same downloaded models; the normal Ollama app is not changed.
# Use:  scripts/ollama_lowmem.sh &   then   export TTWO_OLLAMA_URL=http://127.0.0.1:11435
BIN=$(command -v ollama || echo /Applications/Ollama.app/Contents/Resources/ollama)
OLLAMA_HOST=127.0.0.1:11435 OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 \
LLAMA_ARG_CACHE_RAM=0 LLAMA_ARG_CTX_CHECKPOINTS=2 exec "$BIN" serve

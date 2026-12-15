"""Local LLM through Ollama (no cloud, no data leaves the machine).

Model: gemma3:12b (Google Gemma 3, 11.8B parameters, instruction-tuned, 4-bit Q4_K_M, 8.1 GB in
memory; Gemma Terms of Use; digest b92b218582c5). Already on the Mac mini (pulled by Anuj before
this project); the plan in CLAUDE.md named Qwen3, and model size is compared in section G.
Decoding is deterministic: temperature 0, fixed seed, fixed context length, so a rerun gives the
same text (as far as Ollama/llama.cpp guarantee it).
"""
from __future__ import annotations

import math
import os
import time

import requests

OLLAMA_URL = os.environ.get("TTWO_OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = "gemma3:12b"
OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 4096}


class OllamaLLM:
    def __init__(self, model: str = DEFAULT_MODEL, url: str = OLLAMA_URL, options: dict | None = None, timeout: int = 600):
        self.model, self.url, self.timeout = model, url, timeout
        self.options = {**OPTIONS, **(options or {})}
        tags = requests.get(f"{url}/api/tags", timeout=10).json()["models"]
        hit = [m for m in tags if m["name"] == model]
        if not hit:
            raise RuntimeError(f"Ollama model {model} not available (have: {[m['name'] for m in tags]})")
        self.digest = hit[0]["digest"][:12]

    def generate(self, prompt: str, system: str | None = None, max_tokens: int = 400) -> dict:
        t0 = time.perf_counter()
        r = requests.post(f"{self.url}/api/generate", timeout=self.timeout, json={
            "model": self.model, "prompt": prompt, "system": system or "", "stream": False,
            "options": {**self.options, "num_predict": max_tokens}}).json()
        return {"text": r.get("response", "").strip(), "seconds": round(time.perf_counter() - t0, 2),
                "prompt_tokens": r.get("prompt_eval_count"), "output_tokens": r.get("eval_count"),
                "model": self.model, "digest": self.digest}

    def generate_json(self, prompt: str, schema: dict, system: str | None = None, max_tokens: int = 300) -> dict:
        """Constrained decoding: Ollama only lets the model emit tokens that keep the output valid against `schema`
        (a JSON schema), so even a small model always returns a parseable action. Used by the agent's planner."""
        import json as _json
        t0 = time.perf_counter()
        r = requests.post(f"{self.url}/api/generate", timeout=self.timeout, json={
            "model": self.model, "prompt": prompt, "system": system or "", "stream": False, "format": schema,
            "options": {**self.options, "num_predict": max_tokens}}).json()
        text = r.get("response", "").strip()
        try:
            data = _json.loads(text)
        except ValueError:
            data = None
        return {"data": data, "text": text, "seconds": round(time.perf_counter() - t0, 2),
                "prompt_tokens": r.get("prompt_eval_count"), "output_tokens": r.get("eval_count")}

    def p_yes(self, prompt: str) -> tuple[float, float]:
        """P(YES) vs P(NO) for the first answer token, from the model's own token probabilities.
        A graded signal instead of a hard YES/NO, so a calibrator can weigh it. Returns (p, seconds)."""
        t0 = time.perf_counter()
        r = requests.post(f"{self.url}/api/generate", timeout=self.timeout, json={
            "model": self.model, "prompt": prompt, "stream": False, "logprobs": True, "top_logprobs": 10,
            "options": {**self.options, "num_predict": 1}}).json()
        yes = no = 0.0
        for t in (r.get("logprobs") or [{}])[0].get("top_logprobs", []):
            w = t["token"].strip().upper()
            if w == "YES":
                yes += math.exp(t["logprob"])
            elif w == "NO":
                no += math.exp(t["logprob"])
        return (yes / (yes + no) if yes + no > 0 else 0.5), round(time.perf_counter() - t0, 2)

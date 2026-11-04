"""Chat-completion client for the LLM baseline and the LLM judge.

Two backends:
  ollama  a local open-weight model served by Ollama (native /api/chat, so the
          context length can be set; the OpenAI-compatible endpoint cannot, and
          a long prompt would be cut silently). The model's digest is recorded.
  openai  the OpenAI API (key from OPENAI_API_KEY or a git-ignored `.env`).

Every request is cached on disk under a key that hashes the full request
(backend, model, digest, messages, options), together with the response and
its metadata. A rerun with the cache present makes no call and returns the
same text. API keys are never written to logs, caches or outputs.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from taxorec.common import ensure_dir

OPENAI_URL = "https://api.openai.com/v1/chat/completions"
OLLAMA_URL = "http://localhost:11434"


def _api_key() -> str:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if key:
        return key
    env = Path(__file__).resolve().parents[2] / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "OPENAI_API_KEY":
                return value.strip().strip('"').strip("'")
    raise RuntimeError("OPENAI_API_KEY is not set (environment or .env at the repository root)")


def _post(url: str, payload: dict, headers: dict, timeout: int = 900) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def ollama_digest(model: str, base_url: str = OLLAMA_URL) -> str:
    with urllib.request.urlopen(f"{base_url}/api/tags", timeout=30) as r:
        tags = json.loads(r.read().decode("utf-8"))
    for m in tags.get("models", []):
        if m.get("name") == model or m.get("model") == model:
            return m.get("digest", "")
    raise RuntimeError(f"model {model} is not pulled in Ollama")


class ChatClient:
    def __init__(self, model: str, cache_dir, temperature: float = 0.0, max_tokens: int = 2000,
                 backend: str = "ollama", num_ctx: int = 16384, offline: bool = False, max_retries: int = 6,
                 base_url: str = OLLAMA_URL, think: bool = False, log=print):
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.think = think
        self.backend, self.num_ctx, self.base_url = backend, num_ctx, base_url
        self.cache_dir = ensure_dir(cache_dir)
        self.offline, self.max_retries, self.log = offline, max_retries, log
        self.calls = self.hits = 0
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}
        self.digest = "" if offline or backend != "ollama" else ollama_digest(model, base_url)

    def _request(self, messages: list[dict], seed: int | None, json_mode: bool, schema: dict | None = None) -> dict:
        if self.backend == "ollama":
            opts = {"temperature": self.temperature, "num_ctx": self.num_ctx, "num_predict": self.max_tokens}
            if seed is not None:
                opts["seed"] = int(seed)
            req = {"model": self.model, "messages": messages, "stream": False, "think": self.think, "options": opts}
            if schema is not None:
                req["format"] = schema        # constrained decoding: the output must match the schema
            elif json_mode:
                req["format"] = "json"
            return req
        req = {"model": self.model, "messages": messages, "temperature": self.temperature,
               "max_tokens": self.max_tokens}
        if seed is not None:
            req["seed"] = int(seed)
        if json_mode:
            req["response_format"] = {"type": "json_object"}
        return req

    def _call(self, req: dict) -> tuple[str, dict]:
        if self.backend == "ollama":
            resp = _post(f"{self.base_url}/api/chat", req, {})
            n_prompt = int(resp.get("prompt_eval_count", 0))
            if n_prompt >= self.num_ctx:
                raise RuntimeError(f"prompt of {n_prompt} tokens fills the {self.num_ctx}-token context")
            meta = {"model": resp.get("model"), "digest": self.digest, "done_reason": resp.get("done_reason"),
                    "thinking": (resp.get("message") or {}).get("thinking"),
                    "usage": {"prompt_tokens": n_prompt, "completion_tokens": int(resp.get("eval_count", 0))},
                    "seconds": round(resp.get("total_duration", 0) / 1e9, 2)}
            return resp["message"]["content"] or "", meta
        resp = _post(OPENAI_URL, req, {"Authorization": f"Bearer {_api_key()}"}, timeout=180)
        choice = resp["choices"][0]
        return choice["message"]["content"] or "", {
            "model": resp.get("model"), "system_fingerprint": resp.get("system_fingerprint"),
            "done_reason": choice.get("finish_reason"), "usage": resp.get("usage", {})}

    def chat(self, messages: list[dict], seed: int | None = None, json_mode: bool = True,
             schema: dict | None = None) -> str:
        req = self._request(messages, seed, json_mode, schema)
        ident = {"backend": self.backend, "digest": self.digest, **req}
        key = hashlib.sha256(json.dumps(ident, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        path = self.cache_dir / key[:2] / f"{key}.json"
        if path.exists():
            self.hits += 1
            return json.loads(path.read_text(encoding="utf-8"))["text"]
        if self.offline:
            raise RuntimeError(f"offline and no cached response for request {key[:12]}")
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            try:
                text, meta = self._call(req)
                break
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", errors="replace")[:500]
                if e.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    self.log(f"[llm] HTTP {e.code}, retry in {delay:.0f}s")
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise RuntimeError(f"LLM backend error {e.code}: {detail}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt < self.max_retries:
                    self.log(f"[llm] {type(e).__name__}, retry in {delay:.0f}s")
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise
        for k in self.usage:
            self.usage[k] += int(meta.get("usage", {}).get(k, 0))
        self.calls += 1
        ensure_dir(path.parent)
        path.write_text(json.dumps({"request": ident, "text": text, **meta,
                                    "time": time.strftime("%Y-%m-%d %H:%M:%S")},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
        return text

    def chat_json(self, messages: list[dict], seed: int | None = None, schema: dict | None = None) -> dict | None:
        text = self.chat(messages, seed, json_mode=True, schema=schema)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None

    def stats(self) -> dict:
        return {"backend": self.backend, "model": self.model, "digest": self.digest, "api_calls": self.calls,
                "cache_hits": self.hits, **self.usage}

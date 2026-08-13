"""Unified backbone client interface, backed by a vLLM OpenAI-compatible
server (`vllm serve ...`, see scripts/serve_writer.sh).

Kept as a thin `requests`-based client rather than pulling in the `openai`
SDK: the orchestrator/writer only ever need chat-completion-in,
text/JSON-out, and this keeps the dependency surface unchanged from Phase 0-2.

One replica per GPU is served this way; `VLLMPool` fans requests across them.
"""

from __future__ import annotations

import json
import itertools
import threading
from dataclasses import dataclass, field

import requests


@dataclass
class LLMResponse:
    text: str
    num_calls: int = 1  # always 1 for a single .chat() call; pipeline stages sum this across calls
    # All n sampled completions when chat(n=...) asked for more than one.
    # texts[0] is always `text`, so single-sample callers are unaffected.
    texts: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.texts:
            self.texts = [self.text]


class LLMClient:
    """Base interface every backbone client implements."""

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
        n: int = 1,
    ) -> LLMResponse:
        raise NotImplementedError


@dataclass
class VLLMClient(LLMClient):
    """Talks to a locally-served vLLM instance via its OpenAI-compatible
    `/v1/chat/completions` endpoint (`vllm serve <model> --port <port>`)."""

    base_url: str
    model: str
    timeout_seconds: float = 120.0
    extra_headers: dict = field(default_factory=dict)

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
        n: int = 1,
    ) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        # vLLM samples n sequences from one shared prefill, so n=8 in a single
        # request is far cheaper than 8 requests -- the schema-heavy prompt is
        # encoded once. This is what makes an n=8 parallel-sampling measurement
        # affordable on one GPU.
        if n > 1:
            payload["n"] = n
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        resp = requests.post(
            f"{self.base_url}/v1/chat/completions",
            json=payload,
            headers=self.extra_headers,
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        texts = [choice["message"]["content"] for choice in data["choices"]]
        return LLMResponse(text=texts[0], num_calls=1, texts=texts)


class VLLMPool(LLMClient):
    """Round-robins chat calls across several vLLM replicas.

    One replica per GPU beats tensor-parallelism here: this workload is
    throughput-bound (1,534 independent questions), not latency-bound, and
    tensor-parallel splitting a 7B across two cards adds cross-GPU traffic to
    make a single request faster -- which is not the thing we are short of.

    Thread-safe: `chat` is called from many worker threads at once, and
    `itertools.cycle` is not atomic, so the rotation is taken under a lock. The
    HTTP call itself happens outside the lock, otherwise the pool would
    serialise exactly what it exists to parallelise.
    """

    def __init__(self, base_urls: list[str], model: str, timeout_seconds: float = 600.0):
        if not base_urls:
            raise ValueError("VLLMPool needs at least one base_url")
        self.clients = [
            VLLMClient(base_url=u, model=model, timeout_seconds=timeout_seconds)
            for u in base_urls
        ]
        self._cycle = itertools.cycle(self.clients)
        self._lock = threading.Lock()

    def _next(self) -> "VLLMClient":
        with self._lock:
            return next(self._cycle)

    def chat(self, messages, temperature=0.0, max_tokens=1024, json_mode=False, n=1):
        return self._next().chat(
            messages, temperature=temperature, max_tokens=max_tokens,
            json_mode=json_mode, n=n,
        )


def call_json(
    client: LLMClient,
    messages: list[dict],
    retries: int = 1,
    max_tokens: int = 1536,
    temperature: float = 0.0,
) -> tuple[dict | list | None, int]:
    """Chat call that expects a JSON response, with one retry (reminding the
    model to respond with JSON only) on a parse failure. Returns
    (parsed_json_or_None, num_llm_calls_made) -- callers should have a
    permissive fallback for the None case, since malformed JSON from a 7B
    model is expected occasionally rather than exceptional."""
    calls = 0
    last_error = None
    for attempt in range(retries + 1):
        calls += 1
        msgs = messages
        if attempt > 0:
            msgs = messages + [
                {
                    "role": "user",
                    "content": f"Your previous response failed to parse as JSON ({last_error}). "
                    "Respond with ONLY a single valid JSON object, no other text.",
                }
            ]
        response = client.chat(msgs, temperature=temperature, max_tokens=max_tokens, json_mode=True)
        try:
            return parse_json_response(response.text), calls
        except Exception as e:
            last_error = e
    return None, calls


def parse_json_response(text: str) -> dict | list:
    """Best-effort JSON extraction: strips markdown code fences that
    instruct-tuned models commonly wrap JSON in, even when json_mode wasn't
    requested or wasn't honored by the server."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        lines = lines[1:] if lines and lines[0].startswith("```") else lines
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return json.loads(stripped)

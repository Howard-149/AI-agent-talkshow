"""Persona-neutral LLM + embedding clients (OpenAI-compatible API) with a disk cache
and per-memory usage accounting.

The cache makes ingestion reproducible and cheap to repeat: rebuilding a memory
from the same transcript with the same config is all cache hits. Variants that
share an artifact (V5/V6 chunk summaries) get byte-identical outputs.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from openai import AsyncOpenAI

from .config import MemoryConfig, require_api_key
from .prompts import NEUTRAL_SYSTEM_PROMPT

log = logging.getLogger(__name__)

EMPTY_RETRIES = 3  # attempts when the model returns no text


@dataclass
class Usage:
    """Write-path cost of one memory build (cache hits cost nothing)."""

    llm_calls: int = 0
    llm_cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    embedded_texts: int = 0
    embedding_cache_hits: int = 0

    def to_dict(self) -> dict[str, int]:
        return dataclasses.asdict(self)


class _DiskCache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(*parts: str) -> str:
        return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()

    def get(self, key: str) -> Any | None:
        file = self.path / f"{key}.json"
        if file.exists():
            return json.loads(file.read_text(encoding="utf-8"))
        return None

    def put(self, key: str, value: Any) -> None:
        file = self.path / f"{key}.json"
        tmp = file.with_suffix(f".{id(value)}.tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        tmp.replace(file)


class NeutralLLM:
    def __init__(
        self,
        config: MemoryConfig,
        client: AsyncOpenAI,
        limiter: asyncio.Semaphore,
        use_cache: bool,
        model: str | None = None,
    ) -> None:
        self.model = model or config.llm_model
        self.run_tag = config.run_tag
        self.client = client
        self.limiter = limiter
        self.cache = _DiskCache(config.cache_dir / "llm") if use_cache else None
        self._inflight: dict[str, asyncio.Future[str]] = {}

    async def complete(
        self,
        prompt: str,
        *,
        usage: Usage | None = None,
        json_mode: bool = False,
        max_tokens: int = 8192,
        system: str = NEUTRAL_SYSTEM_PROMPT,
    ) -> str:
        usage = usage if usage is not None else Usage()
        key = _DiskCache.key(self.model, system, prompt, str(json_mode), self.run_tag)
        if self.cache and (hit := self.cache.get(key)) is not None:
            usage.llm_cache_hits += 1
            return hit
        # Identical concurrent requests (e.g. V5 and V6 built side by side) share one call.
        if key in self._inflight:
            usage.llm_cache_hits += 1
            return await asyncio.shield(self._inflight[key])
        future: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self._inflight[key] = future
        try:
            text = await self._request(prompt, system, json_mode, max_tokens, usage)
            future.set_result(text)
        except BaseException as exc:
            future.set_exception(exc)
            future.exception()  # mark retrieved when nobody else is waiting
            raise
        finally:
            del self._inflight[key]
        if self.cache and text:
            self.cache.put(key, text)
        return text

    async def _request(
        self, prompt: str, system: str, json_mode: bool, max_tokens: int, usage: Usage
    ) -> str:
        kwargs: dict[str, Any] = {}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        detail = ""
        for attempt in range(1, EMPTY_RETRIES + 1):
            async with self.limiter:
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                    max_completion_tokens=max_tokens,
                    **kwargs,
                )
            usage.llm_calls += 1
            if response.usage:
                usage.prompt_tokens += response.usage.prompt_tokens or 0
                usage.completion_tokens += response.usage.completion_tokens or 0
            choice = response.choices[0] if response.choices else None
            text = ((choice.message.content if choice else None) or "").strip()
            if text:
                return text
            # Reasoning models can spend the whole budget thinking and return no text.
            detail = (
                f"finish_reason={getattr(choice, 'finish_reason', None)!r}, "
                f"completion_tokens={getattr(response.usage, 'completion_tokens', None)}"
            )
            log.warning("%s returned empty text (attempt %d/%d, %s)", self.model, attempt, EMPTY_RETRIES, detail)
        raise RuntimeError(f"{self.model} returned empty text {EMPTY_RETRIES} times ({detail})")

    async def complete_json(self, prompt: str, *, usage: Usage | None = None) -> dict[str, Any]:
        text = await self.complete(prompt, usage=usage, json_mode=True)
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            log.warning("memory LLM returned invalid JSON: %.200s", text)
            return {}
        return data if isinstance(data, dict) else {}


class Embedder:
    def __init__(
        self, config: MemoryConfig, client: AsyncOpenAI, limiter: asyncio.Semaphore, use_cache: bool
    ) -> None:
        self.model = config.embedding_model
        self.client = client
        self.limiter = limiter
        self.cache = _DiskCache(config.cache_dir / "embeddings") if use_cache else None

    async def embed(self, texts: list[str], usage: Usage | None = None) -> np.ndarray:
        usage = usage if usage is not None else Usage()
        keys = [_DiskCache.key(self.model, t) for t in texts]
        vectors: list[list[float] | None] = [self.cache.get(k) if self.cache else None for k in keys]
        missing = [i for i, v in enumerate(vectors) if v is None]
        usage.embedding_cache_hits += len(texts) - len(missing)
        if missing:
            async with self.limiter:
                response = await self.client.embeddings.create(
                    model=self.model, input=[texts[i] for i in missing]
                )
            usage.embedded_texts += len(missing)
            for i, item in zip(missing, response.data):
                vectors[i] = item.embedding
                if self.cache:
                    self.cache.put(keys[i], item.embedding)
        matrix = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.maximum(norms, 1e-12)

    async def embed_one(self, text: str, usage: Usage | None = None) -> np.ndarray:
        return (await self.embed([text], usage))[0]


class Clients:
    """One LLM + embedder pair, shared by every memory built in a process.
    ``llm_for(model)`` gives another chat model on the same connection and limiter
    (e.g. the answering agent)."""

    def __init__(self, config: MemoryConfig, use_cache: bool = True) -> None:
        self._config = config
        self._use_cache = use_cache
        self._client = AsyncOpenAI(api_key=require_api_key(), base_url=config.base_url, max_retries=6)
        self._limiter = asyncio.Semaphore(config.max_concurrency)
        self.llm = NeutralLLM(config, self._client, self._limiter, use_cache)
        self.embedder = Embedder(config, self._client, self._limiter, use_cache)

    def llm_for(self, model: str | None) -> NeutralLLM:
        if not model or model == self.llm.model:
            return self.llm
        return NeutralLLM(self._config, self._client, self._limiter, self._use_cache, model=model)

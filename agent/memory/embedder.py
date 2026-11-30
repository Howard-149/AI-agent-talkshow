"""Embeddings over an OpenAI-compatible ``/embeddings`` endpoint (OpenAI or a vLLM server)."""

from __future__ import annotations

from typing import Protocol

import httpx
import numpy as np


class Embedder(Protocol):
    async def embed(self, texts: list[str]) -> np.ndarray:
        """Unit-normalized vectors, one row per text."""


class HttpEmbedder:
    def __init__(self, base_url: str, model: str, api_key: str, *, timeout_s: float = 15.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._client: httpx.AsyncClient | None = None

    async def embed(self, texts: list[str]) -> np.ndarray:
        if self._client is None:  # created on the running loop
            self._client = httpx.AsyncClient(timeout=self._timeout_s)
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        response = await self._client.post(
            f"{self.base_url}/embeddings",
            json={"model": self.model, "input": texts},
            headers=headers,
        )
        response.raise_for_status()
        rows = sorted(response.json()["data"], key=lambda item: item["index"])
        return normalize(np.asarray([row["embedding"] for row in rows], dtype=np.float32))

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


def normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)

"""Public memory settings (all from the environment; the feature is off by default).

    TALKSHOW_PUBLIC_MEMORY=1               turn public long-term memory on
    TALKSHOW_MEMORY_CHUNK_SIZE=5           heard lines per indexed chunk
    TALKSHOW_MEMORY_TOP_K=4                chunks retrieved per query
    TALKSHOW_MEMORY_MIN_QUERY_WORDS=8      shorter latest lines get the previous line prepended
    TALKSHOW_MEMORY_TIMEOUT_S=0.8          a retrieval slower than this is skipped (no memory)
    TALKSHOW_MEMORY_EMBED_MODEL=text-embedding-3-large
    TALKSHOW_MEMORY_EMBED_BASE_URL         default OPENAI_BASE_URL, else https://api.openai.com/v1
    TALKSHOW_MEMORY_EMBED_API_KEY          default OPENAI_API_KEY (never logged)

Defaults are the best offline setting (memory-experiments: v4 raw-chunk retrieval,
chunk 5, top-k 4, query = the latest line). Any OpenAI-compatible embeddings endpoint
works, e.g. a vLLM embedding server: change the base URL and model.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_EMBED_MODEL = "text-embedding-3-large"
DEFAULT_BASE_URL = "https://api.openai.com/v1"


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, "").strip() or default


def _int(name: str, default: int, minimum: int) -> int:
    try:
        return max(minimum, int(_env(name, str(default))))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return max(0.0, float(_env(name, str(default))))
    except ValueError:
        return default


def public_memory_enabled() -> bool:
    return _env("TALKSHOW_PUBLIC_MEMORY").lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class MemorySettings:
    chunk_size: int = 5
    top_k: int = 4
    min_query_words: int = 8
    timeout_s: float = 0.8
    embed_model: str = DEFAULT_EMBED_MODEL
    embed_base_url: str = DEFAULT_BASE_URL
    embed_api_key: str = ""

    @classmethod
    def from_env(cls) -> "MemorySettings":
        return cls(
            chunk_size=_int("TALKSHOW_MEMORY_CHUNK_SIZE", cls.chunk_size, 1),
            top_k=_int("TALKSHOW_MEMORY_TOP_K", cls.top_k, 1),
            min_query_words=_int("TALKSHOW_MEMORY_MIN_QUERY_WORDS", cls.min_query_words, 0),
            timeout_s=_float("TALKSHOW_MEMORY_TIMEOUT_S", cls.timeout_s),
            embed_model=_env("TALKSHOW_MEMORY_EMBED_MODEL", DEFAULT_EMBED_MODEL),
            embed_base_url=_env(
                "TALKSHOW_MEMORY_EMBED_BASE_URL", _env("OPENAI_BASE_URL", DEFAULT_BASE_URL)
            ).rstrip("/"),
            embed_api_key=_env("TALKSHOW_MEMORY_EMBED_API_KEY", _env("OPENAI_API_KEY")),
        )

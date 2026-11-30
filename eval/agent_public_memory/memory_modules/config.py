"""Benchmark memory parameters and model configuration.

Every field can be overridden from the CLI (``run.py -h``). The live show's memory
(``agent/memory``) uses v4 with chunk_size 5 and top_k 4, the best setting here.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path

EXPERIMENTS_DIR = Path(__file__).resolve().parents[1]

DEFAULT_LLM_MODEL = "gpt-6-luna"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-large"

QUERY_MODES = ("question", "question+recent")


def _env(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


@dataclass(frozen=True)
class MemoryConfig:
    # Short-term window: the last N turns are always given verbatim.
    recent_n: int = 5
    # V4–V6: fixed-size, non-overlapping chunks of turns; V4–V7: Top-K retrieval.
    chunk_size: int = 5
    top_k: int = 2
    chunk_summary_min_words: int = 40
    chunk_summary_max_words: int = 80
    # V3: rolling summary budget and update cadence (in turns).
    rolling_summary_max_words: int = 250
    rolling_summary_batch: int = 5
    # V7: the memory manager is fed new turns in batches of this size.
    manager_batch: int = 5
    # Retrieval query at the question point:
    #   "question"        -> the human question only
    #   "question+recent" -> recent window + the question (scored far lower:
    #                        the recent window drowns the question)
    query_mode: str = "question"
    # Concurrent API requests per process (independent updates, e.g. V5 chunk summaries).
    max_concurrency: int = 16
    # Part of every LLM cache key. Change it to draw a fresh, independent sample of
    # memory construction (e.g. repeated V7 runs); keep it to reproduce a run exactly.
    run_tag: str = ""
    llm_model: str = field(default_factory=lambda: _env("OPENAI_MODEL", DEFAULT_LLM_MODEL))
    embedding_model: str = field(
        default_factory=lambda: _env("PLTM_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    )
    base_url: str = field(
        default_factory=lambda: _env("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    cache_dir: Path = field(
        default_factory=lambda: Path(_env("BENCH_MEMORY_CACHE_DIR", str(EXPERIMENTS_DIR / "cache")))
    )

    def __post_init__(self) -> None:
        if self.query_mode not in QUERY_MODES:
            raise ValueError(f"query_mode must be one of {QUERY_MODES}, got {self.query_mode!r}")

    def replace(self, **overrides) -> "MemoryConfig":
        """Copy with the given fields changed; ``None`` values are ignored."""
        return dataclasses.replace(self, **{k: v for k, v in overrides.items() if v is not None})

    def to_dict(self) -> dict:
        data = dataclasses.asdict(self)
        data["cache_dir"] = str(self.cache_dir)
        return data


def require_api_key() -> str:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY in the environment before building LLM/embedding memory.")
    return api_key

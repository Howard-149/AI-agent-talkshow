"""Public long-term memory modules for the multi-agent conversation benchmark.

Switch methods by name::

    from memory_modules import MemoryConfig, build_memory

    memory = build_memory("v6", MemoryConfig(top_k=4))
    await memory.ingest(item.turns_upto(200))
    ctx = await memory.build_context(question["question"], question["target_agent"])
    prompt_block = ctx.render()

See ``variants.py`` for what each of v1–v7 stores and returns, ``answerer.py`` for
the answering agent, and ``../run.py`` for the benchmark entry point.
"""

from __future__ import annotations

from .answerer import Answerer, AnswerConfig
from .base import BenchmarkMemory
from .clients import Clients, Usage
from .config import MemoryConfig
from .types import MemoryContext, MemoryItem, Turn
from .variants import VARIANTS


def build_memory(
    variant: str, config: MemoryConfig | None = None, clients: Clients | None = None
) -> BenchmarkMemory:
    try:
        cls = VARIANTS[variant.lower()]
    except KeyError:
        raise ValueError(f"unknown memory variant {variant!r}; choose from {sorted(VARIANTS)}") from None
    return cls(config, clients)


__all__ = [
    "AnswerConfig",
    "Answerer",
    "VARIANTS",
    "BenchmarkMemory",
    "Clients",
    "MemoryConfig",
    "MemoryContext",
    "MemoryItem",
    "Turn",
    "Usage",
    "build_memory",
]

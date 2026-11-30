"""Benchmark memory interface.

Lifecycle for one transcript::

    memory = build_memory("v7", config, clients)
    await memory.ingest(turns[:200])          # write path: observe every turn, then settle
    ctx = await memory.build_context(question, target_agent="Ryan")   # read path
    ctx.render()                              # text for the answering agent

Design:

* Write and read are separated. ``observe`` applies (or spawns) the update for a
  turn; ``settle`` waits until every spawned update is done; ``build_context`` is
  only valid on a settled memory, so no history is ever "unavailable".
* ``build_context`` is read-only. Several questions inserted at the same turn can
  query the same memory independently; no question ever leaks into memory.
* Update failures raise instead of being swallowed, so a broken build never
  silently scores as a weak variant.
"""

from __future__ import annotations

import asyncio
import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Coroutine, Iterable
from pathlib import Path
from typing import Any

from .clients import Clients, Usage
from .config import MemoryConfig
from .types import MemoryContext, Turn, render_turns

HUMAN_SPEAKER = "Human guest"

TurnCallback = Callable[["BenchmarkMemory", Turn], None]


class BenchmarkMemory(ABC):
    """One public-memory variant shared by all agents."""

    name: str = ""
    description: str = ""
    needs_clients: bool = False

    def __init__(self, config: MemoryConfig | None = None, clients: Clients | None = None) -> None:
        self.config = config or MemoryConfig()
        if self.needs_clients and clients is None:
            clients = Clients(self.config)
        self.clients = clients
        self.usage = Usage()
        self.log: list[dict[str, Any]] = []  # memory-maintenance records, kept in the state dump
        self._turns: list[Turn] = []
        self._tasks: list[asyncio.Task[None]] = []

    # -- write path ---------------------------------------------------------------

    @property
    def turns(self) -> tuple[Turn, ...]:
        """Immutable view of the original transcript observed so far."""
        return tuple(self._turns)

    async def observe(self, turn: Turn) -> None:
        if self._turns and turn.turn <= self._turns[-1].turn:
            raise ValueError(f"turn {turn.turn} observed after turn {self._turns[-1].turn}")
        self._turns.append(turn)
        await self.on_observe(turn)

    async def on_observe(self, turn: Turn) -> None:
        """Update hook. Sequential updates (V3, V7) await here; independent ones
        (V4–V6 chunk indexing) call ``spawn`` so they can run concurrently."""

    def spawn(self, job: Coroutine[Any, Any, None]) -> None:
        self._tasks.append(asyncio.create_task(job))

    async def settle(self) -> None:
        tasks, self._tasks = self._tasks, []
        if tasks:
            await asyncio.gather(*tasks)

    async def ingest(self, turns: Iterable[Turn], on_turn: TurnCallback | None = None) -> None:
        """Observe ``turns`` in order. With ``on_turn``, the memory is settled after
        every turn and ``on_turn(memory, turn)`` sees the state right after that turn
        (V4–V6 then index chunks one by one instead of concurrently)."""
        for turn in turns:
            await self.observe(turn)
            if on_turn is not None:
                await self.settle()
                on_turn(self, turn)
        await self.settle()

    # -- read path ----------------------------------------------------------------

    @abstractmethod
    async def build_context(self, question: str, target_agent: str | None = None) -> MemoryContext:
        """Memory handed to ``target_agent`` when the human asks ``question``.

        Public memory is shared, so ``target_agent`` does not change what is
        returned; it is recorded for analysis and reserved for per-agent variants.
        """

    def _check_settled(self) -> None:
        if self._tasks:
            raise RuntimeError(f"{self.name}: call settle() before build_context()")

    def recent(self) -> list[Turn]:
        n = self.config.recent_n
        return list(self._turns[-n:]) if n > 0 else []

    def window_start(self) -> int:
        """Turn number of the first turn inside the recent window."""
        recent = self.recent()
        if recent:
            return recent[0].turn
        return self._turns[-1].turn + 1 if self._turns else 1

    def build_query(self, question: str) -> str:
        if self.config.query_mode == "question":
            return question
        recent = render_turns(self.recent(), numbered=False)
        return f"{recent}\n{HUMAN_SPEAKER}: {question}" if recent else f"{HUMAN_SPEAKER}: {question}"

    def _new_context(self, question: str, target_agent: str | None, **kwargs: Any) -> MemoryContext:
        self._check_settled()
        context = MemoryContext(self.name, query=question, **kwargs)
        context.meta["target_agent"] = target_agent
        context.meta["observed_turns"] = len(self._turns)
        return context

    # -- inspection ---------------------------------------------------------------

    def state(self) -> dict[str, Any]:
        """JSON-serializable snapshot of the derived memory (for inspection)."""
        return {
            "variant": self.name,
            "description": self.description,
            "observed_turns": len(self._turns),
            "last_turn": self._turns[-1].turn if self._turns else None,
            "usage": self.usage.to_dict(),
            "memory": self.memory_state(),
            "log": self.log,
        }

    def memory_state(self) -> dict[str, Any]:
        """Everything the variant currently stores (its long-term memory content)."""
        return {}

    def turn_snapshot(self, benchmark_id: int | None = None) -> dict[str, Any]:
        """Memory content right after the last observed turn (per-turn dumps)."""
        last = self._turns[-1].turn if self._turns else None
        return {
            "benchmark_id": benchmark_id,
            "variant": self.name,
            "turn": last,
            "recent_window_turns": [t.turn for t in self.recent()],
            "memory": self.memory_state(),
            "usage_so_far": self.usage.to_dict(),
        }

    def dump(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.state(), ensure_ascii=False, indent=1), encoding="utf-8")

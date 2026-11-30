"""Public long-term memory: heard lines, chunked and indexed in the background, searched read-only.

Write path (never blocks the show): ``commit`` appends a heard line in O(1); every
``chunk_size`` lines a chunk is handed to one background worker that embeds chunks one at
a time. Embedding is a network call awaited on the event loop, so script generation, TTS
and video carry on while it runs. Failures are logged and the chunk is skipped.

Read path: ``retrieve`` searches only chunks with a line the agents can no longer see
verbatim (``visible`` says which lines are still in the transcript window). With no such
chunk it returns at once without an embedding call. Identical queries share one call, and
a query slower than the timeout yields no memory instead of holding up the show.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from agent.memory.config import MemorySettings
from agent.memory.embedder import Embedder

logger = logging.getLogger(__name__)

LogFn = Callable[..., None]

EMBED_ATTEMPTS = 3
QUERY_CACHE_SIZE = 64


@dataclass(eq=False)
class Record:
    """One heard public line. ``line`` is the transcript line it came from (identity is
    used to tell whether agents still see it verbatim); None when it has none."""

    seq: int
    role: str
    label: str
    text: str
    line: Any = None

    def render(self) -> str:
        return f"{self.label}: {self.text}"


@dataclass(eq=False)
class Chunk:
    number: int
    records: tuple[Record, ...]
    vector: np.ndarray | None = field(default=None, repr=False)

    @property
    def chunk_id(self) -> str:
        return f"chunk-{self.number}"

    def text(self) -> str:
        return "\n".join(r.render() for r in self.records)


@dataclass
class Hit:
    chunk: Chunk
    score: float
    records: list[Record]  # the chunk's lines the agents no longer see


class PublicMemory:
    def __init__(self, settings: MemorySettings, embedder: Embedder, log: LogFn | None = None) -> None:
        self.settings = settings
        self.embedder = embedder
        self._log = log
        self.records: list[Record] = []
        self.chunks: list[Chunk] = []
        self._pending: list[Record] = []
        self._queue: asyncio.Queue[Chunk] | None = None
        self._worker: asyncio.Task | None = None
        self._queries: OrderedDict[str, asyncio.Future[np.ndarray]] = OrderedDict()
        # Last block built for a free floor / human turn; occupied-floor think calls reuse it.
        self.last_block = ""

    # -- write path ----------------------------------------------------------------

    def commit(self, role: str, label: str, text: str, line: Any = None) -> Record | None:
        text = text.strip()
        if not text:
            return None
        record = Record(len(self.records) + 1, role, label, text, line)
        self.records.append(record)
        self._pending.append(record)
        if len(self._pending) >= self.settings.chunk_size:
            chunk = Chunk(len(self.chunks) + 1, tuple(self._pending))
            self._pending = []
            self.chunks.append(chunk)
            self._enqueue(chunk)
        return record

    def _enqueue(self, chunk: Chunk) -> None:
        if self._queue is None:
            self._queue = asyncio.Queue()
        self._queue.put_nowait(chunk)
        if self._worker is None or self._worker.done():
            self._worker = asyncio.get_running_loop().create_task(self._index_worker(), name="memory:index")

    async def _index_worker(self) -> None:
        assert self._queue is not None
        while not self._queue.empty():
            chunk = self._queue.get_nowait()
            started = time.monotonic()
            for attempt in range(1, EMBED_ATTEMPTS + 1):
                try:
                    chunk.vector = (await self.embedder.embed([chunk.text()]))[0]
                    break
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("memory: embedding %s failed (attempt %d): %s", chunk.chunk_id, attempt, exc)
                    if attempt < EMBED_ATTEMPTS:
                        await asyncio.sleep(attempt)
            self._emit(
                "index",
                chunk=chunk.chunk_id,
                lines=[chunk.records[0].seq, chunk.records[-1].seq],
                ok=chunk.vector is not None,
                latency_ms=round(1000 * (time.monotonic() - started)),
            )

    async def drain(self) -> None:
        """Wait for queued chunks to be indexed (tests, shutdown)."""
        while self._worker is not None and not self._worker.done():
            await asyncio.wait({self._worker})

    # -- read path -----------------------------------------------------------------

    def candidates(self, visible: Callable[[Record], bool]) -> list[tuple[Chunk, list[Record]]]:
        """Indexed chunks with at least one line the agents no longer see verbatim."""
        out = []
        for chunk in self.chunks:
            if chunk.vector is None:
                continue
            hidden = [r for r in chunk.records if not visible(r)]
            if hidden:
                out.append((chunk, hidden))
        return out

    async def retrieve(self, query: str, visible: Callable[[Record], bool]) -> list[Hit] | None:
        """Top-k hits for ``query``; [] when nothing is out of sight, None on timeout or error."""
        candidates = self.candidates(visible)
        query = query.strip()
        if not candidates or not query:
            return []
        try:
            vector = await asyncio.wait_for(asyncio.shield(self.query_vector(query)), self.settings.timeout_s)
        except asyncio.TimeoutError:
            self._emit("retrieve_timeout", query=query, timeout_s=self.settings.timeout_s)
            return None
        except Exception as exc:
            logger.warning("memory: query embedding failed: %s", exc)
            return None
        scores = np.stack([chunk.vector for chunk, _ in candidates]) @ vector
        order = np.argsort(-scores, kind="stable")[: self.settings.top_k]
        return [Hit(candidates[i][0], float(scores[i]), candidates[i][1]) for i in order]

    def query_vector(self, query: str) -> asyncio.Future[np.ndarray]:
        """One embedding call per distinct query; later callers share it (also a prefetch)."""
        future = self._queries.get(query)
        if future is not None and not (future.done() and future.exception() is not None):
            self._queries.move_to_end(query)
            return future
        future = asyncio.ensure_future(self._embed_query(query))
        future.add_done_callback(_consume_exception)
        self._queries[query] = future
        while len(self._queries) > QUERY_CACHE_SIZE:
            self._queries.popitem(last=False)
        return future

    async def _embed_query(self, query: str) -> np.ndarray:
        return (await self.embedder.embed([query]))[0]

    def _emit(self, kind: str, **fields: Any) -> None:
        if self._log is None:
            return
        try:
            self._log(kind, **fields)
        except Exception:
            logger.debug("memory log failed", exc_info=True)


def _consume_exception(future: asyncio.Future) -> None:
    if not future.cancelled():
        future.exception()  # retrieved: no "exception was never retrieved" warning


def render_hits(hits: list[Hit]) -> str:
    """Prompt block for the think call ("" when there is nothing to add)."""
    if not hits:
        return ""
    body = "\n\n".join("\n".join(r.render() for r in hit.records) for hit in hits)
    return (
        "Earlier in the show (public memory: lines no longer in the transcript above, "
        "most relevant first):\n"
        f"{body}\n\n"
    )

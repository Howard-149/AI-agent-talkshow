"""V1–V7 public long-term memory variants for offline benchmarking.

| Variant | Long-term memory                    | Indexed text  | Returned to agent        |
|---------|-------------------------------------|---------------|--------------------------|
| v1      | none (recent N only)                | —             | —                        |
| v2      | none (full transcript)              | —             | —                        |
| v3      | one global rolling summary          | —             | latest summary           |
| v4      | raw chunks                          | raw chunk     | raw chunk dialogue       |
| v5      | chunk summaries                     | chunk summary | chunk summary            |
| v6      | chunk summaries -> source chunks    | chunk summary | raw chunk dialogue       |
| v7      | LLM-managed memory entries          | entry content | entry content            |

Every variant also returns the recent N turns verbatim (V2: the whole transcript).
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, field

import numpy as np

from .base import BenchmarkMemory
from .prompts import MEMORY_KINDS, chunk_summary_prompt, memory_manager_prompt, rolling_summary_prompt
from .types import MemoryContext, MemoryItem, Turn, render_turns

# -- shared retrieval pieces --------------------------------------------------------


@dataclass(frozen=True)
class Chunk:
    """Fixed-size, non-overlapping block of turns (boundaries by position)."""

    number: int
    turns: tuple[Turn, ...]

    @property
    def chunk_id(self) -> str:
        return f"chunk-{self.number}"

    @property
    def start(self) -> int:
        return self.turns[0].turn

    @property
    def end(self) -> int:
        return self.turns[-1].turn

    def render(self, numbered: bool = True) -> str:
        return render_turns(self.turns, numbered)


class VectorIndex:
    """Cosine-similarity index over unit vectors; ties resolve by insertion order."""

    def __init__(self) -> None:
        self._vectors: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self._vectors)

    def __contains__(self, key: str) -> bool:
        return key in self._vectors

    def upsert(self, key: str, vector: np.ndarray) -> None:
        self._vectors[key] = vector

    def remove(self, key: str) -> None:
        self._vectors.pop(key, None)

    def search(self, query: np.ndarray, k: int, candidates: set[str] | None = None) -> list[tuple[str, float]]:
        keys = [key for key in self._vectors if candidates is None or key in candidates]
        if not keys or k <= 0:
            return []
        scores = np.stack([self._vectors[key] for key in keys]) @ query
        order = np.argsort(-scores, kind="stable")[:k]
        return [(keys[i], float(scores[i])) for i in order]


# -- V1 / V2: no long-term memory ----------------------------------------------------


class V1RecentWindow(BenchmarkMemory):
    name = "v1"
    description = "Recent N turns only (lower bound)."

    async def build_context(self, question: str, target_agent: str | None = None) -> MemoryContext:
        return self._new_context(question, target_agent, recent=self.recent())

    def memory_state(self) -> dict:
        return {"recent_window": [t.render() for t in self.recent()]}


class V2FullTranscript(BenchmarkMemory):
    name = "v2"
    description = "Whole transcript verbatim (upper bound)."

    async def build_context(self, question: str, target_agent: str | None = None) -> MemoryContext:
        return self._new_context(question, target_agent, recent=list(self.turns))

    def memory_state(self) -> dict:
        return {"transcript": [t.render() for t in self._turns]}


# -- V3: rolling summary ---------------------------------------------------------------


class V3RollingSummary(BenchmarkMemory):
    name = "v3"
    description = "One global rolling summary, rewritten every batch of turns; no retrieval."
    needs_clients = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.summary = ""
        self.summarized_upto = 0  # number of observed turns folded into the summary

    async def on_observe(self, turn: Turn) -> None:
        if len(self._turns) - self.summarized_upto < self.config.rolling_summary_batch:
            return
        batch = self._turns[self.summarized_upto:]
        prompt = rolling_summary_prompt(self.summary, batch, self.config.rolling_summary_max_words)
        updated = await self.clients.llm.complete(prompt, usage=self.usage)
        if not updated:
            raise RuntimeError(f"v3: empty rolling summary at turn {turn.turn}")
        self.summary = updated  # replace, never append
        self.summarized_upto = len(self._turns)
        self.log.append({"op": "rolling_summary", "upto_turn": turn.turn, "words": len(updated.split())})

    async def build_context(self, question: str, target_agent: str | None = None) -> MemoryContext:
        context = self._new_context(
            question,
            target_agent,
            recent=self.recent(),
            summary=self.summary or None,
            summary_turns=[t.turn for t in self._turns[: self.summarized_upto]],
        )
        context.meta["summary_words"] = len(self.summary.split())
        return context

    def memory_state(self) -> dict:
        return {
            "summary": self.summary,
            "summarized_through_turn": self._turns[self.summarized_upto - 1].turn if self.summarized_upto else None,
            "not_yet_summarized_turns": [t.turn for t in self._turns[self.summarized_upto:]],
        }


# -- V4–V6: chunk retrieval ------------------------------------------------------------


class ChunkRetrievalMemory(BenchmarkMemory):
    """Shared chunking + Top-K search. Subclasses pick the indexed text and the
    text returned for a hit."""

    needs_clients = True
    retrieved_label = "Retrieved earlier conversation"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.chunks: dict[str, Chunk] = {}
        self.index = VectorIndex()

    async def on_observe(self, turn: Turn) -> None:
        size = self.config.chunk_size
        if len(self._turns) % size:
            return
        chunk = Chunk(len(self._turns) // size - 1, tuple(self._turns[-size:]))
        self.chunks[chunk.chunk_id] = chunk
        # A chunk's index entry depends only on its own turns, so chunks are built concurrently.
        self.spawn(self._index_chunk(chunk))

    async def _index_chunk(self, chunk: Chunk) -> None:
        text = await self.index_text(chunk)
        self.index.upsert(chunk.chunk_id, await self.clients.embedder.embed_one(text, self.usage))

    @abstractmethod
    async def index_text(self, chunk: Chunk) -> str: ...

    @abstractmethod
    def render_hit(self, chunk: Chunk, window_start: int) -> str: ...

    def chunk_state(self, chunk: Chunk) -> dict:
        """Stored content of one chunk; subclasses add what they keep."""
        return {}

    def memory_state(self) -> dict:
        return {
            "chunks": [
                {"id": cid, "turns": [c.start, c.end], "indexed": cid in self.index, **self.chunk_state(c)}
                for cid, c in self.chunks.items()
            ]
        }

    @staticmethod
    def raw_before_window(chunk: Chunk, window_start: int) -> str:
        """Original dialogue of ``chunk`` minus turns already in the recent window."""
        return render_turns([t for t in chunk.turns if t.turn < window_start])

    async def build_context(self, question: str, target_agent: str | None = None) -> MemoryContext:
        window_start = self.window_start()
        context = self._new_context(
            question, target_agent, recent=self.recent(), retrieved_label=self.retrieved_label
        )
        # Chunks entirely inside the recent window would only duplicate it.
        candidates = {cid for cid, c in self.chunks.items() if c.start < window_start and cid in self.index}
        if candidates:
            query = await self.clients.embedder.embed_one(self.build_query(question), self.usage)
            for cid, score in self.index.search(query, self.config.top_k, candidates):
                chunk = self.chunks[cid]
                context.retrieved.append(
                    MemoryItem(
                        cid,
                        self.render_hit(chunk, window_start),
                        round(score, 4),
                        [t.turn for t in chunk.turns if t.turn < window_start],
                    )
                )
        context.meta["chunk_count"] = len(self.chunks)
        return context


class V4RawChunks(ChunkRetrievalMemory):
    name = "v4"
    description = "Embed raw chunks; return Top-K raw chunk dialogue."

    async def index_text(self, chunk: Chunk) -> str:
        return chunk.render(numbered=False)

    def chunk_state(self, chunk: Chunk) -> dict:
        return {"text": chunk.render()}

    def render_hit(self, chunk: Chunk, window_start: int) -> str:
        return self.raw_before_window(chunk, window_start)


class SummaryChunkMemory(ChunkRetrievalMemory):
    """Indexes LLM chunk summaries (written once, never revised). V5 and V6 share
    prompts and cache, so their summaries and rankings are identical."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.summaries: dict[str, str] = {}

    async def index_text(self, chunk: Chunk) -> str:
        prompt = chunk_summary_prompt(
            list(chunk.turns), self.config.chunk_summary_min_words, self.config.chunk_summary_max_words
        )
        summary = await self.clients.llm.complete(prompt, usage=self.usage)
        if not summary:
            raise RuntimeError(f"{self.name}: empty summary for {chunk.chunk_id}")
        self.summaries[chunk.chunk_id] = summary
        return summary

    def chunk_state(self, chunk: Chunk) -> dict:
        return {"summary": self.summaries.get(chunk.chunk_id)}


class V5SummaryChunks(SummaryChunkMemory):
    name = "v5"
    description = "Embed chunk summaries; return Top-K summaries."
    retrieved_label = "Retrieved summaries of earlier conversation"

    def render_hit(self, chunk: Chunk, window_start: int) -> str:
        return f"(turns #{chunk.start}-#{chunk.end}) {self.summaries[chunk.chunk_id]}"


class V6SummaryToRaw(SummaryChunkMemory):
    name = "v6"
    description = "Search the V5 summary index; return the source chunks' raw dialogue."

    def render_hit(self, chunk: Chunk, window_start: int) -> str:
        return self.raw_before_window(chunk, window_start)

    def chunk_state(self, chunk: Chunk) -> dict:
        return {**super().chunk_state(chunk), "text": chunk.render()}


# -- V7: LLM-managed memory entries ----------------------------------------------------


@dataclass
class MemoryEntry:
    entry_id: str
    kind: str
    content: str
    sources: set[int] = field(default_factory=set)

    def to_prompt(self) -> dict:
        return {
            "id": self.entry_id,
            "kind": self.kind,
            "content": self.content,
            "source_utterances": sorted(self.sources),
        }


def _kind(value: object, default: str = "other") -> str:
    return value if value in MEMORY_KINDS else default


def _sources(value: object) -> set[int]:
    if not isinstance(value, list):
        return set()
    out: set[int] = set()
    for v in value:
        if isinstance(v, (int, float)):
            out.add(int(v))
        elif isinstance(v, str) and v.strip().lstrip("#").isdigit():
            out.add(int(v.strip().lstrip("#")))
    return out


class V7ManagedEntries(BenchmarkMemory):
    name = "v7"
    description = "LLM memory manager maintains entries via ADD/UPDATE/MERGE/DELETE; Top-K entries."
    needs_clients = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.entries: dict[str, MemoryEntry] = {}
        self.index = VectorIndex()
        self.processed_upto = 0  # number of observed turns seen by the manager
        self._next_id = 1

    async def on_observe(self, turn: Turn) -> None:
        if len(self._turns) - self.processed_upto < self.config.manager_batch:
            return
        batch = self._turns[self.processed_upto:]
        prompt = memory_manager_prompt([e.to_prompt() for e in self.entries.values()], batch)
        result = await self.clients.llm.complete_json(prompt, usage=self.usage)
        operations = result.get("operations", [])
        valid_sources = {t.turn for t in self._turns}
        changed: set[str] = set()
        applied: list[dict] = []
        for op in operations if isinstance(operations, list) else []:
            if isinstance(op, dict) and (record := self._apply(op, valid_sources, changed)):
                applied.append(record)
        live = [eid for eid in changed if eid in self.entries]
        if live:
            vectors = await self.clients.embedder.embed([self.entries[e].content for e in live], self.usage)
            for eid, vector in zip(live, vectors):
                self.index.upsert(eid, vector)
        self.processed_upto = len(self._turns)
        self.log.append(
            {
                "op": "memory_operations",
                "upto_turn": turn.turn,
                "operations": applied or [{"op": "NO_OP"}],
                "dropped": len(operations) - len(applied) if isinstance(operations, list) else None,
                "entry_count": len(self.entries),
            }
        )

    def _new_id(self) -> str:
        entry_id = f"mem-{self._next_id}"
        self._next_id += 1
        return entry_id

    def _delete(self, entry_id: str) -> None:
        self.entries.pop(entry_id, None)
        self.index.remove(entry_id)

    def _apply(self, op: dict, valid_sources: set[int], changed: set[str]) -> dict | None:
        """Apply one manager operation; invalid operations are dropped (None)."""
        kind = str(op.get("op", "")).upper()
        content = str(op.get("content", "")).strip()
        if kind == "ADD" and content:
            entry = MemoryEntry(
                self._new_id(), _kind(op.get("kind")), content,
                _sources(op.get("source_utterances")) & valid_sources,
            )
            self.entries[entry.entry_id] = entry
            changed.add(entry.entry_id)
            return {"op": "ADD", "id": entry.entry_id}
        if kind == "UPDATE" and content and (entry := self.entries.get(str(op.get("id")))):
            entry.content = content
            entry.kind = _kind(op.get("kind"), entry.kind)
            entry.sources |= _sources(op.get("source_utterances")) & valid_sources
            changed.add(entry.entry_id)
            return {"op": "UPDATE", "id": entry.entry_id}
        if kind == "MERGE" and content:
            ids = list(dict.fromkeys(str(i) for i in op.get("ids", []) if str(i) in self.entries))
            if len(ids) < 2:
                return None
            merged = MemoryEntry(
                self._new_id(),
                _kind(op.get("kind"), self.entries[ids[0]].kind),
                content,
                set().union(*(self.entries[i].sources for i in ids)),
            )
            for i in ids:
                self._delete(i)
                changed.discard(i)
            self.entries[merged.entry_id] = merged
            changed.add(merged.entry_id)
            return {"op": "MERGE", "ids": ids, "id": merged.entry_id}
        if kind == "DELETE" and str(op.get("id")) in self.entries:
            self._delete(str(op.get("id")))
            return {"op": "DELETE", "id": str(op.get("id"))}
        if kind == "NO_OP":
            return {"op": "NO_OP"}
        return None

    async def build_context(self, question: str, target_agent: str | None = None) -> MemoryContext:
        window_start = self.window_start()
        context = self._new_context(
            question, target_agent, recent=self.recent(), retrieved_label="Retrieved memory entries"
        )
        # Skip entries grounded only in turns the agent already sees verbatim.
        candidates = {
            eid for eid, e in self.entries.items()
            if eid in self.index and (not e.sources or min(e.sources) < window_start)
        }
        if candidates:
            query = await self.clients.embedder.embed_one(self.build_query(question), self.usage)
            for eid, score in self.index.search(query, self.config.top_k, candidates):
                entry = self.entries[eid]
                context.retrieved.append(
                    MemoryItem(eid, f"[{entry.kind}] {entry.content}", round(score, 4), sorted(entry.sources))
                )
        context.meta["entry_count"] = len(self.entries)
        return context

    def memory_state(self) -> dict:
        return {
            "processed_through_turn": self._turns[self.processed_upto - 1].turn if self.processed_upto else None,
            "entries": [e.to_prompt() for e in self.entries.values()],
        }


VARIANTS: dict[str, type[BenchmarkMemory]] = {
    cls.name: cls
    for cls in (
        V1RecentWindow,
        V2FullTranscript,
        V3RollingSummary,
        V4RawChunks,
        V5SummaryChunks,
        V6SummaryToRaw,
        V7ManagedEntries,
    )
}

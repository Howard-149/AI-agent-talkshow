"""Public long-term memory for the Think & Action show (``TALKSHOW_PUBLIC_MEMORY=1``; off by default).

The agents keep their transcript window (``ShowHistory``, last ``TALKSHOW_HISTORY_MAX_LINES``
lines) exactly as before. Memory only adds, to each think prompt, the earlier lines that
have dropped out of that window and are most relevant to the latest line.

* **Write only what the audience heard.** A line is committed when it has actually played
  (a cut line: only the delivered part), a human line when its transcript is in. Script
  written ahead of playback, and rolled back on a barge-in, never reaches memory, so memory
  needs no rollback. Backchannels and procedural host lines are not committed.
* **Never block the show.** Committing is O(1); embedding runs on one background task.
  Retrieval is read-only (safe for speculation on a partial human turn), skipped when no
  line is out of the window, shared across listeners, and dropped after a short timeout.
* **Fail open.** Any memory error leaves the prompt as it would be without memory.

Hooks used by the rest of the agent (each a no-op when memory is off):

    attach_public_memory(data, consumer)   session setup
    on_human_line(data, line)              a human transcript entered the transcript
    prefetch_memory(data, speaker, text)   a line's text is known (before it is disclosed)
    think_memory_block(data, ...)          prompt block for one think call
"""

from __future__ import annotations

import logging
from typing import Any

from agent.memory.config import MemorySettings, public_memory_enabled
from agent.memory.embedder import HttpEmbedder
from agent.memory.query import build_query, previous_line_text
from agent.memory.store import PublicMemory, Record, render_hits

logger = logging.getLogger(__name__)


def get_public_memory(data: Any) -> PublicMemory | None:
    memory = getattr(data, "public_memory", None)
    return memory if isinstance(memory, PublicMemory) else None  # (test doubles: a Mock is not memory)


# -- setup ----------------------------------------------------------------------------


def attach_public_memory(data: Any, consumer: Any) -> PublicMemory | None:
    """Create the session's memory and have ``consumer`` report heard lines to it."""
    if not public_memory_enabled():
        return None
    memory = get_public_memory(data)
    if memory is None:
        settings = MemorySettings.from_env()
        if not settings.embed_api_key and "api.openai.com" in settings.embed_base_url:
            logger.warning("TALKSHOW_PUBLIC_MEMORY=1 but no embedding API key: public memory off")
            return None
        embedder = HttpEmbedder(settings.embed_base_url, settings.embed_model, settings.embed_api_key)
        memory = PublicMemory(settings, embedder, log=_logger_for(data))
        data.public_memory = memory
        logger.info(
            "public memory on: model=%s chunk=%d top_k=%d min_query_words=%d timeout=%.2fs",
            settings.embed_model, settings.chunk_size, settings.top_k,
            settings.min_query_words, settings.timeout_s,
        )
    if hasattr(consumer, "on_heard"):
        consumer.on_heard = lambda cue, chars: on_line_heard(data, cue, chars)
    return memory


def _logger_for(data: Any):
    def log(kind: str, **fields: Any) -> None:
        client = getattr(getattr(data, "runtime", None), "gemma_client", None)
        if client is not None:
            client.log_text_only_event("memory", kind, **fields)

    return log


# -- write path -----------------------------------------------------------------------


def _label(role: str, text: str, line: Any) -> str:
    from agent.show.show_history import HistoryLine, _line_label, _speaker_label

    if line is None:
        line = HistoryLine(role_id=role, speaker=_speaker_label(role), text=text)
    return _line_label(line)


def on_line_heard(data: Any, cue: Any, chars: int) -> None:
    """A speech consumer delivered ``cue.text[:chars]`` to the audience."""
    memory = get_public_memory(data)
    if memory is None or chars <= 0 or getattr(cue, "memory_committed", False):
        return
    cue.memory_committed = True
    mark = getattr(cue, "mark", None)
    line = getattr(mark, "line", None)
    if (line is not None and line.procedural) or (line is None and cue.canned):
        return
    text = cue.text[:chars].strip()
    try:
        memory.commit(cue.role, _label(cue.role, text, line), text, line)
    except Exception:
        logger.exception("memory: commit failed role=%s", cue.role)


def on_human_line(data: Any, line: Any) -> None:
    """A human transcript was added to the transcript (heard by definition)."""
    memory = get_public_memory(data)
    if memory is None or line is None:
        return
    try:
        memory.commit("human", _label("human", line.text, line), line.text, line)
    except Exception:
        logger.exception("memory: commit of a human line failed")


# -- read path ------------------------------------------------------------------------


def _visible(data: Any, memory: PublicMemory):
    lines = list(getattr(getattr(data, "show_history", None), "lines", None) or [])
    window = {id(line) for line in lines}
    latest = len(memory.records)

    def visible(record: Record) -> bool:
        if record.line is not None:
            return id(record.line) in window
        return latest - record.seq < len(lines)

    return visible, lines


def _query(memory: PublicMemory, lines: list[Any], speaker: str, latest: str) -> str:
    previous = previous_line_text(lines, speaker, latest)
    return build_query(latest, previous, memory.settings.min_query_words)


def prefetch_memory(data: Any, speaker: str, text: str) -> None:
    """Start the query embedding for a line whose text is known before it is disclosed,
    so the free-floor think at its end finds the retrieval done."""
    memory = get_public_memory(data)
    if memory is None or not text.strip():
        return
    try:
        visible, lines = _visible(data, memory)
        if memory.candidates(visible):
            memory.query_vector(_query(memory, lines, speaker, text))
    except Exception:
        logger.debug("memory: prefetch failed", exc_info=True)


async def think_memory_block(
    data: Any, *, role: str, speaker: str, visible_text: str, floor_state: str
) -> str:
    """Memory block for one think call ("" without memory, or nothing to add).

    Free floor / human turn: retrieve with the latest line. Occupied floor (a line is
    being disclosed): reuse the last block, so interval-by-interval thinking adds no call.
    """
    memory = get_public_memory(data)
    if memory is None:
        return ""
    if floor_state == "occupied":
        return memory.last_block
    try:
        visible, lines = _visible(data, memory)
        query = _query(memory, lines, speaker, visible_text)
        hits = await memory.retrieve(query, visible)
    except Exception:
        logger.exception("memory: retrieval failed")
        return ""
    if hits is None:  # timed out or failed: no memory this time
        return ""
    block = render_hits(hits)
    memory.last_block = block
    if hits and query != getattr(memory, "_logged_query", None):
        memory._logged_query = query
        memory._emit(
            "retrieve",
            query=query,
            for_role=role,
            hits=[
                {"chunk": h.chunk.chunk_id, "score": round(h.score, 4), "lines": [r.seq for r in h.records]}
                for h in hits
            ],
            committed=len(memory.records),
        )
    return block


__all__ = [
    "MemorySettings",
    "PublicMemory",
    "attach_public_memory",
    "get_public_memory",
    "on_human_line",
    "on_line_heard",
    "prefetch_memory",
    "public_memory_enabled",
    "think_memory_block",
]

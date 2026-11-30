"""Transcript turns and the memory context returned at a question point."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Turn:
    """One public transcript line. ``turn`` is the benchmark's 1-based turn number,
    the same numbering as ``evidence_turns`` in the question files."""

    turn: int
    speaker: str
    role: str
    text: str
    interrupted_by: str | None = None

    def render(self, numbered: bool = True) -> str:
        text = self.text
        if self.interrupted_by:
            text = f"{text} [interrupted by {self.interrupted_by}]"
        line = f"{self.speaker} ({self.role}): {text}"
        return f"[#{self.turn}] {line}" if numbered else line


def render_turns(turns: list[Turn] | tuple[Turn, ...], numbered: bool = True) -> str:
    return "\n".join(t.render(numbered) for t in turns)


@dataclass
class MemoryItem:
    """A retrieved long-term memory item as shown to the answering agent."""

    source_id: str
    content: str
    score: float | None = None
    turns: list[int] = field(default_factory=list)  # provenance (turn numbers)


@dataclass
class MemoryContext:
    """What a memory variant hands to the answering agent for one question."""

    variant: str
    query: str = ""
    recent: list[Turn] = field(default_factory=list)
    summary: str | None = None
    summary_turns: list[int] = field(default_factory=list)  # turns folded into ``summary``
    retrieved: list[MemoryItem] = field(default_factory=list)
    retrieved_label: str = "Retrieved memory"
    meta: dict[str, Any] = field(default_factory=dict)

    # -- rendering ----------------------------------------------------------------

    def render_long_term(self) -> str:
        sections: list[str] = []
        if self.summary:
            sections.append(f"## Summary of earlier conversation\n{self.summary}")
        if self.retrieved:
            body = "\n\n".join(f"<{m.source_id}>\n{m.content}" for m in self.retrieved)
            sections.append(f"## {self.retrieved_label}\n{body}")
        return "\n\n".join(sections)

    def render(self) -> str:
        """Long-term block first, then the verbatim recent window (the layout the answering agent sees)."""
        sections = [s for s in (self.render_long_term(),) if s]
        if self.recent:
            sections.append(f"## Conversation history\n{render_turns(self.recent)}")
        return "\n\n".join(sections)

    # -- provenance ---------------------------------------------------------------

    @property
    def recent_turns(self) -> list[int]:
        return [t.turn for t in self.recent]

    @property
    def retrieved_turns(self) -> list[int]:
        return sorted({n for m in self.retrieved for n in m.turns})

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "query": self.query,
            "recent_turns": self.recent_turns,
            "retrieved_turns": self.retrieved_turns,
            "summary": self.summary,
            "summary_turns": [self.summary_turns[0], self.summary_turns[-1]] if self.summary_turns else [],
            "retrieved": [
                {"source_id": m.source_id, "score": m.score, "turns": m.turns, "content": m.content}
                for m in self.retrieved
            ],
            "meta": self.meta,
            "rendered": self.render(),
        }

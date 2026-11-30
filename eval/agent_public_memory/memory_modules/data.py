"""Load benchmark transcripts and their inserted questions."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import EXPERIMENTS_DIR
from .types import Turn

BENCHMARK_DIR = EXPERIMENTS_DIR / "benchmark"


@dataclass
class BenchmarkItem:
    benchmark_id: int
    topic: str
    conversation_path: Path
    turns: list[Turn]
    questions: list[dict[str, Any]] = field(default_factory=list)

    def turns_upto(self, insertion_turn: int) -> list[Turn]:
        """Transcript the system has heard when a question is inserted after ``insertion_turn``."""
        return [t for t in self.turns if t.turn <= insertion_turn]

    def questions_by_insertion(self) -> list[tuple[int, list[dict[str, Any]]]]:
        groups: dict[int, list[dict[str, Any]]] = {}
        for q in self.questions:
            groups.setdefault(int(q["insertion_turn"]), []).append(q)
        return sorted(groups.items())


def load_turns(path: Path) -> list[Turn]:
    turns: list[Turn] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            turns.append(
                Turn(
                    turn=int(row["turn"]),
                    speaker=row["speaker"],
                    role=row["role"],
                    text=row["text"].strip(),
                    interrupted_by=row.get("interrupted_by") if row.get("interrupted") else None,
                )
            )
    return turns


def load_item(question_file: Path) -> BenchmarkItem:
    spec = json.loads(question_file.read_text(encoding="utf-8"))
    matches = sorted(question_file.parent.glob(spec["conversation_file"]))
    if len(matches) != 1:
        raise FileNotFoundError(f"{question_file}: conversation_file matched {matches}")
    turns = load_turns(matches[0])
    if len(turns) != spec.get("transcript_turn_count", len(turns)):
        raise ValueError(f"{matches[0]}: {len(turns)} turns, expected {spec['transcript_turn_count']}")
    return BenchmarkItem(int(spec["benchmark_id"]), spec["topic"], matches[0], turns, spec["questions"])


def load_benchmark(ids: list[int] | None = None, root: Path = BENCHMARK_DIR) -> list[BenchmarkItem]:
    files = sorted((root / "questions").glob("*.json"), key=lambda p: int(p.stem))
    if ids:
        wanted = set(ids)
        files = [f for f in files if int(f.stem) in wanted]
        missing = wanted - {int(f.stem) for f in files}
        if missing:
            raise FileNotFoundError(f"no question files for benchmark ids {sorted(missing)}")
    return [load_item(f) for f in files]

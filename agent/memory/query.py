"""Retrieval query: the latest line; a short one gets the line before it prepended.

Offline (memory-experiments) the query that worked was the latest utterance alone; adding
the recent window to it drowned the question (score 82.8 -> 53.0). A very short latest line
("Ryan, what do you think?") carries little to search with, so below ``min_words`` the
previous substantive line is put in front of it.
"""

from __future__ import annotations

from typing import Any

# Backchannels ("Mm-hmm", "Right, exactly") are transcript lines too; never use them as context.
_BACKCHANNEL_MAX_WORDS = 3


def word_count(text: str) -> int:
    return len(text.split())


def _clean(text: str) -> str:
    """Transcript lines may still carry speech control tags ([next]: ...); the spoken text does not."""
    from agent.floor.floor_parser import strip_speech_control_tags

    return strip_speech_control_tags(text or "").strip()


def previous_line_text(lines: list[Any], speaker: str, latest: str) -> str:
    """Text of the substantive line before ``latest`` (by ``speaker``) in the transcript.

    ``latest`` is found from the end (it may already be in the transcript, or not yet, as
    for a partial human turn); backchannels and procedural host lines are skipped.
    """
    latest = _clean(latest)
    end = len(lines)
    for i in range(len(lines) - 1, -1, -1):
        line = lines[i]
        if line.role_id == speaker and _clean(line.text) == latest:
            end = i
            break
    for line in reversed(lines[:end]):
        text = _clean(line.text)
        if getattr(line, "procedural", False) or word_count(text) <= _BACKCHANNEL_MAX_WORDS:
            continue
        if text == latest:
            continue
        return text
    return ""


def build_query(latest: str, previous: str, min_words: int) -> str:
    latest = latest.strip()
    if previous and word_count(latest) < min_words:
        return f"{previous.strip()}\n{latest}".strip()
    return latest

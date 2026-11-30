"""Shared show transcript (Human guest ≠ Amy) for all panelist prompts."""

from __future__ import annotations

import re

import logging
import os
from dataclasses import dataclass, field
from typing import Any

from agent.config import load_persona_name

logger = logging.getLogger(__name__)

HUMAN_LABEL = "Human guest"

# The human's display name (their LiveKit participant name), set when the session
# opens. One job per process, so this is the show's human.
_human_name: str | None = None


def set_human_name(name: str | None) -> None:
    global _human_name
    _human_name = (name or "").strip() or None


def name_room_human(room: object) -> str | None:
    """Take the show's human name from the room: the first remote that is neither the
    agent nor a ghost recording page, if they joined with a name of their own."""
    from agent.locale.viewer_locales import remote_humans
    from agent.session.ghost_flags import is_ghost_viewer

    for participant in remote_humans(room):
        if is_ghost_viewer(participant):
            continue
        name = str(getattr(participant, "name", "") or "").strip()
        identity = str(getattr(participant, "identity", "") or "")
        if name and name != identity and name.casefold() not in {"guest", "human guest"}:
            set_human_name(name)
            return name
        break
    set_human_name(None)
    return None


def human_name() -> str:
    """What to call the human on screen: their name, else "Human guest"."""
    return _human_name or HUMAN_LABEL


def human_name_note() -> str:
    """Prompt line naming the human, so a line can address them before they spoke."""
    if not _human_name:
        return ("The human guest has not given a name: address them as \"you\" (or \"our guest\"), never as "
                "\"Human guest\".\n")
    return f"The human guest is {_human_name}; address them as {_human_name}, never as 'Guest'.\n"


def asks_human(text: str) -> bool:
    """A line that asks the named human guest a question ("Howard, what drew you…?")."""
    import re

    if not _human_name or not text.rstrip().endswith("?"):
        return False
    return re.search(rf"\b{re.escape(_human_name)}\b", text) is not None


def names_human(text: str) -> bool:
    """A line that names the human guest ("Howard, I'd love to hear you on that."), question or not."""
    import re

    return bool(_human_name) and re.search(rf"\b{re.escape(_human_name)}\b", text or "") is not None


def unanswered_human_calls(lines: list[Any], host_role: str) -> int:
    """Host lines that named the human guest since the human last spoke."""
    count = 0
    for line in reversed(lines):
        if line.role_id == "human":
            break
        if line.role_id == host_role and names_human(line.text):
            count += 1
    return count


_LABEL_VOCATIVE = re.compile(r"(^|(?<=[.!?]\s))\[?\s*(?:the\s+)?human\s+guest\s*\]?\s*[,:\u2014-]\s*(\w)",
                             re.IGNORECASE)
_LABEL_ANY = re.compile(r"\[\s*(?:the\s+)?human\s+guest\s*\]|\b(?:the\s+)?human\s+guest\b", re.IGNORECASE)


def scrub_human_label(text: str | None) -> str | None:
    """A spoken line never says the internal label "Human guest" when the guest has no name: "Human guest, does
    that work?" becomes "Does that work?" and any other mention becomes "our guest". Unchanged when the guest has a
    name (the prompt then asks for the name)."""
    if not text or _human_name:
        return text
    text = _LABEL_VOCATIVE.sub(lambda m: m.group(1) + m.group(2).upper(), text)
    return _LABEL_ANY.sub("our guest", text)


_STAGE_LEAD = re.compile(r"(^|(?<=[.!?]))\s*\[[^\[\]]{1,40}\]\s*[,:\u2014-]?\s*")
_STAGE = re.compile(r"\s*\[[^\[\]]{1,40}\]\s*")


def strip_stage_directions(text: str | None) -> str | None:
    """A spoken line without bracketed stage directions or placeholders ("[to the guest]", "[laughs]", "[Guest],"):
    short square-bracket asides are dropped with a comma that follows them, the spacing is repaired, and a sentence
    that now starts lower case is capitalised."""
    if not text or "[" not in text:
        return text
    out = _STAGE_LEAD.sub(" ", text)  # a placeholder that opens a sentence takes its comma with it
    out = _STAGE.sub(" ", out)
    out = re.sub(r"\s+([,.!?;:])", r"\1", out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    out = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), out)
    return out


def human_label() -> str:
    """The human in transcripts and prompts: "Howard (human guest)", else "Human guest"."""
    return f"{_human_name} (human guest)" if _human_name else HUMAN_LABEL


@dataclass
class HistoryLine:
    role_id: str  # human | host | guest | commentator
    speaker: str
    text: str
    # Canned procedural host line ("Floor's open.", "Amy, you're up.") — kept in the
    # transcript but skipped when working out who a line is replying to.
    procedural: bool = False


@dataclass
class ShowHistory:
    lines: list[HistoryLine] = field(default_factory=list)

    def append(
        self,
        role_id: str,
        text: str,
        *,
        speaker: str | None = None,
        procedural: bool = False,
    ) -> None:
        text = text.strip()
        if not text:
            return
        label = speaker or _speaker_label(role_id)
        self.lines.append(
            HistoryLine(role_id=role_id, speaker=label, text=text, procedural=procedural)
        )
        self._trim()
        logger.debug("history +%s (%d lines)", label, len(self.lines))

    def _trim(self) -> None:
        max_lines = int(os.environ.get("TALKSHOW_HISTORY_MAX_LINES", "48"))
        if len(self.lines) > max_lines:
            self.lines = self.lines[-max_lines:]

    def latest_human_text(self) -> str:
        for line in reversed(self.lines):
            if line.role_id == "human":
                return line.text
        return ""

    def role_has_spoken(self, role_id: str) -> bool:
        return any(line.role_id == role_id for line in self.lines)

    def prior_messages(self, perspective: str | None = None) -> list[dict[str, Any]]:
        """All lines so far as chat messages, fed to Gemma before the current turn.

        ``perspective`` = the role about to speak. Its own earlier lines become
        unlabelled ``assistant`` turns; everyone else's lines become labelled
        ``user`` turns ("Ryan (Commentator): …"). Consecutive same-role messages
        are merged so turns alternate. Without a perspective (or with
        ``TALKSHOW_HISTORY_FORMAT=legacy``) every AI line is a labelled
        ``assistant`` turn — which led models to answer *as* another panelist
        ("Amy (Guest): …") and to copy the label prefix.
        """
        legacy = os.environ.get("TALKSHOW_HISTORY_FORMAT", "").strip().lower() == "legacy"
        if perspective is None or legacy:
            return self._legacy_messages()

        msgs: list[dict[str, Any]] = []
        for line in self.lines:
            if line.role_id == perspective:
                role, content = "assistant", line.text
            else:
                role, content = "user", f"{_line_label(line)}: {line.text}"
            if msgs and msgs[-1]["role"] == role:
                msgs[-1]["content"] += "\n" + content
            else:
                msgs.append({"role": role, "content": content})
        return msgs

    def _legacy_messages(self) -> list[dict[str, Any]]:
        msgs: list[dict[str, Any]] = []
        for line in self.lines:
            if line.role_id == "human":
                msgs.append({"role": "user", "content": f"{human_label()}: {line.text}"})
            else:
                msgs.append({"role": "assistant", "content": f"{_line_label(line)}: {line.text}"})
        return msgs


def _line_label(line: HistoryLine) -> str:
    """Transcript label: "Human guest", "Claire (host)", "Ryan (Commentator)"."""
    if line.role_id == "human":
        return human_label()
    if line.role_id == "host":
        return f"{line.speaker} (host)"
    from agent.panel.panel_context import role_label

    return f"{line.speaker} ({role_label(line.role_id)})"


def _speaker_label(role_id: str) -> str:
    if role_id == "human":
        return human_label()
    return load_persona_name(role_id)


def _schedule_appraisal(data: object, speaker: str, text: str) -> None:
    """Every spoken line passes here — speaker relaxes, listeners appraise (PAD)."""
    from agent.emotion.appraisal import on_utterance

    try:
        on_utterance(data, speaker, text)  # type: ignore[arg-type]
    except Exception:
        logger.exception("pad appraisal scheduling failed speaker=%s", speaker)


def append_human(data: object, text: str, *, appraise: bool = True) -> None:
    from agent.data import TalkShowData

    if isinstance(data, TalkShowData):
        data.show_history.append("human", text)
        if data.public_memory is not None and text.strip():  # appended: it is the last line
            from agent.memory import on_human_line

            on_human_line(data, data.show_history.lines[-1])
        if appraise:
            _schedule_appraisal(data, "human", text)


def append_role(
    data: object,
    role_id: str,
    text: str,
    *,
    appraise: bool = True,
    procedural: bool | None = None,
) -> None:
    """Record a spoken line.

    ``appraise`` runs the legacy background appraisal hook (non-graph turn modes);
    the show graph appraises lines itself and passes ``appraise=False``.
    ``procedural`` marks canned host lines ("Floor's open.") — defaults to
    ``not appraise`` for legacy callers.
    """
    from agent.data import TalkShowData

    if isinstance(data, TalkShowData):
        is_procedural = (not appraise) if procedural is None else procedural
        data.show_history.append(role_id, text, procedural=is_procedural)
        if appraise:
            _schedule_appraisal(data, role_id, text)

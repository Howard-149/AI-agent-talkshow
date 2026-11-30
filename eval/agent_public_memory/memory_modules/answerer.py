"""The answering agent: the only step where an agent "thinks".

Identical for every memory variant: the target panelist's persona, the topic, the
variant's memory context, and the human question. Only ``MemoryContext`` differs.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from .clients import NeutralLLM, Usage
from .types import MemoryContext, Turn

REPO_ROOT = Path(__file__).resolve().parents[3]
PERSONA_DIR = REPO_ROOT / "config" / "personas"
HUMAN_SPEAKER = "Human guest"


@dataclass(frozen=True)
class AnswerConfig:
    model: str | None = None  # None -> the memory LLM model
    max_words: int = 150


@lru_cache(maxsize=None)
def persona_personalities() -> dict[str, str]:
    """Speaker name -> personality text from ``config/personas/*.yaml``."""
    out: dict[str, str] = {}
    for path in sorted(PERSONA_DIR.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        name = str(data.get("name") or path.stem)
        personality = str(data.get("personality") or data.get("panel_voice") or "").strip()
        if personality:
            out[name] = personality
    return out


def answer_system_prompt(
    target_agent: str, topic: str, host: str | None, others: list[str], max_words: int
) -> str:
    personality = persona_personalities().get(target_agent, f"You are {target_agent}, a panelist on the show.")
    cast = []
    if host:
        cast.append(f"the host is {host}")
    if others:
        cast.append(f"the other panelist{'s are' if len(others) > 1 else ' is'} {', '.join(others)}")
    cast_line = f" On the show, {' and '.join(cast)}." if cast else ""
    return f"""{personality}

You are {target_agent}, a panelist on a live talk show about "{topic}".{cast_line}
A human guest has just addressed a question to you. Answer them out loud, in character.

The show memory in the user message is everything you remember about the conversation so far.

Rules:
- Plain spoken English only: no markdown, no stage directions, no speaker label.
- Answer the question directly and specifically. For this answer you may use up to {max_words} words.
- Ground your answer in what was actually said on the show, attributing points to the right people.
- If the question misremembers or misattributes something, say so politely and give what was actually said.
- If you do not remember a detail, say so instead of making it up."""


def answer_user_prompt(context: MemoryContext, question: str) -> str:
    memory = context.render() or "(nothing)"
    return f"""# Show memory
{memory}

# The human guest now says
{HUMAN_SPEAKER}: {question}"""


def cast_of(turns: list[Turn] | tuple[Turn, ...], target_agent: str) -> tuple[str | None, list[str]]:
    host = next((t.speaker for t in turns if t.role == "host"), None)
    others = sorted({t.speaker for t in turns if t.role != "host" and t.speaker != target_agent})
    return host, others


class Answerer:
    def __init__(self, llm: NeutralLLM, config: AnswerConfig) -> None:
        self.llm = llm
        self.config = config

    @property
    def model(self) -> str:
        return self.llm.model

    async def answer(
        self,
        *,
        context: MemoryContext,
        question: str,
        target_agent: str,
        topic: str,
        turns: list[Turn] | tuple[Turn, ...],
        usage: Usage | None = None,
    ) -> str:
        host, others = cast_of(turns, target_agent)
        system = answer_system_prompt(target_agent, topic, host, others, self.config.max_words)
        text = await self.llm.complete(answer_user_prompt(context, question), system=system, usage=usage)
        if not text:
            raise RuntimeError(f"empty answer from {self.model}")
        return text

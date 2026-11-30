"""Persona-neutral memory-construction prompts (V3, V5/V6, V7).

Lines are numbered with benchmark turn numbers (``[#63]``), the numbering the
question files use for ``evidence_turns``.
"""

from __future__ import annotations

import json

from .types import Turn, render_turns

NEUTRAL_SYSTEM_PROMPT = (
    "You are a neutral memory maintenance component for a multi-party talk show. "
    "You have no persona and take no side. Record only what was publicly said, "
    "attribute statements to their speakers precisely, and never invent content."
)


def chunk_summary_prompt(turns: list[Turn], min_words: int, max_words: int) -> str:
    return f"""Summarize the following excerpt of a public talk-show conversation in {min_words}-{max_words} English words.

Requirements:
- Preserve the main arguments and claims, attributed to the speakers who made them.
- Preserve interaction relationships: who responded to, agreed with, challenged, or asked whom.
- Mention concrete examples, numbers, or named entities that a later speaker might refer back to.
- Use only what is in the excerpt. No evaluation, no speculation, no advice.
- Output only the summary as plain prose.

Excerpt:
{render_turns(turns)}"""


def rolling_summary_prompt(previous: str, new_turns: list[Turn], max_words: int) -> str:
    prior = previous.strip() or "(empty - nothing has been summarized yet)"
    return f"""You maintain one global summary of the earlier part of a public talk-show conversation.

Rewrite the summary so it covers both the previous summary and the new utterances below.
Output the complete updated summary (not a diff, not an appended paragraph).

Requirements:
- At most {max_words} English words. Compress older material if needed to stay within budget.
- Keep speaker attribution for positions, arguments, agreements, and disagreements.
- Keep the discussion's development in chronological order and note open questions.
- Use only publicly stated content. No speculation or evaluation.
- Output only the summary as plain prose.

Previous summary:
{prior}

New utterances:
{render_turns(new_turns)}"""


MEMORY_KINDS = ("argument", "position", "open_question", "development", "other")


def memory_manager_prompt(entries: list[dict], new_turns: list[Turn]) -> str:
    return f"""You are the memory manager for the shared public memory of a multi-party talk show.
Decide which public information is worth remembering for later turns, and maintain a compact
collection of independent memory entries.

Entry kinds: {", ".join(MEMORY_KINDS)}
(argument = a claim and its support; position = a speaker's stance; open_question = an unresolved
question or challenge; development = how the discussion shifted; other = any other useful public fact.)

Allowed operations:
- ADD: create an entry. Fields: kind, content, source_utterances (list of utterance numbers).
- UPDATE: revise an existing entry. Fields: id, content, optional kind, optional source_utterances (added to existing).
- MERGE: combine related entries into one. Fields: ids (2+ existing ids), content, optional kind.
- DELETE: remove a redundant or obsolete entry. Fields: id.
- NO_OP: no change is needed.

Rules:
- Each entry must be self-contained, attribute statements to named speakers, and be at most 60 words.
- Store only what was publicly said in the conversation. Never invent facts.
- Prefer UPDATE/MERGE over near-duplicate ADDs. Do not record small talk or procedural lines.
- Entries are derived memory; the original transcript is kept separately and is not yours to change.

Return JSON: {{"operations": [{{"op": "ADD", ...}}, ...]}}

Current memory entries:
{json.dumps(entries, ensure_ascii=False, indent=1) if entries else "[]"}

New public utterances:
{render_turns(new_turns)}"""

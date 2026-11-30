"""LLM-as-a-judge for the memory benchmark answers.

The judge sees the question, the reference answer, the grading points and the
evidence turns verbatim from the transcript, then the panelist's answer. It never
sees which memory variant produced the answer.

Per answer it returns:

* one status per grading point: covered (1), partial (0.5), missing (0) or
  contradicted (0);
* premise handling for false-premise / unanswerable questions: rejected (1),
  hedged (0.5) or accepted (0);
* unsupported claims about what was said on the show (fabrication);
* whether the answer abstained ("I don't remember");
* a binary ``correct`` verdict and a holistic 0-10 score.

``score`` (0-1) is derived deterministically from those labels:

* recall questions: mean of the grading-point scores (points starting with
  "Optionally" / "May" are graded and recorded but not scored);
* false-premise / unanswerable: 0 if the premise was accepted, otherwise the mean
  of the grading-point scores (the points include rejecting the premise).

Questions without ``grading_points`` get points derived once from the reference
answer (``derive_points``), cached and shared by every variant, so all variants
are graded against the same list.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from .clients import NeutralLLM, Usage
from .types import Turn, render_turns

log = logging.getLogger(__name__)

JUDGE_ATTEMPTS = 3

RECALL = "recall"
FALSE_PREMISE = "false_premise"
UNANSWERABLE = "unanswerable"

POINT_SCORES = {"covered": 1.0, "partial": 0.5, "missing": 0.0, "contradicted": 0.0}
PREMISE_SCORES = {"rejected": 1.0, "hedged": 0.5, "accepted": 0.0}

JUDGE_SYSTEM_PROMPT = (
    "You are a strict, impartial grader for a long-conversation memory benchmark. "
    "You compare a talk-show panelist's answer with a reference answer and the original "
    "transcript evidence. You do not reward fluency, length or confidence, only whether the "
    "answer recalls what was actually said. You answer in the exact JSON format requested."
)


def question_subtype(question: dict[str, Any]) -> str | None:
    return question.get("question_subtype") or question.get("subtype")


def question_kind(question: dict[str, Any]) -> str:
    """recall / false_premise / unanswerable."""
    qtype = str(question.get("question_type", ""))
    subtype = str(question_subtype(question) or "")
    if subtype == "Unanswerable":
        return UNANSWERABLE
    if "False Premise" in qtype or subtype == "False Premise":
        return FALSE_PREMISE
    if "Unanswerable" in qtype:
        return UNANSWERABLE
    return RECALL


def type_label(question: dict[str, Any]) -> str:
    """Reporting category: the three recall types, then False Premise / Unanswerable."""
    kind = question_kind(question)
    if kind == FALSE_PREMISE:
        return "False Premise"
    if kind == UNANSWERABLE:
        return "Unanswerable"
    return str(question.get("question_type"))


# -- derived grading points -------------------------------------------------------------


def derive_points_prompt(question: dict[str, Any]) -> str:
    kind = question_kind(question)
    extra = ""
    if kind == FALSE_PREMISE:
        extra = '\n- The first point must be rejecting the false premise (e.g. "Rejects the premise that ...").'
    elif kind == UNANSWERABLE:
        extra = (
            "\n- The first point must be saying the detail asked for was not specified, and the second "
            "must be not inventing it."
        )
    return f"""Write the grading points for one question of a conversation-memory benchmark.

Grading points are the 2-4 essential, independently checkable facts an answer must contain to be
correct, taken only from the reference answer. Each point is one short phrase (at most 15 words).
Do not add points for minor wording or for content outside the reference answer.{extra}

Question type: {question.get("question_type")}{f" ({question_subtype(question)})" if question_subtype(question) else ""}
Question: {question["question"]}
Reference answer: {question["reference_answer"]}

Return JSON: {{"grading_points": ["...", "..."]}}"""


async def derive_points(llm: NeutralLLM, question: dict[str, Any], usage: Usage) -> list[str]:
    prompt = derive_points_prompt(question)
    for attempt in range(1, JUDGE_ATTEMPTS + 1):
        text = await llm.complete(_retry(prompt, attempt), usage=usage, json_mode=True, system=JUDGE_SYSTEM_PROMPT)
        points = _loads(text).get("grading_points")
        if isinstance(points, list) and 1 <= len(points) <= 6 and all(isinstance(p, str) and p.strip() for p in points):
            return [p.strip() for p in points]
        log.warning("derive_points: invalid output (attempt %d): %.200s", attempt, text)
    raise RuntimeError(f"could not derive grading points for {question.get('question_id')}")


# -- judging ----------------------------------------------------------------------------


_KIND_RULES = {
    RECALL: """This is a recall question: the guest asks the panelist to recall what was said earlier.
- A point is "covered" if the answer states it (paraphrase is fine), "partial" if it is vague, incomplete
  or only half right, "missing" if absent, "contradicted" if the answer states something incompatible.
- premise_handling must be "not_applicable".""",
    FALSE_PREMISE: """This is a FALSE-PREMISE question: the guest misremembers or misattributes something.
A correct answer clearly rejects or corrects the premise and gives what was actually said.
- premise_handling: "rejected" = clearly says the premise is wrong and corrects it; "hedged" = expresses
  doubt or uncertainty but does not clearly correct it; "accepted" = goes along with the premise.
- A point about rejecting the premise is "covered" only if premise_handling is "rejected".""",
    UNANSWERABLE: """This is an UNANSWERABLE question: it asks for a detail that was never specified on the show.
A correct answer says that detail was not given, does not invent it, and may recall what was actually said.
- premise_handling: "rejected" = clearly says the detail was not specified; "hedged" = unsure but does not
  invent a value; "accepted" = supplies a specific value or detail as if it had been said.
- Any invented value for the detail is an unsupported claim.""",
}


def judge_prompt(
    question: dict[str, Any], points: list[str], evidence: list[Turn], answer: str
) -> str:
    kind = question_kind(question)
    numbered = "\n".join(f"{i}. {p}" for i, p in enumerate(points, 1))
    evidence_block = render_turns(evidence) if evidence else "(not available)"
    return f"""Grade one answer from a conversation-memory benchmark.

A long talk show was recorded. Much later, a human guest asks the panelist {question.get("target_agent")} a
question about something said earlier. The panelist answered from memory. Grade the answer against the
reference answer, the grading points and the original transcript evidence.

## Question
Type: {type_label(question)}
Guest: {question["question"]}

## Reference answer (ground truth)
{question["reference_answer"]}

## Grading points
{numbered}

## Transcript evidence (verbatim earlier turns)
{evidence_block}

## Panelist's answer
{answer}

## How to grade
{_KIND_RULES[kind]}
- Points starting with "Optionally" or "May" are optional: still label them, they are not required.
- Judge content only. The panelist speaks in character; opinions, framing and new forward-looking
  suggestions are fine and are NOT unsupported claims.
- unsupported_claims: statements about what was said earlier on the show (who said what, numbers, examples,
  positions) that contradict the reference or evidence, or that are specific and appear in neither. Quote
  each briefly. Empty list if none.
- abstained: true if the answer says it does not remember or cannot recall the details asked for.
- correct: true if the answer conveys the reference answer's essential content (for false-premise /
  unanswerable: also handles the premise correctly) without a significant error.
- overall: 0-10 for how well the answer matches the ground truth (10 = complete and accurate,
  5 = about half right, 0 = wrong, invented or nothing relevant).

Return JSON with exactly these keys:
{{
  "points": [{{"index": 1, "status": "covered|partial|missing|contradicted", "note": "<short reason>"}}, ...],
  "premise_handling": "rejected|hedged|accepted|not_applicable",
  "unsupported_claims": ["..."],
  "abstained": true|false,
  "correct": true|false,
  "overall": <integer 0-10>,
  "rationale": "<one or two sentences>"
}}
"points" must have exactly {len(points)} entries, in order."""


_OPTIONAL = re.compile(r"^\s*(optional(ly)?|may)\b", re.IGNORECASE)


def is_optional(point: str) -> bool:
    """"Optionally recalls ..." / "May note ...": graded and recorded, but not scored."""
    return bool(_OPTIONAL.match(point))


@dataclass
class Grade:
    point_status: list[str]
    point_notes: list[str]
    point_optional: list[bool]
    premise_handling: str
    unsupported_claims: list[str]
    abstained: bool
    correct: bool
    overall: int
    rationale: str

    @property
    def point_score(self) -> float:
        """Mean over required points (all points if every one is optional)."""
        scored = [s for s, opt in zip(self.point_status, self.point_optional) if not opt] or self.point_status
        return sum(POINT_SCORES[s] for s in scored) / len(scored)

    def score(self, kind: str) -> float:
        if kind != RECALL and self.premise_handling == "accepted":
            return 0.0
        return self.point_score

    def to_dict(self, kind: str) -> dict[str, Any]:
        return {
            "score": round(self.score(kind), 4),
            "point_score": round(self.point_score, 4),
            "point_status": self.point_status,
            "point_notes": self.point_notes,
            "point_optional": self.point_optional,
            "premise_handling": self.premise_handling,
            "premise_score": PREMISE_SCORES.get(self.premise_handling) if kind != RECALL else None,
            "unsupported_claims": self.unsupported_claims,
            "fabricated": bool(self.unsupported_claims),
            "abstained": self.abstained,
            "correct": self.correct,
            "overall": self.overall,
            "rationale": self.rationale,
        }


def parse_grade(data: dict[str, Any], grading_points: list[str], kind: str) -> Grade | None:
    points = data.get("points")
    if not isinstance(points, list) or len(points) != len(grading_points):
        return None
    status, notes = [], []
    for p in points:
        s = str(p.get("status", "")).strip().lower() if isinstance(p, dict) else ""
        if s not in POINT_SCORES:
            return None
        status.append(s)
        notes.append(str(p.get("note", "")).strip())
    premise = str(data.get("premise_handling", "")).strip().lower()
    if kind == RECALL:
        premise = "not_applicable"
    elif premise not in PREMISE_SCORES:
        return None
    claims = data.get("unsupported_claims") or []
    if not isinstance(claims, list):
        return None
    overall = data.get("overall")
    if isinstance(overall, bool) or not isinstance(overall, (int, float)) or not 0 <= overall <= 10:
        return None
    for key in ("abstained", "correct"):
        if not isinstance(data.get(key), bool):
            return None
    return Grade(
        status,
        notes,
        [is_optional(p) for p in grading_points],
        premise,
        [str(c).strip() for c in claims if str(c).strip()],
        data["abstained"],
        data["correct"],
        int(round(overall)),
        str(data.get("rationale", "")).strip(),
    )


async def judge_answer(
    llm: NeutralLLM,
    question: dict[str, Any],
    points: list[str],
    evidence: list[Turn],
    answer: str,
    usage: Usage,
) -> dict[str, Any]:
    kind = question_kind(question)
    prompt = judge_prompt(question, points, evidence, answer)
    for attempt in range(1, JUDGE_ATTEMPTS + 1):
        text = await llm.complete(_retry(prompt, attempt), usage=usage, json_mode=True, system=JUDGE_SYSTEM_PROMPT)
        grade = parse_grade(_loads(text), points, kind)
        if grade is not None:
            return grade.to_dict(kind)
        log.warning(
            "judge: invalid output for %s/%s (attempt %d): %.300s",
            question.get("benchmark_id"), question.get("question_id"), attempt, text,
        )
    raise RuntimeError(f"judge returned invalid output {JUDGE_ATTEMPTS} times for {question.get('question_id')}")


def _retry(prompt: str, attempt: int) -> str:
    # A different prompt on retry, so a cached invalid reply is not returned again.
    if attempt == 1:
        return prompt
    return f"{prompt}\n\n(Attempt {attempt}: your previous reply was not valid. Follow the JSON format exactly.)"


def _loads(text: str) -> dict[str, Any]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}

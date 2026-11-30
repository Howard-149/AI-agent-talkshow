#!/usr/bin/env python
"""Generate a fixed-length, AI-only talk show transcript for one topic.

Runs the text-only show (host + panelists, Think & Action floor) with no human
guest and keeps it going until exactly ``--turns`` spoken lines (default 200).
Every automatic ending is switched off at runtime (nothing under ``agent/`` is
edited):

* the per-beat panelist cap (TALKSHOW_PANEL_MAX_TURNS) and the moderation cap
  (TALKSHOW_HOST_MODERATE_MAX_DEPTH) are raised out of reach, and the LangGraph
  recursion limit with them;
* when the controller falls back to the host to close, summarize or contribute
  (including the 4-fallback deadlock guard), or to invite the absent human, the
  host instead opens a new direction on the topic and puts a direct question to a
  panelist;
* if the graph still reaches its close node, the "closing" line is replaced by the
  same new-direction question, and the next beat starts right away;
* the host never waits for a human answer, and prompts say no human is present.

Transcript: only what was said, one line per turn, ``[Name]: text``. Backchannels
are left out. A line cut by an approved interrupt keeps the words that were
spoken and ends with ``[interrupted by Name]``; the interrupter's line follows.

Needs an LLM endpoint: a running vLLM Gemma (local backend; the same model the
show uses) or the OpenAI API (``--backend openai`` + OPENAI_API_KEY).

Examples (run from anywhere; paths resolve to the repo):

  # vLLM already serving on this node (e.g. VLLM_PORT=8001 bash deploy/vllm-gemma4-audio.sh)
  python eval/agent_public_memory/benchmark/generation/gen_conversation.py \
      --topic "Should cities ban cars from downtown?" \
      --llm-base-url http://127.0.0.1:8001/v1

  # OpenAI
  python eval/agent_public_memory/benchmark/generation/gen_conversation.py \
      --topic "Should cities ban cars from downtown?" --backend openai
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as _dt
import json
import logging
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
EXPERIMENTS = ROOT / "eval" / "agent_public_memory"
DEFAULT_OUT = EXPERIMENTS / "benchmark" / "conversations"
DEFAULT_LOG_DIR = EXPERIMENTS / "benchmark" / "logs"

HUGE = 10**9

NO_HUMAN_NOTE = (
    "There is no human guest in this show: only the host and the AI panelists are "
    "present. Never address, invite or ask a human guest or the audience to speak.\n"
)

logger = logging.getLogger("gen_conversation")


# --------------------------------------------------------------------------- env


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--topic", required=True, help="discussion topic (TALKSHOW_TOPIC)")
    p.add_argument("--turns", type=int, default=200, help="spoken lines to generate (default 200)")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help=f"default {DEFAULT_OUT}")
    p.add_argument("--name", default="", help="output file stem (default: topic slug + timestamp)")
    p.add_argument("--seed", type=int, default=None, help="TALKSHOW_SEED for repeatable runs")
    p.add_argument("--backend", choices=["local", "openai"], default="local")
    p.add_argument("--llm-base-url", default="", help="local backend: vLLM base URL (VLLM_BASE_URL)")
    p.add_argument("--llm-model", default="", help="model id served by the endpoint (VLLM_MODEL)")
    p.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR, help="model-output logs (LOG_DIR)")
    p.add_argument(
        "--stall-beats",
        type=int,
        default=5,
        help="abort after this many beats in a row that add no line (default 5)",
    )
    p.add_argument("--verbose", action="store_true", help="INFO logging from the show")
    p.add_argument("--quiet", action="store_true", help="do not echo the show to stdout")
    return p.parse_args()


def configure_env(args: argparse.Namespace) -> None:
    """Load .env, then force the settings this generator depends on."""
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    env = os.environ
    env["TALKSHOW_TEXT_ONLY"] = "1"
    env["TALKSHOW_AVATAR_ENABLED"] = "0"
    env["TALKSHOW_TOPIC"] = args.topic
    env.pop("TALKSHOW_TEXT_TOPIC", None)
    # No automatic endings: a beat never hits its turn or moderation cap.
    env["TALKSHOW_PANEL_MAX_TURNS"] = str(HUGE)
    env["TALKSHOW_HOST_MODERATE_MAX_DEPTH"] = str(HUGE)
    env["LOG_DIR"] = str(args.log_dir)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    if args.seed is not None:
        env["TALKSHOW_SEED"] = str(args.seed)

    if args.backend == "openai":
        # Same mapping as deploy/llm_backend.sh (the agent reads only VLLM_*).
        key = env.get("OPENAI_API_KEY", "")
        if not key:
            sys.exit("FATAL: --backend openai needs OPENAI_API_KEY (environment or .env)")
        env["VLLM_BASE_URL"] = env.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        env["VLLM_MODEL"] = args.llm_model or env.get("OPENAI_MODEL", "gpt-6-luna")
        env["VLLM_API_KEY"] = key
        env["OPENAI_USE_MAX_COMPLETION_TOKENS"] = "1"
        env["OPENAI_USE_DEFAULT_SAMPLING"] = "1"
        env["TALKSHOW_TEXT_TOKENIZER"] = "word"
        env.setdefault("TALKSHOW_PAD_APPRAISAL_MAX_TOKENS", "128")
        env["TALKSHOW_GEMMA_MM_WARM"] = "0"
    else:
        if args.llm_base_url:
            env["VLLM_BASE_URL"] = args.llm_base_url.rstrip("/")
        if args.llm_model:
            env["VLLM_MODEL"] = args.llm_model


# -------------------------------------------------------------------- transcript


def _slug(text: str, limit: int = 48) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:limit].rstrip("-") or "topic"


def _one_line(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


class Transcript:
    """Spoken lines only; writes each line as soon as it is final."""

    def __init__(self, path: Path, target: int, echo: bool) -> None:
        self.path = path
        self.jsonl_path = path.with_suffix(".jsonl")
        self.target = target
        self.echo = echo
        self.count = 0
        self.interrupts = 0
        self.done = asyncio.Event()
        self._txt = path.open("w", encoding="utf-8")
        self._jsonl = self.jsonl_path.open("w", encoding="utf-8")

    def add(self, role: str, text: str, *, interrupted_by: str | None = None) -> None:
        from agent.config import load_persona_name

        text = _one_line(text)
        if not text or self.done.is_set():
            return
        name = load_persona_name(role)
        line = f"[{name}]: {text}"
        by_name = load_persona_name(interrupted_by) if interrupted_by else None
        if by_name:
            line += f" [interrupted by {by_name}]"
            self.interrupts += 1
        self.count += 1
        self._txt.write(line + "\n")
        self._txt.flush()
        self._jsonl.write(
            json.dumps(
                {
                    "turn": self.count,
                    "role": role,
                    "speaker": name,
                    "text": text,
                    "interrupted": bool(by_name),
                    "interrupted_by": by_name,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        self._jsonl.flush()
        if self.echo:
            print(f"  ({self.count}/{self.target}) {line}", flush=True)
        if self.count >= self.target:
            self.done.set()

    def close(self) -> None:
        self._txt.close()
        self._jsonl.close()


def make_consumer(transcript: Transcript) -> Any:
    from agent.interaction.consumers import ConsoleSpeechConsumer, _run_on_start

    class TranscriptConsumer(ConsoleSpeechConsumer):
        """Text-only consumer that records each line once it is final (no streaming print;
        ``Transcript`` echoes the finished line).

        ``close`` is the end of a line: ``end`` is how much of it was spoken (less
        than the whole line when an approved interrupt cut it; ``cue.interrupted_by``
        is then set). Backchannels only arrive through ``disclose`` and are skipped.
        """

        async def submit(self, data: Any, cue: Any) -> None:
            if cue.whole:
                await super().submit(data, cue)
                return
            from agent.session.session_handoff import switch_to_role

            await _run_on_start(cue)
            await switch_to_role(None, data, cue.role, reason=f"panel:{cue.step}")
            self._open = cue
            self._printed = 0

        def disclose(self, cue: Any, end: int, chunk: str, backchannels: list) -> None:
            self._printed = end

        def close(self, cue: Any, end: int) -> None:
            cue.end = end
            if self._open is cue:
                self._open = None
                self._last = (cue, end)
            if getattr(cue, "_transcribed", False):
                return
            cue._transcribed = True
            transcript.add(cue.role, cue.text[:end], interrupted_by=getattr(cue, "interrupted_by", None))

    return TranscriptConsumer()


# ----------------------------------------------------------------------- patches


def _new_direction_instruction(topic: str, target_name: str) -> str:
    return (
        "The show is far from over: do not summarize, wrap up, thank anyone or say goodbye. "
        f"Open a fresh direction on the topic ({topic}) that the panel has not covered yet: "
        "a new sub-question, a concrete case, a stakeholder nobody has mentioned, or a "
        f"counterargument. Then end with one direct, specific question to {target_name}."
    )


def apply_patches(topic: str) -> None:
    """Runtime overrides that keep the show talking (nothing on disk changes)."""
    import agent.floor.host_floor as host_floor
    import agent.show.show_history as show_history
    import agent.show_graph.runner as runner
    from agent.config import load_persona_name
    from agent.interaction import ThinkActionInteraction

    # ~5 graph supersteps per spoken line; an unbounded beat needs an unbounded limit.
    runner.RECURSION_LIMIT = HUGE

    # No human guest: prompts say so, and no line counts as asking the human.
    show_history.human_name_note = lambda: NO_HUMAN_NOTE
    show_history.asks_human = lambda text: False
    ThinkActionInteraction.should_await_human = lambda self, data: False

    rotation = {"i": 0}

    def next_target(self: Any, data: Any) -> str:
        panel = list(self._floor_roles(data)[1:])
        if not panel:
            return ""
        # Prefer whoever has had the floor least; ties rotate.
        grants = getattr(self, "actual_floor_counts", None) or {}
        rotation["i"] += 1
        return min(panel, key=lambda r: (grants.get(r, 0), (panel.index(r) - rotation["i"]) % len(panel)))

    def redirect(self: Any, data: Any) -> None:
        target = next_target(self, data)
        self.host_fallback_strategy = "invite"
        self.host_fallback_target = target or None
        self.host_fallback_instruction = _new_direction_instruction(
            topic, load_persona_name(target) if target else "the panel"
        )

    original_fallback = ThinkActionInteraction.host_fallback_line

    async def host_fallback_line(self: Any, data: Any, role: str) -> str | None:
        listen = data.scenario.turn_control.listen_role
        if role == listen and self.host_fallback_instruction:
            strategy = self.host_fallback_strategy or "reframe"
            target = self.host_fallback_target
            if strategy in {"close", "summarize", "contribute"} or target == "human" or (
                strategy == "invite" and not target
            ):
                logger.info("host fallback %s→%s redirected to a new direction", strategy, target)
                redirect(self, data)
        text = await original_fallback(self, data, role)
        self.host_fallback_close_spoken = False
        self.discussion_complete = False
        return text

    ThinkActionInteraction.host_fallback_line = host_fallback_line

    async def host_closing_line(data: Any) -> str:
        """The graph reached its close node anyway: ask a new question instead."""
        interaction = data.floor_interaction
        redirect(interaction, data)
        text = await interaction.host_fallback_line(data, data.scenario.turn_control.listen_role)
        return text or "Let's take this in a different direction. What haven't we considered yet?"

    host_floor.host_closing_line = host_closing_line


# -------------------------------------------------------------------------- run


async def generate(args: argparse.Namespace, transcript: Transcript) -> dict[str, Any]:
    # Same import order as agent/main.py: the agents package first, or
    # host_floor ↔ session_handoff ↔ agents hits a circular import.
    import agent.agents.factory  # noqa: F401
    import agent.session.text_session  # noqa: F401
    from agent.config import load_config, load_scenario
    from agent.data import TalkShowData
    from agent.floor import TurnController
    from agent.floor.floor_control import apply_floor_next
    from agent.floor.host_floor import host_speak_opening
    from agent.interaction import ThinkActionInteraction
    from agent.panel.panel_speech import run_panel_round
    from agent.session.talkshow_runtime import build_runtime

    apply_patches(args.topic)

    runtime = build_runtime(load_config())
    scenario = load_scenario()
    data = TalkShowData(scenario=scenario, runtime=runtime)
    interaction = ThinkActionInteraction(make_consumer(transcript))
    data.floor_interaction = interaction
    data.room_name = f"gen-{transcript.path.stem}"
    controller = TurnController(scenario, data)
    controller.apply_listen_persona()

    beats = 0

    async def show() -> None:
        nonlocal beats
        await host_speak_opening(None, data, controller)
        # The opening is spoken outside the consumer: record it from the transcript.
        lines = data.show_history.lines
        if lines and lines[-1].role_id == controller.listen_role():
            transcript.add(lines[-1].role_id, lines[-1].text)
        apply_floor_next(data, "host")
        interaction.awaited_human_at_opening = True

        stalls = 0
        while not transcript.done.is_set():
            interaction.discussion_complete = False
            interaction.host_fallback_close_spoken = False
            before = transcript.count
            await run_panel_round(None, data, controller)
            beats += 1
            if transcript.count == before:
                stalls += 1
                if stalls >= args.stall_beats:
                    raise RuntimeError(f"{stalls} beats in a row produced no line; giving up")
            else:
                stalls = 0

    show_task = asyncio.create_task(show())
    done_task = asyncio.create_task(transcript.done.wait())
    try:
        await asyncio.wait({show_task, done_task}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in (show_task, done_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(show_task, done_task, return_exceptions=True)
        try:
            await runtime.gemma_client.aclose()
        except Exception:
            logger.exception("closing the LLM client failed")
    if show_task.done() and not show_task.cancelled() and show_task.exception() is not None:
        raise show_task.exception()
    return {"beats_completed": beats}


ENDPOINT_UNREACHABLE = 3  # exit code: LLM endpoint down, no files written


def check_endpoint() -> str | None:
    """Return an error string if the LLM endpoint cannot be reached, else None."""
    import httpx

    base = os.environ.get("VLLM_BASE_URL", "").rstrip("/")
    key = os.environ.get("VLLM_API_KEY", "")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        r = httpx.get(f"{base}/models", headers=headers, timeout=15)
    except httpx.HTTPError as exc:
        return f"cannot reach {base} ({type(exc).__name__}: {exc})"
    if r.status_code in (401, 403):
        return f"{base} rejected the API key (HTTP {r.status_code})"
    return None


def main() -> None:
    args = parse_args()
    if args.turns < 1:
        sys.exit("--turns must be >= 1")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    configure_env(args)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    logger.setLevel(logging.INFO)

    from agent.bootstrap import ensure_cluster_runtime_env

    ensure_cluster_runtime_env()
    if args.seed is not None:
        random.seed(args.seed)

    problem = check_endpoint()
    if problem:
        print(f"FATAL: LLM endpoint unavailable: {problem}\n"
              "  start vLLM and pass --llm-base-url, or use --backend openai", file=sys.stderr)
        sys.exit(ENDPOINT_UNREACHABLE)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    stem = args.name or f"{_slug(args.topic)}_{stamp}"
    transcript = Transcript(args.out_dir / f"{stem}.txt", args.turns, echo=not args.quiet)
    started = _dt.datetime.now()
    status, error = "complete", None
    try:
        extra = asyncio.run(generate(args, transcript))
    except KeyboardInterrupt:
        status, extra = "interrupted", {}
    except Exception as exc:  # keep the partial transcript and say why it stopped
        status, error, extra = "failed", f"{type(exc).__name__}: {exc}", {}
        logger.exception("generation failed")
    finally:
        transcript.close()

    meta = {
        "topic": args.topic,
        "status": status,
        "error": error,
        "turns_target": args.turns,
        "turns_written": transcript.count,
        "interrupted_lines": transcript.interrupts,
        "backend": args.backend,
        "llm_base_url": os.environ.get("VLLM_BASE_URL", ""),
        "llm_model": os.environ.get("VLLM_MODEL", ""),
        "seed": args.seed,
        "history_max_lines": int(os.environ.get("TALKSHOW_HISTORY_MAX_LINES", "48")),
        "started": started.isoformat(timespec="seconds"),
        "finished": _dt.datetime.now().isoformat(timespec="seconds"),
        "transcript": str(transcript.path),
        "jsonl": str(transcript.jsonl_path),
        **extra,
    }
    meta_path = transcript.path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n{status}: {transcript.count}/{args.turns} lines → {transcript.path}", flush=True)
    if status != "complete":
        sys.exit(1)


if __name__ == "__main__":
    main()

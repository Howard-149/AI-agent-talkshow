"""Mutable shared session state for floor, history, handoffs, and runtime handles."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from agent.config import ScenarioConfig
from agent.floor.hand_raise_queue import HandRaiseQueue
from agent.show.show_history import ShowHistory

if TYPE_CHECKING:
    from agent.session.talkshow_runtime import TalkShowRuntime
    from livekit.agents import AgentSession

    from agent.telemetry.turn_jsonl_logger import TurnJsonlLogger


@dataclass
class TalkShowData:
    """Shared session state for multi-agent handoff and turn control."""

    scenario: ScenarioConfig
    runtime: TalkShowRuntime
    active_role: str = "host"
    rotation_index: int = 0
    last_handoff_reason: str = ""
    handoff_history: list[dict[str, str]] = field(default_factory=list)
    silent_handoff: bool = False
    user_turn_pending_rotation: bool = False
    panel_followup_pending: bool = False  # set after host tee-up TTS; triggers panel on listening
    # True while speak_panel_line is in progress (incl. gaps between avatar chunks).
    speak_line_busy: bool = False
    # Listening fired mid speak_panel_line — start panel after the line finishes.
    panel_followup_deferred: bool = False
    # Wired in main.entrypoint — create_task(_run_panel_followups)
    panel_followup_runner: object | None = field(default=None, repr=False)
    panel_chain_running: bool = False
    last_human_heard: str = ""
    last_host_panel_tee: str = ""
    floor_next_speaker: str = ""  # Gemma [next]: — direct grant or host=pending
    hand_raise_queue: HandRaiseQueue = field(default_factory=HandRaiseQueue)
    last_activity_ts: float = 0.0
    show_history: ShowHistory = field(default_factory=ShowHistory)
    # Public long-term memory (agent/memory; TALKSHOW_PUBLIC_MEMORY=1), else None.
    public_memory: Any = field(default=None, repr=False)
    # (role, text, step, texts?) — popped when agent enters "speaking"
    pending_speech_ui: deque[tuple[str, str, str, dict[str, str] | None]] = field(
        default_factory=deque
    )
    # (role, step) whose streaming transcript was announced before its audio.
    announced_transcripts: set[tuple[str, str]] = field(default_factory=set)
    # pad_state UI events held until the line that caused them is heard
    # (agent/emotion/appraisal.py: publish_pad_state / release_pad_display).
    pad_display_pending: list = field(default_factory=list)
    # Lines (role, text key) already playing: a late mood change they cause shows at once.
    pad_display_played: list = field(default_factory=list)
    # The sentence chunk on air: (role, pcm, sample_rate, monotonic start, abandon_rest).
    # A cut-in hands over from it with a short overlap (AVSpeechConsumer._hand_over).
    now_playing: tuple | None = None
    # A ghost run asked the host to close the show at the next floor decision.
    wrap_up_requested: bool = False
    # The host's closing line played to its end: never close twice.
    show_closed: bool = False
    # Demand-driven delivery locales from live humans (default English).
    needed_locales: frozenset[str] = field(default_factory=lambda: frozenset({"en"}))
    # Explicit locale from talkshow/control set_locale (identity → locale).
    viewer_locale_by_identity: dict[str, str] = field(default_factory=dict)
    # Per-role mood for emotion-aware dialogue (host/guest/commentator → emotion code).
    role_emotion: dict[str, str] = field(default_factory=dict)
    # Per-role continuous PAD (Pleasure, Arousal, Dominance) in [-1, 1].
    role_pad: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    # Monotonic timestamps for PAD decay between turns (role → time.monotonic()).
    role_pad_ts: dict[str, float] = field(default_factory=dict)
    # Latest kNN neighbor labels per role (k=3) — prompt mood descriptor.
    role_pad_neighbors: dict[str, list[str]] = field(default_factory=dict)
    # In-flight separate PAD appraisal per listener role (latest task; chained).
    pending_appraisals: dict[str, Any] = field(default_factory=dict, repr=False)
    # Long-lived show graph driver (agent.show_graph.session.ShowSession) when the
    # session graph is running; None → one-shot beats.
    show_session: Any = field(default=None, repr=False)
    # Think & Action floor interaction (agent.interaction) — generates and discloses
    # every agent line; created by the show actuators on first use.
    floor_interaction: Any = field(default=None, repr=False)
    # Host reply after human STT — spoken via speak_panel_line (not StoredReplyLLM+TTS).
    pending_host_speak: str = ""
    # Wired in main.entrypoint — used to hand off before human-turn LLM/TTS
    agent_session: AgentSession | None = field(default=None, repr=False)
    turn_log: TurnJsonlLogger | None = field(default=None, repr=False)
    room_name: str = ""
    human_turn_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    shutdown_event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    dialogue_example_index: int = 0

    @property
    def human_hand_raised(self) -> bool:
        return self.hand_raise_queue.has("human")

    @property
    def human_hand_topic(self) -> str:
        entry = self.hand_raise_queue.get("human")
        return entry.topic if entry else ""

    def queue_speech_ui(
        self,
        role: str,
        text: str,
        *,
        step: str = "",
        texts: dict[str, str] | None = None,
    ) -> None:
        # Empty text allowed: re-assert role_active between avatar chunks without
        # duplicating transcript (emit skips blank text).
        self.pending_speech_ui.append((role, text.strip(), step, texts))

    def take_announced_transcript(self, role: str, step: str) -> bool:
        """True (once) when this line's transcript already went out before its audio."""
        key = (role, step)
        if key in self.announced_transcripts:
            self.announced_transcripts.discard(key)
            return True
        return False

    def drop_speech_ui(self, role: str, step: str) -> None:
        """Forget a line that never played: its queued UI (one entry per sentence,
        ``step`` then ``step:c1``…) would otherwise go out on the next line's audio."""
        self.pending_speech_ui = deque(
            entry
            for entry in self.pending_speech_ui
            if not (entry[0] == role and (entry[2] == step or entry[2].startswith(f"{step}:")))
        )
        self.announced_transcripts.discard((role, step))

    def pop_pending_speech_ui(
        self,
    ) -> tuple[str, str, str, dict[str, str] | None] | None:
        if self.pending_speech_ui:
            return self.pending_speech_ui.popleft()
        return None

    def set_human_hand(
        self,
        *,
        raised: bool,
        reason: str = "",
        topic: str = "",
    ) -> None:
        import time

        if raised:
            self.hand_raise_queue.enqueue("human", reason=reason, topic=topic)
        else:
            self.hand_raise_queue.remove("human")
        self.last_activity_ts = time.time()
        if self.turn_log:
            self.turn_log.log(
                "hand_raise_enqueue" if raised else "hand_raise_remove",
                role="human",
                reason=reason,
                topic=topic,
                room=self.room_name,
                queue=self.hand_raise_queue.roles(),
            )

    def touch_activity(self) -> None:
        import time

        self.last_activity_ts = time.time()

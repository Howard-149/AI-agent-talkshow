"""Public memory inside a Think & Action show: lines disclosed through the console consumer
reach memory once delivered; a think call after they left the transcript window gets them
back in its prompt, and the prompt is otherwise unchanged."""

from __future__ import annotations

import importlib
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

importlib.import_module("agent.agents")  # before agent.session.session_handoff (import cycle)
importlib.import_module("agent.session.session_handoff")

from agent.interaction import ThinkActionInteraction  # noqa: E402
from agent.interaction.consumers import ConsoleSpeechConsumer  # noqa: E402
from agent.memory import MemorySettings, PublicMemory, on_human_line, on_line_heard  # noqa: E402
from agent.show.show_history import ShowHistory  # noqa: E402
from tests.memory.test_public_memory import FakeEmbedder  # noqa: E402

FLOOR_ROLES = ["host", "commentator", "guest"]
THINK_JSON = json.dumps(
    {"think": "x", "action": {"decision": "silent", "intent": None, "content": None, "backchannels": []}}
)
EARLY = "Amy suggested studies, survey results and local crash data for the bike lane project."
LATER = [
    "Ryan argued that a decision should be reopened when the error rate passes five percent.",
    "Claire asked whether remote teams need a shared overlap window for live work.",
    "Amy said proactive check-ins must be opt-in and predictable for every user.",
    "Ryan wanted deletion explained with its scope and its timeline in plain words.",
    "Claire turned to the cost of keeping the stewardship work funded each year.",
    "Amy said the bridge grant should never turn into a loan after an appeal.",
    "Ryan noted missing institutional data should be marked unknown, not zero.",
    "Claire asked the panel how small towns would pay for any of this.",
    "Amy pointed out that rural libraries already run some of these programs.",
]
QUESTION = "Amy, can you go back to the bike lane project and the crash data you mentioned?"


def make_data(memory: PublicMemory | None) -> SimpleNamespace:
    calls: list[dict] = []

    async def complete_text(prompt, **kw):
        calls.append({"prompt": prompt, **kw})
        return THINK_JSON

    return SimpleNamespace(
        show_history=ShowHistory(),
        public_memory=memory,
        panel_chain_running=True,
        role_emotion={},
        scenario=SimpleNamespace(turn_control=SimpleNamespace(listen_role="host", order=["human", *FLOOR_ROLES])),
        runtime=SimpleNamespace(
            gemma_client=SimpleNamespace(log_text_only_event=Mock(), complete_text=complete_text, calls=calls)
        ),
        room_name="test",
        turn_log=None,
    )


class MemoryInShowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        env = {"TALKSHOW_TEXT_TOKENIZER": "word", "TALKSHOW_HISTORY_MAX_LINES": "6"}
        for patcher in (
            patch.dict(os.environ, env),
            patch.object(ThinkActionInteraction, "_floor_roles", staticmethod(lambda data: FLOOR_ROLES)),
            patch("agent.session.session_handoff.switch_to_role", new=AsyncMock()),
            patch("builtins.print"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    async def run_show(self, memory: PublicMemory | None) -> tuple[SimpleNamespace, str]:
        data = make_data(memory)
        consumer = ConsoleSpeechConsumer()
        consumer.on_heard = lambda cue, chars: on_line_heard(data, cue, chars)
        interaction = ThinkActionInteraction(consumer)
        interaction.token_interval = 50  # one interval per line
        data.floor_interaction = interaction

        async def listeners(data, **kw):
            interaction._interval_backchannels = []
            return None

        interaction._update_listeners = listeners
        roles = ["guest", "commentator", "host"]
        for i, text in enumerate([EARLY, *LATER]):
            role = roles[i % 3]
            data.show_history.append(role, text, speaker=role.title())
            await interaction.disclose_panel_line(data, {"role": role, "text": text})
        if memory is not None:
            await memory.drain()
        data.show_history.append("human", QUESTION)
        on_human_line(data, data.show_history.lines[-1])
        await interaction._think_and_act(
            data, "guest",
            history=ShowHistory(lines=list(data.show_history.lines)),
            speaker="human", interval_text=QUESTION, visible_text=QUESTION,
            checkpoint=1, floor_state="free",
        )
        return data, data.runtime.gemma_client.calls[-1]["prompt"]

    async def test_heard_lines_come_back_once_out_of_the_window(self) -> None:
        events: list[tuple[str, dict]] = []
        memory = PublicMemory(
            MemorySettings(chunk_size=5, top_k=1), FakeEmbedder(), log=lambda kind, **f: events.append((kind, f))
        )
        data, prompt = await self.run_show(memory)
        # Every delivered line and the human question were committed, in order.
        self.assertEqual([r.text for r in memory.records], [EARLY, *LATER, QUESTION])
        # The early line left the 6-line window ...
        self.assertNotIn(EARLY, [line.text for line in data.show_history.lines])
        # ... and is back in the think prompt, before the latest interval.
        self.assertIn("Earlier in the show", prompt)
        self.assertIn(EARLY, prompt)
        self.assertLess(prompt.index(EARLY), prompt.index("Latest public interval"))
        # Logged: two chunks indexed in the background, one retrieval (query = the question).
        self.assertEqual([k for k, _ in events].count("index"), 2)
        retrieve = [f for k, f in events if k == "retrieve"]
        self.assertEqual(retrieve[0]["query"], QUESTION)
        self.assertEqual(retrieve[0]["hits"][0]["chunk"], "chunk-1")

    async def test_prompt_is_unchanged_without_memory(self) -> None:
        memory = PublicMemory(MemorySettings(chunk_size=5, top_k=1), FakeEmbedder())
        _, with_memory = await self.run_show(memory)
        _, without = await self.run_show(None)
        block = memory.last_block
        self.assertTrue(block)
        self.assertEqual(with_memory.replace(block, ""), without)


if __name__ == "__main__":
    unittest.main()

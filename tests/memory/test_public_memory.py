"""Public long-term memory: what is committed (only heard speech), when it is searched, and
that it never changes the show when it is off."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

importlib.import_module("agent.agents")  # before agent.session.session_handoff (import cycle)
importlib.import_module("agent.session.session_handoff")  # patched below
from agent.interaction.consumers import AVSpeechConsumer, ConsoleSpeechConsumer, Cue
from agent.memory import (
    MemorySettings,
    PublicMemory,
    attach_public_memory,
    on_human_line,
    on_line_heard,
    prefetch_memory,
    think_memory_block,
)
from agent.memory.embedder import normalize
from agent.memory.query import build_query, previous_line_text
from agent.show.show_history import HistoryLine, ShowHistory


class FakeEmbedder:
    """Bag-of-words vectors: texts sharing words are similar. Counts calls."""

    def __init__(self, delay_s: float = 0.0) -> None:
        self.calls: list[list[str]] = []
        self.delay_s = delay_s

    async def embed(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        rows = []
        for text in texts:
            vec = np.zeros(256, dtype=np.float32)
            for word in text.lower().replace(":", " ").replace(".", " ").split():
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1.0
            rows.append(vec)
        return normalize(np.stack(rows))


def line(role: str, text: str, procedural: bool = False) -> HistoryLine:
    names = {"human": "Human guest", "host": "Claire", "guest": "Amy", "commentator": "Ryan"}
    return HistoryLine(role_id=role, speaker=names[role], text=text, procedural=procedural)


def make_memory(**settings) -> tuple[PublicMemory, FakeEmbedder]:
    embedder = FakeEmbedder(settings.pop("delay_s", 0.0))
    return PublicMemory(MemorySettings(**settings), embedder), embedder


def show(memory: PublicMemory | None, lines: list[HistoryLine]) -> SimpleNamespace:
    return SimpleNamespace(public_memory=memory, show_history=ShowHistory(lines=lines))


def cue_for(history_line: HistoryLine | None, role: str, text: str, *, canned: bool = False) -> Cue:
    cue = Cue(role, text, "final", canned=canned)
    cue.mark = SimpleNamespace(line=history_line)
    return cue


TOPICS = [
    "bike lanes and local crash data for the student project",
    "classroom noise and small observational samples",
    "error rate above five percent should reopen a decision",
    "vendor lock-in and data export requirements",
]


async def heard_show(memory: PublicMemory, n_chunks: int) -> list[HistoryLine]:
    """``n_chunks`` full chunks of heard lines, one topic per chunk."""
    lines = []
    for topic in TOPICS[:n_chunks]:
        for i in range(memory.settings.chunk_size):
            hl = line("guest" if i % 2 else "commentator", f"Point {i} about {topic}.")
            lines.append(hl)
            memory.commit(hl.role_id, hl.speaker, hl.text, hl)
    await memory.drain()
    return lines


class QueryTests(unittest.TestCase):
    def test_long_latest_line_is_the_query(self) -> None:
        latest = "Ryan, what error rate did you say should reopen a decision last month?"
        self.assertEqual(build_query(latest, "Something before.", 8), latest)

    def test_short_latest_line_gets_previous_line(self) -> None:
        self.assertEqual(
            build_query("Ryan, what do you think?", "Amy argued for opt-in check-ins.", 8),
            "Amy argued for opt-in check-ins.\nRyan, what do you think?",
        )

    def test_previous_line_skips_backchannels_procedural_and_tags(self) -> None:
        lines = [
            line("guest", "Amy argued that check-ins should be opt-in and predictable."),
            line("host", "Floor's open.", procedural=True),
            line("commentator", "Mm-hmm."),
            line("human", "And Ryan? [next]: commentator"),
            line("guest", "Right."),  # a backchannel after the line
        ]
        self.assertEqual(
            previous_line_text(lines, "human", "And Ryan?"),
            "Amy argued that check-ins should be opt-in and predictable.",
        )

    def test_previous_line_for_a_line_not_yet_in_the_transcript(self) -> None:
        lines = [line("guest", "Amy argued that check-ins should be opt-in and predictable.")]
        self.assertEqual(
            previous_line_text(lines, "human", "Why?"),
            "Amy argued that check-ins should be opt-in and predictable.",
        )


class StoreTests(unittest.IsolatedAsyncioTestCase):
    async def test_chunks_are_indexed_in_the_background(self) -> None:
        memory, embedder = make_memory(chunk_size=5)
        for i in range(4):
            memory.commit("guest", "Amy (Guest)", f"line {i}")
        self.assertEqual(memory.chunks, [])
        memory.commit("guest", "Amy (Guest)", "line 4")  # fifth line: a chunk, queued
        self.assertEqual(len(memory.chunks), 1)
        self.assertIsNone(memory.chunks[0].vector)  # commit did not wait for the embedding
        await memory.drain()
        self.assertIsNotNone(memory.chunks[0].vector)
        self.assertEqual(len(embedder.calls), 1)

    async def test_nothing_out_of_the_window_means_no_embedding_call(self) -> None:
        memory, embedder = make_memory(chunk_size=5)
        await heard_show(memory, 2)
        calls = len(embedder.calls)
        hits = await memory.retrieve("bike lanes crash data", lambda r: True)
        self.assertEqual(hits, [])
        self.assertEqual(len(embedder.calls), calls)

    async def test_retrieves_relevant_chunk_and_only_its_hidden_lines(self) -> None:
        memory, _ = make_memory(chunk_size=5, top_k=1)
        lines = await heard_show(memory, 3)
        # Window = everything from line 3 on: chunk 1 is partly out of sight.
        window = {id(hl) for hl in lines[3:]}
        hits = await memory.retrieve("What about the bike lanes and crash data?", lambda r: id(r.line) in window)
        self.assertEqual(hits[0].chunk.chunk_id, "chunk-1")
        self.assertEqual([r.seq for r in hits[0].records], [1, 2, 3])

    async def test_concurrent_identical_queries_share_one_call(self) -> None:
        memory, embedder = make_memory(chunk_size=5)
        await heard_show(memory, 2)
        calls = len(embedder.calls)
        await asyncio.gather(*(memory.retrieve("vendor lock-in", lambda r: False) for _ in range(3)))
        self.assertEqual(len(embedder.calls), calls + 1)

    async def test_slow_retrieval_gives_no_memory(self) -> None:
        memory, embedder = make_memory(chunk_size=5, timeout_s=0.01)
        await heard_show(memory, 1)
        embedder.delay_s = 0.2
        self.assertIsNone(await memory.retrieve("bike lanes", lambda r: False))

    async def test_failed_chunk_embedding_does_not_raise(self) -> None:
        memory, embedder = make_memory(chunk_size=1)

        async def broken(texts):
            raise RuntimeError("network down")

        embedder.embed = broken
        with mock.patch("agent.memory.store.asyncio.sleep", new=mock.AsyncMock()):
            memory.commit("guest", "Amy (Guest)", "a line")
            await memory.drain()
        self.assertIsNone(memory.chunks[0].vector)
        self.assertEqual(memory.candidates(lambda r: False), [])


class HeardCommitTests(unittest.IsolatedAsyncioTestCase):
    async def test_full_and_cut_lines_commit_what_was_heard(self) -> None:
        memory, _ = make_memory()
        data = show(memory, [])
        full = line("guest", "Amy's whole line.")
        on_line_heard(data, cue_for(full, "guest", full.text), len(full.text))
        cut = line("commentator", "Ryan was saying something long")
        on_line_heard(data, cue_for(cut, "commentator", cut.text), len("Ryan was saying"))
        self.assertEqual([r.text for r in memory.records], ["Amy's whole line.", "Ryan was saying"])
        self.assertIs(memory.records[0].line, full)

    async def test_procedural_unheard_and_repeated_reports_are_not_committed(self) -> None:
        memory, _ = make_memory()
        data = show(memory, [])
        procedural = line("host", "Floor's open.", procedural=True)
        on_line_heard(data, cue_for(procedural, "host", procedural.text), 13)
        on_line_heard(data, cue_for(None, "host", "Amy, you're up.", canned=True), 15)
        queued = line("guest", "Never played.")
        on_line_heard(data, cue_for(queued, "guest", queued.text), 0)
        cue = cue_for(line("guest", "Once."), "guest", "Once.")
        on_line_heard(data, cue, 5)
        on_line_heard(data, cue, 5)
        self.assertEqual([r.text for r in memory.records], ["Once."])

    async def test_human_line_is_committed(self) -> None:
        memory, _ = make_memory()
        human = line("human", "What about rural schools?")
        on_human_line(show(memory, [human]), human)
        self.assertEqual(memory.records[0].role, "human")
        self.assertEqual(memory.records[0].text, "What about rural schools?")


class ConsumerTests(unittest.IsolatedAsyncioTestCase):
    async def test_console_reports_closed_and_stopped_lines(self) -> None:
        consumer = ConsoleSpeechConsumer()
        heard: list[tuple[str, int]] = []
        consumer.on_heard = lambda cue, chars: heard.append((cue.text, chars))
        data = SimpleNamespace()
        a, b = Cue("guest", "Amy says this.", "final"), Cue("commentator", "Ryan was cut", "final")
        with mock.patch("agent.session.session_handoff.switch_to_role", new=mock.AsyncMock()), \
                mock.patch("agent.config.load_persona_name", return_value="X"), \
                mock.patch("builtins.print"):
            await consumer.submit(data, a)
            consumer.disclose(a, len(a.text), a.text, [])
            consumer.close(a, len(a.text))
            await consumer.submit(data, b)
            consumer.disclose(b, 4, "Ryan", [])
            consumer.stop()
        self.assertEqual(heard, [("Amy says this.", 14), ("Ryan was cut", 4)])

    async def test_av_barge_in_reports_only_the_played_part_of_the_current_line(self) -> None:
        consumer = AVSpeechConsumer(SimpleNamespace(interrupt=lambda force=False: None))
        heard: list[tuple[str, int]] = []
        consumer.on_heard = lambda cue, chars: heard.append((cue.text, chars))
        current, queued = Cue("guest", "Amy was mid sentence here", "final"), Cue("host", "Next.", "final")
        consumer._current = current
        consumer._queue.append(queued)
        with mock.patch.object(consumer, "heard_chars", return_value=7):
            consumer.stop()
        self.assertEqual(heard, [("Amy was mid sentence here", 7)])

    async def test_av_stop_with_nothing_playing_reports_nothing(self) -> None:
        consumer = AVSpeechConsumer(SimpleNamespace(interrupt=lambda force=False: None))
        heard = []
        consumer.on_heard = lambda cue, chars: heard.append(chars)
        consumer._queue.append(Cue("host", "Queued only.", "final"))
        consumer.stop()
        self.assertEqual(heard, [])


class ThinkBlockTests(unittest.IsolatedAsyncioTestCase):
    async def test_no_memory_means_no_block(self) -> None:
        for data in (SimpleNamespace(), mock.Mock()):  # a Mock attribute is not memory
            block = await think_memory_block(
                data, role="guest", speaker="human", visible_text="Hi", floor_state="free"
            )
            self.assertEqual(block, "")

    async def test_free_floor_block_lists_out_of_window_lines(self) -> None:
        memory, _ = make_memory(chunk_size=5, top_k=1)
        lines = await heard_show(memory, 3)
        human = line("human", "Amy, can you go back to the bike lanes and the crash data example?")
        data = show(memory, lines[5:] + [human])  # chunk 1 has left the window
        block = await think_memory_block(
            data, role="guest", speaker="human", visible_text=human.text, floor_state="free"
        )
        self.assertIn("Earlier in the show", block)
        self.assertIn("bike lanes and local crash data", block)
        self.assertNotIn("classroom noise", block)
        # Occupied floor (intervals of the next line): the same block, no new retrieval.
        again = await think_memory_block(
            data, role="host", speaker="guest", visible_text="Sure, so", floor_state="occupied"
        )
        self.assertEqual(again, block)

    async def test_prefetch_makes_the_end_of_line_retrieval_a_cache_hit(self) -> None:
        memory, embedder = make_memory(chunk_size=5)
        lines = await heard_show(memory, 2)
        own = line("guest", "Let me come back to the bike lanes and the crash data, which matter here.")
        data = show(memory, lines[5:] + [own])
        calls = len(embedder.calls)
        prefetch_memory(data, "guest", own.text)
        await asyncio.sleep(0)  # the prefetch runs while the line is being disclosed
        self.assertEqual(len(embedder.calls), calls + 1)
        block = await think_memory_block(
            data, role="host", speaker="guest", visible_text=own.text, floor_state="free"
        )
        self.assertIn("bike lanes and local crash data", block)
        self.assertEqual(len(embedder.calls), calls + 1)  # the think call reused it


class SwitchTests(unittest.TestCase):
    def test_off_by_default(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TALKSHOW_PUBLIC_MEMORY", None)
            data, consumer = SimpleNamespace(public_memory=None), ConsoleSpeechConsumer()
            self.assertIsNone(attach_public_memory(data, consumer))
            self.assertIsNone(consumer.on_heard)

    def test_on_without_key_stays_off(self) -> None:
        env = {"TALKSHOW_PUBLIC_MEMORY": "1", "OPENAI_API_KEY": "", "TALKSHOW_MEMORY_EMBED_API_KEY": ""}
        with mock.patch.dict(os.environ, env):
            os.environ.pop("TALKSHOW_MEMORY_EMBED_BASE_URL", None)
            os.environ.pop("OPENAI_BASE_URL", None)
            data = SimpleNamespace(public_memory=None)
            self.assertIsNone(attach_public_memory(data, ConsoleSpeechConsumer()))

    def test_on_attaches_and_wires_the_consumer(self) -> None:
        with mock.patch.dict(os.environ, {"TALKSHOW_PUBLIC_MEMORY": "1", "OPENAI_API_KEY": "sk-test"}):
            data, consumer = SimpleNamespace(public_memory=None), ConsoleSpeechConsumer()
            memory = attach_public_memory(data, consumer)
        self.assertIsInstance(memory, PublicMemory)
        self.assertIs(data.public_memory, memory)
        self.assertIsNotNone(consumer.on_heard)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python
"""Run the long public-memory benchmark: build memory from each transcript, then let the
target agent answer every inserted human question.

Only the final answer is an agent call. Up to each question's insertion turn the
transcript is replayed into the memory variant (write path, no agent reasoning); then
each question independently reads the settled, read-only memory and the target
panelist answers it.

    python run.py                                   # all variants, all conversations
    python run.py --variants v4 v7 --convs 1 2      # subset
    python run.py --top-k 4 --out results/k4        # another config -> another dir

Output (``--out``, default ``results/``)::

    <variant>.jsonl                 one line per (benchmark, question): metadata for eval + answer
    details/run_config.json         memory + answer config of this result dir
    details/<variant>/contexts/<benchmark_id>.jsonl   full memory context each question got
    details/<variant>/states/<benchmark_id>.json      derived memory, maintenance log, write usage
    details/<variant>/turn_memory/<benchmark_id>.json  turn -> path of that turn's memory dump
    details/summary.json            per-variant aggregates (also printed)

Per-turn memory dumps (memory content right after every turn) go to
``--turn-memory-root`` (default ``turn_memory/`` here, or BENCH_TURN_MEMORY_DIR; large, not tracked)
under ``<result dir name>/<variant>/<benchmark_id>/turn_XXX.json``.

Resumable: questions already in ``<variant>.jsonl`` are skipped, so rerunning after a
failure only builds the missing conversations. ``--overwrite`` redoes the selected
(variant, conversation) pairs. A result dir holds one config; a different config needs
a different ``--out``. LLM/embedding calls are disk-cached (``cache/``).
"""

from __future__ import annotations

import argparse
import datetime as dt
import asyncio
import json
import logging
import os
import shutil
import sys
import traceback
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from memory_modules import VARIANTS, AnswerConfig, Answerer, Clients, MemoryConfig, Usage, build_memory  # noqa: E402
from memory_modules.config import QUERY_MODES  # noqa: E402
from memory_modules.data import BenchmarkItem, load_benchmark  # noqa: E402

log = logging.getLogger("run")

DEFAULT_OUT = HERE / "results"
DEFAULT_TURN_MEMORY_ROOT = Path(os.environ.get("BENCH_TURN_MEMORY_DIR") or HERE / "turn_memory")
# Config fields that change results (connection/throughput settings do not).
RESULT_CONFIG_KEYS = (
    "recent_n", "chunk_size", "top_k", "chunk_summary_min_words", "chunk_summary_max_words",
    "rolling_summary_max_words", "rolling_summary_batch", "manager_batch", "query_mode",
    "run_tag", "llm_model", "embedding_model",
)
# Question fields that are long free-text notes, not needed per result line.
DROP_QUESTION_KEYS = ("recent_context_solvability_assessment",)


# -- CLI ------------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--variants", nargs="+", default=["all"], help=f"{sorted(VARIANTS)} or 'all'")
    p.add_argument("--convs", nargs="+", type=int, default=None, help="benchmark ids (default: all)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="result dir (default: results/)")
    p.add_argument("--jobs", type=int, default=8, help="(variant, conversation) pairs run concurrently")
    p.add_argument("--overwrite", action="store_true", help="redo selected pairs even if answered")
    p.add_argument("--no-cache", action="store_true", help="bypass the LLM/embedding disk cache")
    p.add_argument(
        "--turn-memory-root", type=Path, default=DEFAULT_TURN_MEMORY_ROOT,
        help="where per-turn memory dumps go (default: %(default)s/<result dir name>)",
    )
    p.add_argument("--no-turn-memory", action="store_true", help="skip per-turn dumps (V4–V6 build faster)")
    g = p.add_argument_group("memory (defaults: memory_modules/config.py)")
    g.add_argument("--recent-n", type=int)
    g.add_argument("--chunk-size", type=int)
    g.add_argument("--top-k", type=int)
    g.add_argument("--manager-batch", type=int)
    g.add_argument("--rolling-summary-batch", type=int)
    g.add_argument("--rolling-summary-max-words", type=int)
    g.add_argument("--query-mode", choices=QUERY_MODES)
    g.add_argument("--run-tag", help="LLM cache namespace; change for an independent re-sample")
    g.add_argument("--llm-model", help="memory-construction model (default OPENAI_MODEL / gpt-6-luna)")
    g.add_argument("--embedding-model")
    g.add_argument("--max-concurrency", type=int, help="concurrent API requests")
    a = p.add_argument_group("answering agent")
    a.add_argument("--answer-model", help="default: the memory model")
    a.add_argument("--answer-max-words", type=int, default=AnswerConfig.max_words)
    args = p.parse_args(argv)
    if args.variants == ["all"]:
        args.variants = list(VARIANTS)
    unknown = set(args.variants) - set(VARIANTS)
    if unknown:
        p.error(f"unknown variants {sorted(unknown)}; choose from {sorted(VARIANTS)} or 'all'")
    if not args.out.is_absolute():
        args.out = Path.cwd() / args.out
    return args


def make_config(args: argparse.Namespace) -> MemoryConfig:
    return MemoryConfig().replace(
        recent_n=args.recent_n,
        chunk_size=args.chunk_size,
        top_k=args.top_k,
        manager_batch=args.manager_batch,
        rolling_summary_batch=args.rolling_summary_batch,
        rolling_summary_max_words=args.rolling_summary_max_words,
        query_mode=args.query_mode,
        max_concurrency=args.max_concurrency,
        run_tag=args.run_tag,
        llm_model=args.llm_model,
        embedding_model=args.embedding_model,
    )


def turn_memory_dir(root: Path, out: Path) -> Path:
    """``<root>/<result dir relative to this directory>``, e.g. .../turn_memory/results
    or .../turn_memory/results/k4, so each result dir gets its own dumps."""
    try:
        name = out.resolve().relative_to(HERE)
    except ValueError:
        name = Path(out.name)
    return root / name


def load_env() -> None:
    """Pick up OPENAI_* from the repo .env like the transcript generator does (env wins)."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(HERE.parents[1] / ".env", override=False)


# -- result files -----------------------------------------------------------------------


def result_config(config: MemoryConfig, answer_model: str, answer_cfg: AnswerConfig) -> dict[str, Any]:
    memory = {k: v for k, v in config.to_dict().items() if k in RESULT_CONFIG_KEYS}
    return {"memory": memory, "answer": {"model": answer_model, "max_words": answer_cfg.max_words}}


def check_run_config(out: Path, current: dict[str, Any]) -> None:
    path = out / "details" / "run_config.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != current:
            sys.exit(
                f"{out} holds results from a different config:\n  existing: {previous}\n  current:  {current}\n"
                "Use another --out for this config, or delete that directory to start over."
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, indent=1), encoding="utf-8")


def _row_key(row: dict[str, Any]) -> tuple[int, str]:
    return int(row["benchmark_id"]), str(row["question_id"])


class ResultFile:
    """``<out>/<variant>.jsonl``: one line per (benchmark_id, question_id)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows: dict[tuple[int, str], dict[str, Any]] = {}
        if path.exists():
            for line in path.open(encoding="utf-8"):
                if line.strip():
                    row = json.loads(line)
                    self.rows[_row_key(row)] = row

    def drop_benchmarks(self, ids: set[int]) -> None:
        self.rows = {k: v for k, v in self.rows.items() if k[0] not in ids}
        self.rewrite()

    def missing(self, item: BenchmarkItem) -> bool:
        return any((item.benchmark_id, q["question_id"]) not in self.rows for q in item.questions)

    def add(self, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            self.rows[_row_key(row)] = row
        with self.path.open("a", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    def rewrite(self) -> None:
        """Rewrite sorted and de-duplicated (appends may repeat a key after --overwrite)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for key in sorted(self.rows):
                fh.write(json.dumps(self.rows[key], ensure_ascii=False) + "\n")
        tmp.replace(self.path)


# -- one (variant, conversation) --------------------------------------------------------


def evidence_hit(question: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    """Evidence turns that reach the agent verbatim (recent window) or through retrieved
    items' provenance. V3's summary is not counted; for V5/V7 a hit means provenance,
    not that the detail survived summarization."""
    evidence = sorted(set(question.get("evidence_turns") or []))
    hit = set(evidence) & (set(ctx["recent_turns"]) | set(ctx["retrieved_turns"]))
    return {
        "evidence_recall": round(len(hit) / len(evidence), 4) if evidence else None,
        "evidence_hit_turns": sorted(hit),
    }


async def run_pair(
    variant: str,
    item: BenchmarkItem,
    config: MemoryConfig,
    clients: Clients,
    answerer: Answerer,
    results: ResultFile,
    details: Path,
    turn_root: Path | None,
) -> None:
    memory = build_memory(variant, config, clients)
    rows: list[dict[str, Any]] = []
    contexts: list[dict[str, Any]] = []

    # Per-turn memory dumps: <turn_root>/<variant>/<benchmark_id>/turn_XXX.json
    turn_paths: dict[int, str] = {}
    on_turn = None
    if turn_root is not None:
        turn_dir = turn_root / variant / str(item.benchmark_id)
        shutil.rmtree(turn_dir, ignore_errors=True)  # stale dumps from a failed/overwritten run
        turn_dir.mkdir(parents=True, exist_ok=True)

        def on_turn(mem, turn) -> None:
            path = turn_dir / f"turn_{turn.turn:03d}.json"
            path.write_text(
                json.dumps(mem.turn_snapshot(item.benchmark_id), ensure_ascii=False, indent=1), encoding="utf-8"
            )
            turn_paths[turn.turn] = str(path)

    observed = 0
    for insertion_turn, questions in item.questions_by_insertion():
        heard = item.turns_upto(insertion_turn)
        await memory.ingest(heard[observed:], on_turn=on_turn)
        observed = len(heard)
        for q in questions:
            ctx = await memory.build_context(q["question"], q.get("target_agent"))
            usage = Usage()
            answer = await answerer.answer(
                context=ctx,
                question=q["question"],
                target_agent=q["target_agent"],
                topic=item.topic,
                turns=heard,
                usage=usage,
            )
            ctx_dict = ctx.to_dict()
            rows.append(
                {
                    "benchmark_id": item.benchmark_id,
                    "question_id": q["question_id"],
                    "question_type": q.get("question_type"),
                    "target_agent": q.get("target_agent"),
                    "topic": item.topic,
                    **{k: v for k, v in q.items() if k not in DROP_QUESTION_KEYS},
                    "variant": variant,
                    "answer": answer,
                    "answer_model": answerer.model,
                    "memory_model": config.llm_model if memory.needs_clients else None,
                    **evidence_hit(q, ctx_dict),
                    "recent_turns": ctx_dict["recent_turns"],
                    "retrieved_turns": ctx_dict["retrieved_turns"],
                    "context_words": len(ctx_dict["rendered"].split()),
                    "answer_usage": usage.to_dict(),
                }
            )
            contexts.append({"question_id": q["question_id"], "answer": answer, "context": ctx_dict})
    ctx_path = details / variant / "contexts" / f"{item.benchmark_id}.jsonl"
    ctx_path.parent.mkdir(parents=True, exist_ok=True)
    ctx_path.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in contexts), encoding="utf-8")
    memory.dump(details / variant / "states" / f"{item.benchmark_id}.json")
    index_path = details / variant / "turn_memory" / f"{item.benchmark_id}.json"
    if turn_root is not None:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(
            json.dumps(
                {
                    "benchmark_id": item.benchmark_id,
                    "variant": variant,
                    "dir": str(turn_root / variant / str(item.benchmark_id)),
                    "turns": {str(t): p for t, p in sorted(turn_paths.items())},
                },
                indent=1,
            ),
            encoding="utf-8",
        )
    else:
        index_path.unlink(missing_ok=True)
    results.add(rows)  # last: a conversation counts as done only once all its answers are in
    u = memory.usage
    log.info(
        "%s conv %s: %d answers | memory llm %d calls (+%d cached), %d tokens",
        variant, item.benchmark_id, len(rows), u.llm_calls, u.llm_cache_hits,
        u.prompt_tokens + u.completion_tokens,
    )


# -- summary ------------------------------------------------------------------------------


def summarize(results: dict[str, ResultFile], details: Path, ids: list[int]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for variant, rf in results.items():
        rows = [r for k, r in sorted(rf.rows.items()) if k[0] in set(ids)]
        recalls = [r["evidence_recall"] for r in rows if r["evidence_recall"] is not None]
        by_type: dict[str, list[float]] = {}
        for r in rows:
            if r["evidence_recall"] is not None:
                by_type.setdefault(r["question_type"], []).append(r["evidence_recall"])
        write_usage: dict[str, int] = {}
        for bid in ids:
            state = details / variant / "states" / f"{bid}.json"
            if state.exists():
                for k, v in json.loads(state.read_text(encoding="utf-8"))["usage"].items():
                    write_usage[k] = write_usage.get(k, 0) + v
        summary[variant] = {
            "answered": len(rows),
            "evidence_recall": round(sum(recalls) / len(recalls), 4) if recalls else None,
            "evidence_recall_by_type": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_type.items())},
            "mean_context_words": round(sum(r["context_words"] for r in rows) / len(rows), 1) if rows else None,
            "memory_write_usage": write_usage,
        }
    return summary


def print_summary(summary: dict[str, Any], expected: int) -> None:
    print(f"\n{'variant':<8}{'answered':>12}{'evid.recall':>13}{'ctx words':>11}{'mem calls':>11}{'mem tokens':>12}")
    for variant, s in summary.items():
        u = s["memory_write_usage"]
        recall = "-" if s["evidence_recall"] is None else f"{s['evidence_recall']:.3f}"
        words = "-" if s["mean_context_words"] is None else f"{s['mean_context_words']:.0f}"
        tokens = u.get("prompt_tokens", 0) + u.get("completion_tokens", 0)
        print(f"{variant:<8}{s['answered']:>7}/{expected:<4}{recall:>13}{words:>11}"
              f"{u.get('llm_calls', 0):>11}{tokens:>12}")
    print("evid.recall: share of evidence turns in the recent window or retrieved items' provenance "
          "(v3 summary not counted). mem calls/tokens: new API usage this run (cache hits are free).")


# -- main -----------------------------------------------------------------------------------


async def main_async(args: argparse.Namespace) -> int:
    config = make_config(args)
    answer_cfg = AnswerConfig(model=args.answer_model, max_words=args.answer_max_words)
    items = load_benchmark(args.convs)
    ids = [i.benchmark_id for i in items]
    out: Path = args.out
    details = out / "details"
    turn_root = None if args.no_turn_memory else turn_memory_dir(args.turn_memory_root, out)
    if turn_root is not None:
        log.info("per-turn memory dumps: %s", turn_root)

    clients = Clients(config, use_cache=not args.no_cache)
    answerer = Answerer(clients.llm_for(answer_cfg.model), answer_cfg)
    check_run_config(out, result_config(config, answerer.model, answer_cfg))

    results = {v: ResultFile(out / f"{v}.jsonl") for v in args.variants}
    if args.overwrite:
        for rf in results.values():
            rf.drop_benchmarks(set(ids))
    jobs = [(v, item) for v in args.variants for item in items if results[v].missing(item)]
    log.info("results: %s | %d (variant, conversation) pairs to run, %d already answered",
             out, len(jobs), len(args.variants) * len(items) - len(jobs))

    limiter = asyncio.Semaphore(max(1, args.jobs))

    async def run(variant: str, item: BenchmarkItem) -> bool:
        async with limiter:
            try:
                await run_pair(variant, item, config, clients, answerer, results[variant], details, turn_root)
                return True
            except Exception:
                log.exception("%s conv %s failed", variant, item.benchmark_id)
                details.mkdir(parents=True, exist_ok=True)
                with (details / "errors.log").open("a", encoding="utf-8") as fh:
                    fh.write(f"=== {dt.datetime.now().isoformat(timespec='seconds')} "
                             f"{variant} conv {item.benchmark_id}\n{traceback.format_exc()}\n")
                return False

    ok = await asyncio.gather(*(run(v, i) for v, i in jobs))
    for rf in results.values():
        rf.rewrite()

    summary = summarize(results, details, ids)
    (details / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print_summary(summary, sum(len(i.questions) for i in items))
    print(f"\nresults: {out}")
    failed = ok.count(False)
    if failed:
        print(f"{failed} (variant, conversation) pair(s) failed; rerun the same command to retry only those")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    load_env()
    sys.exit(asyncio.run(main_async(parse_args(argv))))


if __name__ == "__main__":
    main()

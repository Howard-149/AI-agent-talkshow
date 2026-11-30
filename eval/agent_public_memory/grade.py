#!/usr/bin/env python
"""Grade the benchmark answers with an LLM judge (reference answer in the judge's context).

Reads ``<results>/<variant>.jsonl`` written by ``run.py`` and grades every answer against
its reference answer, grading points and the transcript evidence turns. The judge never
sees which variant produced an answer.

    python grade.py                                    # all variants in results/
    python grade.py --judge-model gpt-5.5 --variants v4 v7
    python grade.py --results results/k4               # another result dir
    python grade.py --judge-tag s2                     # independent re-sample of the judge

Output (``--out``, default ``<results>/judge/<judge model>[__<tag>]/``)::

    <variant>.jsonl        one line per question: labels, scores, judge rationale
    derived_points.json    grading points derived from the reference answer for questions
                           that have none (shared by every variant)
    judge_config.json      judge model / tag of this dir
    summary.json           per-variant and per-type aggregates
    summary.md             the same as Markdown tables

Scores (all per question, then averaged over questions):

    score       0-100  grading-point coverage (covered 1, partial 0.5, missing/contradicted 0);
                       false-premise / unanswerable answers that accept the premise score 0
    correct     %      judge's binary verdict
    overall     0-10   judge's holistic score
    fabricated  %      answers with an unsupported claim about what was said earlier
    abstained   %      answers that say they do not remember
    premise     %      false-premise / unanswerable answers that clearly reject the premise

Resumable: answers already graded are skipped. Judge calls are disk-cached (``cache/``).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from memory_modules import VARIANTS, Clients, MemoryConfig, Usage  # noqa: E402
from memory_modules.data import BenchmarkItem, load_benchmark  # noqa: E402
from memory_modules.judge import (  # noqa: E402
    RECALL,
    derive_points,
    judge_answer,
    question_kind,
    type_label,
)

log = logging.getLogger("grade")

DEFAULT_RESULTS = HERE / "results"
TYPE_ORDER = ("Factual Recall", "Argument Recall", "Multi-turn Reasoning", "False Premise", "Unanswerable")
BOOTSTRAP = 2000


# -- CLI ------------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--results", type=Path, default=DEFAULT_RESULTS, help="answers dir written by run.py")
    p.add_argument("--variants", nargs="+", default=["all"], help="variants to grade (default: all found)")
    p.add_argument("--judge-model", default=None, help="default: JUDGE_MODEL, else OPENAI_MODEL")
    p.add_argument("--judge-tag", default="", help="cache namespace; change for an independent re-sample")
    p.add_argument("--out", type=Path, default=None, help="default: <results>/judge/<model>[__<tag>]")
    p.add_argument("--max-concurrency", type=int, default=16, help="concurrent API requests")
    p.add_argument("--overwrite", action="store_true", help="re-grade answers already graded")
    p.add_argument("--no-cache", action="store_true", help="bypass the judge disk cache")
    args = p.parse_args(argv)
    if not args.results.is_absolute():
        args.results = Path.cwd() / args.results
    found = [v for v in VARIANTS if (args.results / f"{v}.jsonl").exists()]
    if args.variants == ["all"]:
        args.variants = found
    missing = [v for v in args.variants if v not in found]
    if missing:
        p.error(f"no answers for {missing} in {args.results} (found: {found})")
    if not args.variants:
        p.error(f"no <variant>.jsonl answer files in {args.results}")
    return args


def load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(HERE.parents[1] / ".env", override=False)


def judge_model_name(args: argparse.Namespace) -> str:
    import os

    return (args.judge_model or os.environ.get("JUDGE_MODEL", "").strip()
            or MemoryConfig().llm_model)


def default_out(results: Path, model: str, tag: str) -> Path:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", model)
    return results / "judge" / (f"{name}__{tag}" if tag else name)


def check_judge_config(out: Path, current: dict[str, Any]) -> None:
    path = out / "judge_config.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != current:
            sys.exit(
                f"{out} holds grades from a different judge config:\n  existing: {previous}\n"
                f"  current:  {current}\nUse another --out or delete that directory."
            )
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, indent=1), encoding="utf-8")


# -- files ----------------------------------------------------------------------------


def _key(row: dict[str, Any]) -> tuple[int, str]:
    return int(row["benchmark_id"]), str(row["question_id"])


def read_jsonl(path: Path) -> dict[tuple[int, str], dict[str, Any]]:
    rows: dict[tuple[int, str], dict[str, Any]] = {}
    if path.exists():
        for line in path.open(encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                rows[_key(row)] = row
    return rows


def write_jsonl(path: Path, rows: dict[tuple[int, str], dict[str, Any]]) -> None:
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for key in sorted(rows):
            fh.write(json.dumps(rows[key], ensure_ascii=False) + "\n")
    tmp.replace(path)


# -- grading --------------------------------------------------------------------------


def question_index(items: list[BenchmarkItem]) -> dict[tuple[int, str], tuple[BenchmarkItem, dict[str, Any]]]:
    return {(item.benchmark_id, str(q["question_id"])): (item, q) for item in items for q in item.questions}


async def ensure_points(
    llm: Any, index: dict[tuple[int, str], tuple[BenchmarkItem, dict[str, Any]]], path: Path, usage: Usage
) -> dict[str, list[str]]:
    """Grading points per question: given ones, else derived once and saved."""
    derived: dict[str, list[str]] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    todo = [(k, q) for k, (_, q) in index.items() if not q.get("grading_points") and f"{k[0]}/{k[1]}" not in derived]
    if todo:
        log.info("deriving grading points for %d question(s) without them", len(todo))
        results = await asyncio.gather(*(derive_points(llm, {**q, "benchmark_id": k[0]}, usage) for k, q in todo))
        for (k, _), points in zip(todo, results):
            derived[f"{k[0]}/{k[1]}"] = points
        path.write_text(json.dumps(derived, indent=1, ensure_ascii=False), encoding="utf-8")
    points: dict[str, list[str]] = {}
    for k, (_, q) in index.items():
        given = [str(p) for p in q.get("grading_points") or [] if str(p).strip()]
        points[f"{k[0]}/{k[1]}"] = given or derived[f"{k[0]}/{k[1]}"]
    return points


def evidence_turns(item: BenchmarkItem, question: dict[str, Any]) -> list:
    wanted = {int(t) for t in question.get("evidence_turns") or []}
    return [t for t in item.turns if t.turn in wanted]


async def grade_variant(
    variant: str,
    answers: dict[tuple[int, str], dict[str, Any]],
    graded: dict[tuple[int, str], dict[str, Any]],
    index: dict[tuple[int, str], tuple[BenchmarkItem, dict[str, Any]]],
    points: dict[str, list[str]],
    llm: Any,
    out_path: Path,
    usage: Usage,
) -> int:
    todo = [k for k in answers if k not in graded and k in index]
    unknown = [k for k in answers if k not in index]
    if unknown:
        log.warning("%s: %d answer(s) with no matching benchmark question, skipped: %s", variant, len(unknown), unknown[:5])
    failed = 0

    async def one(key: tuple[int, str]) -> None:
        nonlocal failed
        item, question = index[key]
        row = answers[key]
        pts = points[f"{key[0]}/{key[1]}"]
        try:
            verdict = await judge_answer(
                llm, {**question, "benchmark_id": key[0]}, pts, evidence_turns(item, question),
                str(row.get("answer") or ""), usage,
            )
        except Exception:
            log.exception("%s %s/%s: judge failed", variant, *key)
            failed += 1
            return
        graded[key] = {
            "benchmark_id": key[0],
            "question_id": key[1],
            "variant": variant,
            "question_type": type_label(question),
            "kind": question_kind(question),
            "target_agent": question.get("target_agent"),
            "grading_points": pts,
            "points_derived": not question.get("grading_points"),
            "answer": row.get("answer"),
            "evidence_recall": row.get("evidence_recall"),
            "context_words": row.get("context_words"),
            **verdict,
        }
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(graded[key], ensure_ascii=False) + "\n")

    if todo:
        log.info("%s: grading %d answer(s) (%d already graded)", variant, len(todo), len(answers) - len(todo))
        await asyncio.gather(*(one(k) for k in todo))
    write_jsonl(out_path, graded)
    return failed


# -- summary --------------------------------------------------------------------------


def mean_ci(values: list[float], seed: int = 0) -> tuple[float | None, float | None, float | None]:
    if not values:
        return None, None, None
    arr = np.asarray(values, dtype=float)
    if len(arr) == 1:
        return float(arr[0]), None, None
    rng = np.random.default_rng(seed)
    boots = arr[rng.integers(0, len(arr), size=(BOOTSTRAP, len(arr)))].mean(axis=1)
    return float(arr.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _pct(values: list[bool]) -> float | None:
    return round(100 * sum(values) / len(values), 1) if values else None


def _avg(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def summarize(graded: dict[str, dict[tuple[int, str], dict[str, Any]]], expected: int) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for variant, rows_by_key in graded.items():
        rows = list(rows_by_key.values())
        score, lo, hi = mean_ci([100 * r["score"] for r in rows])
        non_recall = [r for r in rows if r["kind"] != RECALL]
        by_type: dict[str, Any] = {}
        for label in TYPE_ORDER:
            sub = [r for r in rows if r["question_type"] == label]
            if sub:
                by_type[label] = {
                    "n": len(sub),
                    "score": round(100 * _avg([r["score"] for r in sub]), 1),
                    "correct": _pct([r["correct"] for r in sub]),
                    "evidence_recall": _avg([r["evidence_recall"] for r in sub if r.get("evidence_recall") is not None]),
                }
        summary[variant] = {
            "graded": len(rows),
            "expected": expected,
            "score": None if score is None else round(score, 1),
            "score_ci95": None if lo is None else [round(lo, 1), round(hi, 1)],
            "correct": _pct([r["correct"] for r in rows]),
            "overall": None if not rows else round(_avg([r["overall"] for r in rows]), 2),
            "fabricated": _pct([r["fabricated"] for r in rows]),
            "abstained": _pct([r["abstained"] for r in rows]),
            "premise_rejected": _pct([r["premise_handling"] == "rejected" for r in non_recall]),
            "evidence_recall": _avg([r["evidence_recall"] for r in rows if r.get("evidence_recall") is not None]),
            "context_words": None if not rows else round(_avg([r["context_words"] or 0 for r in rows]), 1),
            "by_type": by_type,
        }
    return summary


def _fmt(value: Any, spec: str = "") -> str:
    return "-" if value is None else format(value, spec)


def summary_markdown(summary: dict[str, Any], config: dict[str, Any]) -> str:
    lines = [
        "# Memory benchmark: LLM-judge scores",
        "",
        f"Judge: `{config['judge_model']}`" + (f" (tag `{config['judge_tag']}`)" if config["judge_tag"] else "")
        + f" · answers: `{config['results']}`",
        "",
        "| Variant | Graded | Score (95% CI) | Correct % | Overall /10 | Fabricated % | Abstained % "
        "| Premise rejected % | Evid. recall | Ctx words |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for v, s in summary.items():
        ci = f" [{s['score_ci95'][0]:.1f}, {s['score_ci95'][1]:.1f}]" if s["score_ci95"] else ""
        lines.append(
            f"| {v} | {s['graded']}/{s['expected']} | {_fmt(s['score'], '.1f')}{ci} | {_fmt(s['correct'])} "
            f"| {_fmt(s['overall'])} | {_fmt(s['fabricated'])} | {_fmt(s['abstained'])} "
            f"| {_fmt(s['premise_rejected'])} | {_fmt(s['evidence_recall'], '.3f')} | {_fmt(s['context_words'], '.0f')} |"
        )
    types = [t for t in TYPE_ORDER if any(t in s["by_type"] for s in summary.values())]
    lines += ["", "## Score by question type (0-100)", "",
              "| Variant | " + " | ".join(f"{t} (n={next(s['by_type'][t]['n'] for s in summary.values() if t in s['by_type'])})" for t in types) + " |",
              "|---|" + "---|" * len(types)]
    for v, s in summary.items():
        cells = [_fmt(s["by_type"].get(t, {}).get("score"), ".1f") for t in types]
        lines.append(f"| {v} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Score: grading-point coverage per answer (covered 1, partial 0.5, missing/contradicted 0); a "
        "false-premise/unanswerable answer that accepts the premise scores 0. CI: bootstrap over questions. "
        "Fabricated: answer makes an unsupported claim about what was said earlier. Premise rejected: share of "
        "false-premise/unanswerable answers. Evid. recall: from run.py (retrieval only, v3 summary not counted).",
    ]
    return "\n".join(lines) + "\n"


def print_summary(summary: dict[str, Any]) -> None:
    print(f"\n{'variant':<8}{'graded':>9}{'score':>8}{'95% CI':>15}{'correct%':>10}{'overall':>9}"
          f"{'fabric%':>9}{'abstain%':>10}{'premise%':>10}{'recall':>8}")
    for v, s in summary.items():
        ci = f"[{s['score_ci95'][0]:.1f},{s['score_ci95'][1]:.1f}]" if s["score_ci95"] else "-"
        print(f"{v:<8}{s['graded']:>5}/{s['expected']:<3}{_fmt(s['score'], '.1f'):>8}{ci:>15}"
              f"{_fmt(s['correct']):>10}{_fmt(s['overall']):>9}{_fmt(s['fabricated']):>9}"
              f"{_fmt(s['abstained']):>10}{_fmt(s['premise_rejected']):>10}{_fmt(s['evidence_recall'], '.3f'):>8}")


# -- main -----------------------------------------------------------------------------


async def main_async(args: argparse.Namespace) -> int:
    model = judge_model_name(args)
    out: Path = args.out or default_out(args.results, model, args.judge_tag)
    judge_config = {"judge_model": model, "judge_tag": args.judge_tag, "results": str(args.results)}
    check_judge_config(out, judge_config)

    config = MemoryConfig().replace(run_tag=args.judge_tag or None, max_concurrency=args.max_concurrency)
    clients = Clients(config, use_cache=not args.no_cache)
    llm = clients.llm_for(model)
    usage = Usage()

    items = load_benchmark()
    index = question_index(items)
    points = await ensure_points(llm, index, out / "derived_points.json", usage)

    graded: dict[str, dict[tuple[int, str], dict[str, Any]]] = {}
    failed = 0
    for variant in args.variants:
        out_path = out / f"{variant}.jsonl"
        graded[variant] = {} if args.overwrite else read_jsonl(out_path)
        if args.overwrite:
            out_path.unlink(missing_ok=True)
    answers = {v: read_jsonl(args.results / f"{v}.jsonl") for v in args.variants}
    results = await asyncio.gather(*(
        grade_variant(v, answers[v], graded[v], index, points, llm, out / f"{v}.jsonl", usage)
        for v in args.variants
    ))
    failed = sum(results)

    summary = summarize(graded, len(index))
    (out / "summary.json").write_text(json.dumps({"config": judge_config, "variants": summary}, indent=1),
                                      encoding="utf-8")
    (out / "summary.md").write_text(summary_markdown(summary, judge_config), encoding="utf-8")
    print_summary(summary)
    print(f"\njudge {model}: {usage.llm_calls} calls (+{usage.llm_cache_hits} cached), "
          f"{usage.prompt_tokens + usage.completion_tokens} tokens")
    print(f"grades: {out}  (summary.md for tables)")
    if failed:
        print(f"{failed} answer(s) could not be graded; rerun the same command to retry only those")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    load_env()
    sys.exit(asyncio.run(main_async(parse_args(argv))))


if __name__ == "__main__":
    main()

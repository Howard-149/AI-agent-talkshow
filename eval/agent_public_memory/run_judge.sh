#!/usr/bin/env bash
# LLM-as-a-judge for every memory variant's answers (results/<variant>.jsonl from run_all.sh).
# The judge gets the question, the reference answer, the grading points and the transcript
# evidence turns, then the answer (never the variant name).
#
#   export OPENAI_API_KEY=...                      # read from the environment (or the repo .env)
#   bash eval/agent_public_memory/run_judge.sh                          # judge model: JUDGE_MODEL, else OPENAI_MODEL
#   JUDGE_MODEL=gpt-5.5 bash eval/agent_public_memory/run_judge.sh
#   bash eval/agent_public_memory/run_judge.sh --variants v4 v7         # extra args go to grade.py
#   bash eval/agent_public_memory/run_judge.sh --results results/k4     # another answer dir
#   bash eval/agent_public_memory/run_judge.sh --judge-tag s2           # independent re-sample of the judge
#
# Output: results/judge/<judge model>/{<variant>.jsonl, summary.md, summary.json}.
# Rerunning resumes: answers already graded are skipped. See `python grade.py -h`.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

if [[ -z "${OPENAI_API_KEY:-}" ]] && ! grep -qs '^OPENAI_API_KEY=.\+' "$REPO/.env"; then
  echo "Set OPENAI_API_KEY (environment or $REPO/.env)" >&2
  exit 1
fi

export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://api.openai.com/v1}"
export OPENAI_MODEL="${OPENAI_MODEL:-gpt-6-luna}"
export JUDGE_MODEL="${JUDGE_MODEL:-${OPENAI_MODEL}}"

if [[ "${JUDGE_MODEL}" == "${OPENAI_MODEL}" ]]; then
  echo "note: judge model ${JUDGE_MODEL} is also the answer/memory model; set JUDGE_MODEL to use a different one" >&2
fi

PYTHON="${PYTHON:-python}"
cd "$HERE"
exec "$PYTHON" grade.py "$@"

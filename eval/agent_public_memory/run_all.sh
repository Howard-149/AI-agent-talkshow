#!/usr/bin/env bash
# Run every memory variant (v1–v7) on every benchmark conversation and write
# results/<variant>.jsonl (one line per benchmark question, with the agent's answer).
#
#   export OPENAI_API_KEY=...            # or put it in the repo .env
#   bash eval/agent_public_memory/run_all.sh                     # all variants, all conversations
#   bash eval/agent_public_memory/run_all.sh --convs 1 2         # extra args go to run.py
#   bash eval/agent_public_memory/run_all.sh --top-k 4 --out results/k4
#
# Rerunning resumes: already-answered questions are skipped. See `python run.py -h`.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

if [[ -z "${OPENAI_API_KEY:-}" ]] && ! grep -qs '^OPENAI_API_KEY=.\+' "$REPO/.env"; then
  echo "Set OPENAI_API_KEY (environment or $REPO/.env)" >&2
  exit 1
fi

export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://api.openai.com/v1}"
export OPENAI_MODEL="${OPENAI_MODEL:-gpt-6-luna}"
export PLTM_EMBEDDING_MODEL="${PLTM_EMBEDDING_MODEL:-text-embedding-3-large}"

PYTHON="${PYTHON:-python}"
cd "$HERE"
exec "$PYTHON" run.py --variants all "$@"

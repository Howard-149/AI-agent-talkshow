#!/usr/bin/env bash
# Generate a 200-turn ghost-mode conversation for every topic in topics.txt,
# in order, skipping topics that already have a complete run in conversations/.
#
# A topic counts as done when some conversations/*.meta.json has the exact same
# "topic" and "status": "complete" (and turns_written >= --turns). Failed or
# interrupted runs are ignored, so they get regenerated.
#
# Usage:
#   bash eval/agent_public_memory/benchmark/generation/gen_all_conversations.sh [gen_conversation.py args...]
# e.g.
#   bash eval/agent_public_memory/benchmark/generation/gen_all_conversations.sh --backend openai
#   bash eval/agent_public_memory/benchmark/generation/gen_all_conversations.sh --llm-base-url http://127.0.0.1:8001/v1
#
# Env overrides:
#   TOPICS_FILE  (default: benchmark/topics.txt)
#   OUT_DIR      (default: benchmark/conversations)
#   TURNS        (default: 200)
#   PYTHON       (default: python; activate the talkshow env first)
#   STOP_ON_FAIL=1  stop at the first failed topic (default: keep going)

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(dirname "$SCRIPT_DIR")"
TOPICS_FILE="${TOPICS_FILE:-$BENCH_DIR/topics.txt}"
OUT_DIR="${OUT_DIR:-$BENCH_DIR/conversations}"
TURNS="${TURNS:-200}"
STOP_ON_FAIL="${STOP_ON_FAIL:-0}"

if [[ -z "${PYTHON:-}" ]]; then
    PYTHON=python
fi

[[ -f "$TOPICS_FILE" ]] || { echo "topics file not found: $TOPICS_FILE" >&2; exit 1; }
mkdir -p "$OUT_DIR"
trap 'echo; echo "interrupted by user, stopping batch" >&2; exit 130' INT

# Exit 0 if OUT_DIR already holds a complete run for topic $1.
is_done() {
    "$PYTHON" - "$OUT_DIR" "$1" "$TURNS" <<'PY'
import json, sys
from pathlib import Path
out_dir, topic, turns = Path(sys.argv[1]), sys.argv[2].strip(), int(sys.argv[3])
for meta in out_dir.glob("*.meta.json"):
    try:
        m = json.loads(meta.read_text())
    except Exception:
        continue
    if (str(m.get("topic", "")).strip() == topic
            and m.get("status") == "complete"
            and int(m.get("turns_written") or 0) >= turns):
        sys.exit(0)
sys.exit(1)
PY
}

mapfile -t TOPICS < <(sed -e 's/\r$//' -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' "$TOPICS_FILE" \
                      | grep -v -e '^$' -e '^#')
total=${#TOPICS[@]}
done_n=0; skipped=0; failed=()

echo "topics: $total  turns: $TURNS  out: $OUT_DIR  python: $PYTHON"
for i in "${!TOPICS[@]}"; do
    topic="${TOPICS[$i]}"
    tag="[$((i + 1))/$total]"
    if is_done "$topic"; then
        echo "$tag skip (already complete): $topic"
        skipped=$((skipped + 1))
        continue
    fi
    echo "$tag generating: $topic"
    if "$PYTHON" "$SCRIPT_DIR/gen_conversation.py" \
            --topic "$topic" --turns "$TURNS" --out-dir "$OUT_DIR" "$@"; then
        done_n=$((done_n + 1))
    else
        rc=$?
        echo "$tag FAILED (exit $rc): $topic" >&2
        failed+=("$topic")
        # 3 = LLM endpoint unreachable: every later topic would fail the same way.
        if [[ $rc -eq 3 ]]; then
            echo "LLM endpoint unreachable, stopping batch (pass --backend openai or --llm-base-url ...)" >&2
            break
        fi
        if [[ "$STOP_ON_FAIL" == "1" ]]; then
            break
        fi
    fi
done

echo
echo "summary: generated $done_n, skipped $skipped, failed ${#failed[@]} (of $total)"
for t in "${failed[@]}"; do echo "  failed: $t"; done
[[ ${#failed[@]} -eq 0 ]]

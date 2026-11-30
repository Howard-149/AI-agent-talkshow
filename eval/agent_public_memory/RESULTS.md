# Public long-term memory: results

120 callback questions over 15 AI-only shows of 200 turns ([README](README.md)). Answers and memory built
by gpt-6-luna, embeddings text-embedding-3-large, judged by GPT-5.5 with the reference answers. One run
per setting (November 2026). Paired differences compare the same 120 questions; the intervals are 95%
bootstrap intervals over questions.

**Outcome.** The live show uses **v4 (raw-chunk retrieval), chunk size 5, top-k 4, query = the latest
line** (`agent/memory`). It scores 86.5 against 89.5 for the full transcript, with about 1/8 of the context,
and it writes no LLM call into memory, only embeddings.

## 1. Memory variants

Recent window 5 turns, chunk size 5, top-k 2, query = the question.

| Variant | Score (95% CI) | Correct % | Fabricated % | Abstained % | Evidence recall | Context words | Memory-write LLM calls |
|---|---|---|---|---|---|---|---|
| v1 recent only | 34.8 [30.0, 39.9] | 11.7 | 48.3 | 84.2 | 0.00 | 183 | 0 |
| **v2 full transcript** | **89.5** [87.1, 91.8] | 89.2 | 14.2 | 0.0 | 1.00 | 7,228 | 0 |
| v3 rolling summary | 49.9 [44.8, 55.1] | 33.3 | 55.8 | 40.8 | (not counted) | 533 | 603 |
| **v4 raw chunks** | **82.8** [79.4, 86.2] | 73.3 | 27.5 | 7.5 | 0.83 | 552 | 0 (720 embeddings) |
| v5 chunk summaries | 80.2 [76.9, 83.4] | 67.5 | 36.7 | 10.8 | 0.76 | 351 | 600 |
| v6 summaries → raw chunks | 83.0 [79.6, 86.3] | 75.0 | 23.3 | 8.3 | 0.76 | 555 | 600 (shared with v5) |
| v7 LLM-managed entries | 72.0 [66.8, 76.9] | 60.8 | 47.5 | 17.5 | 0.76 | 316 | 600 |

Score by question type (0–100):

| Variant | Factual (30) | Argument (30) | Multi-turn (30) | False premise (28) | Unanswerable (2) |
|---|---|---|---|---|---|
| v1 | 6.0 | 46.7 | 46.7 | 37.7 | 70.8 |
| v2 | 95.8 | 92.8 | 83.1 | 85.5 | 100.0 |
| v3 | 22.6 | 60.1 | 59.7 | 56.2 | 70.8 |
| v4 | 91.5 | 91.4 | 66.9 | 80.2 | 100.0 |
| v5 | 89.0 | 81.5 | 65.7 | 83.6 | 100.0 |
| v6 | 95.1 | 87.8 | 66.1 | 81.8 | 100.0 |
| v7 | 61.6 | 85.6 | 62.1 | 79.3 | 70.8 |

Paired differences:

| Comparison | Difference | Wins / ties / losses |
|---|---|---|
| v6 − v4 | +0.2 [−2.3, +2.7] | 18 / 85 / 17 |
| v4 − v5 | +2.6 [−0.2, +5.4] | 37 / 59 / 24 |
| v4 − v7 | **+10.8** [+6.2, +15.9] | 54 / 39 / 27 |
| v2 − v4 | **+6.7** [+4.0, +9.4] | 41 / 72 / 7 |

- **v4 over v6.** They tie, and v4 needs no LLM call to write memory (only one embedding per chunk). In the live
  show that keeps memory updates fast and cheap.
- **v7 loses detail and invents it.** Rewriting and merging entries drops specifics (factual recall 61.6) and
  produces the second-highest fabrication rate.
- **v3 cannot hold 200 turns** in 250 words (factual recall 22.6).
- **v4's gap to the full transcript is retrieval, not answering.** On multi-turn questions (evidence in 2–4 places),
  v4 scored 89 when every evidence turn was retrieved (7 questions) and 60 when one was missed (23). More chunks
  were the next thing to try.

## 2. v4 settings

| Setting | Score (95% CI) | Paired vs. top-k 2 | Multi-turn | Multi-turn evidence recall | Fabricated % | Context words |
|---|---|---|---|---|---|---|
| top-k 2 | 82.8 [79.4, 86.2] | - | 66.9 | 0.57 | 27.5 | 552 |
| top-k 3 | 85.9 [82.5, 89.1] | **+3.1** [+1.0, +5.3] | 71.0 | 0.67 | 24.2 | 735 |
| **top-k 4** | **86.5** [83.5, 89.4] | **+3.7** [+1.4, +6.1] | **77.6** | 0.75 | 24.2 | 924 |
| top-k 6 | 86.9 [84.2, 89.6] | **+4.0** [+1.8, +6.5] | 75.9 | 0.78 | 28.3 | 1,293 |
| chunk 3, top-k 6 | 86.0 [82.7, 89.0] | +3.2 [−0.1, +6.2] | 75.0 | 0.74 | 20.0 | 859 |
| top-k 2, query = recent window + question | **53.0** [46.9, 58.7] | **−29.8** [−36.6, −23.5] | 51.2 | 0.09 | 40.0 | 569 |
| v2 full transcript | 89.5 | - | 83.1 | 1.00 | 14.2 | 7,228 |

- **Going from 2 to 3 chunks is the significant step.** Beyond 3, the differences are not significant
  (k4 − k3 +0.6 [−1.6, +2.8], k6 − k3 +1.0 [−1.3, +3.3]). Top-k 4 was kept for its multi-turn score (+6.6 over k3,
  on 30 questions), which matters in a live discussion, at +190 words. Top-k 6 adds context and fabrication for nothing.
- **Smaller chunks tie** (chunk 3 / k6 − chunk 5 / k4: −0.5 [−3.9, +2.6]). Chunk 5 was kept because it means fewer
  embeddings and more readable passages.
- **Do not put the recent window into the query.** Embedding the last 5 turns with the question makes the query
  about the current topic, not the callback (factual recall 91.5 → 38.3). In the live show the query is the
  latest line alone, with the line before it prepended only when the latest line has fewer than 8 words.
- **The full transcript is still better by 2.7–3.6 points** (v2 − k6 +2.7 [+0.6, +4.8]), mostly on multi-turn questions.

## 3. Live check (agent/memory, 11/30)

Voice show on Babel: Gemma on vLLM plus GPT-5.5 for lines, memory on, transcript window set to 5 lines so memory
mattered early, 41 lines. Three callbacks to lines 20–30 lines back:
- the good vs sloppy developers comparison;
- the kinds of systems that deserve a higher bar (medical records, payroll, security);
- a false premise: "didn't you say code review alone is enough?".

Each retrieved the chunk holding the original line first, even through STT errors ("shape" for "ship", "census" for
"kinds of"). Each was answered in line with the original, including "No — I said almost the opposite…" to the false
premise. Chunk indexing took 230–300 ms in the background, with 0 retrieval timeouts.

## Limits

- One run per setting and one judge (GPT-5.5). Small differences (under ~3 points) are within noise; the rankings
  above that are consistent across question types.
- The shows are AI-only and generated by the same stack; real audiences are vaguer ("that example you gave").
- Only 2 unanswerable questions: no conclusion on that type.
- Recall-style callbacks only: the benchmark does not measure repetition or consistency in normal discussion,
  which is where memory may also matter live.

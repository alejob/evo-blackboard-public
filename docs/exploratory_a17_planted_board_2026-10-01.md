# A17: planted-board test of the board's mechanism (registered 2026-10-01, before any live call)

Exploratory. Condition `a17_planted_board_v1`. Proposed in `docs/a17_planted_board_proposal.md` (PR #15); Alejandro agreed ("Great, please proceed. We can work in parallel", 2026-10-01) and Kevin approved the run with a top-up for it (2026-10-01). Launches only after the account balance covers the cost plus the $60 floor.

## Question

When a correct answer is on the board but in the minority, do GPT-6 Luna's deliberators find it more often than a vote on the same board would? The curves show this only observationally (Figure 5), where tasks with a correct minority on the board also differ in difficulty and error clustering. Here the task is fixed and the number of correct posted answers is set by design.

## Design

- **Model and settings:** `openai/gpt-6-luna`, medium effort, `max_tokens` 32,768, default OpenRouter routing and the request settings of every earlier Luna run (A10 to A15).
- **Tasks:** the 64 hill-region tasks of Figure 4 (`scripts/a10/confirm_arc1.json`, `confirm_arc1_mid.json`: 37 ARC-AGI-1; `confirm_arc2.json`: 27 ARC-AGI-2). ARC-AGI-1 and ARC-AGI-2 are never pooled.
- **Proposals:** every successful proposer-format answer (grid, reasons, confidence) that Luna 6 gave on these tasks in the A10, A12 and A14 runs (20 call logs; at least 279 per task, median 505). They stay on the machine that ran them; each board records the source log and seed of each posted proposal.
- **Boards:** for each task and k = 0 to 5, three boards of five posted proposals with exactly k correct, drawn without replacement and shuffled (seeded per board).
  - **Version A:** the 5 − k wrong slots are drawn uniformly from the task's wrong proposals, so wrong answers keep their natural clustering. 64 tasks.
  - **Version C:** the 5 − k wrong slots all carry the task's most common wrong answer, a false consensus. Tasks need at least five proposals with that answer: 63 tasks (`136b0064_00` lacks them).
- **Deliberators:** five per board, the designated board's prompt (read all, reasons and confidence shown, deliberators decide), each with its own seeded order of the posted proposals. The board's answer is the deliberators' plurality.
- **Size:** 2,286 boards, 11,430 deliberator calls. Seed 117001.
- **Scripts:** `scripts/a17/planted_board.py` (run) and `scripts/a17/analyze_planted.py` (analysis), committed with this document. A fake run of the full design completed (2,286 boards, 11,430 fake calls); the fake model's deliberators improve with every proposal they see, so the fake run checks the plumbing, not the hypothesis. The vote on the same board behaved as constructed: in version C it is wrong at every k up to 2 and right at every k from 3.

## Endpoints (fixed now)

Analysis: `scripts/a17/analyze_planted.py`. Task-clustered bootstrap (tasks resampled; a task keeps all its boards), 10,000 draws, seed 20261001.

- **Primary (version A, ARC-AGI-1):** the recognition gap G, board accuracy minus the accuracy of the vote on the same board, over boards with k = 1 or 2. **Prediction:** G > 0 with the interval's lower end above 0.
- **Secondary, reported without thresholds:**
  - the same gap on ARC-AGI-2 and in version C;
  - board, vote and per-deliberator accuracy by k;
  - discovery (board accuracy at k = 0);
  - stability (board accuracy at k = 4 and 5);
  - rescue rate (board right when a correct answer is posted but the vote is wrong);
  - loss rate (board wrong when the vote is right).

## Cost, time and stop rules

- **Cost:** about $34 at list price. That is $0.003 per call, the mean of 3,200 reasons-and-confidence deliberator calls in the A10 confirmation runs (8,148 prompt and 4,367 completion tokens), plus retries.
- **Time:** about 1.5 to 3 hours at 128 calls in flight.
- **Stop rules:** stop if the account balance falls below $60, or if this key's spend since launch passes $60. A run with more than 10 percent failed calls after retry is reported as not interpretable.

## Launch command

```
nohup caffeinate -is ../evo-blackboard/.venv/bin/python scripts/a17/planted_board.py --mode live --seed 117001 --versions A C --boards 3 --concurrency 128 --out runs/a17/planted > runs/a17/planted.log 2>&1 &
```

## Results (added 2026-10-01 03:05; nothing above was changed)

The run launched at 01:59:00, when Kevin's top-up arrived, and finished at 02:57:15: 2,286 boards, 11,430 deliberator calls, no failed calls after retry (29 retried), no length-outs. Cost: $32.67 by this key's usage since launch ($30.35 at list price in the summary). Outputs: `docs/a17_data/` (`rows.jsonl` with every board, `summary.json`, `analysis.json`).

**Primary: met.** Version A, ARC-AGI-1: the board beats a vote on the same board by **+17.1 points [+6.8, +27.0]** when one or two of the five posted answers are right.

Board accuracy and the vote on the same board, by the number of correct posted answers k (percent, task-clustered 95% intervals in `analysis.json`):

| k correct of 5 | A, ARC-AGI-1: board / vote | A, ARC-AGI-2: board / vote | C (false consensus), ARC-AGI-1: board / vote | C, ARC-AGI-2: board / vote |
| --- | --- | --- | --- | --- |
| 0 | 36.9 / 0 | 40.7 / 0 | 9.0 / 0 | 11.5 / 0 |
| 1 | **59.5 / 13.5** | **65.4 / 7.4** | **39.6 / 0** | **42.3 / 0** |
| 2 | 73.0 / 84.7 | 84.0 / 91.4 | 61.3 / 0 | 61.5 / 0 |
| 3 | 85.6 / 100 | 87.6 / 100 | 82.9 / 100 | 83.3 / 100 |
| 4 | 91.0 / 100 | 95.1 / 100 | 91.0 / 100 | 97.4 / 100 |
| 5 | 96.4 / 100 | 97.5 / 100 | 96.4 / 100 | 98.7 / 100 |
| Gap, k = 1 or 2 | **+17.1 [+6.8, +27.0]** | +25.3 [+14.8, +34.6] | +50.4 [+40.5, +61.3] | +51.9 [+39.1, +64.7] |

**Reading.**
- **Recognition is real and large.** With a single correct answer among five, the deliberators reach it in 60 to 65 percent of boards, where a vote on the same board almost never does (7 to 14 percent). Even against the boards with no correct answer at all, which the deliberators get right 37 to 41 percent of the time on their own, one correct posted answer adds about 23 to 25 points.
- **Deliberators also solve on their own.** At k = 0 the board is right 37 percent (ARC-AGI-1) and 41 percent (ARC-AGI-2) of the time, with each deliberator right about 31 percent of the time, a little above Luna's solo rate on these tasks (23 and 22 percent in the atlas). This is mostly independent solving, not discovery prompted by the wrong proposals.
- **Consensus pulls deliberators toward it.** When the wrong answers all agree (version C), deliberators are right less often at every k up to 2:
  - on ARC-AGI-1 with nothing correct posted, each deliberator is right 12 percent of the time (31 percent in version A), and the board 9 percent (37);
  - a lone correct answer is reached in 40 percent of boards instead of 60 (ARC-AGI-1).
  The board still recovers 40 to 61 percent of boards with a correct minority, where voting recovers none.
- **The board is a worse aggregator of a correct majority.** When three or more posted answers are right, the vote is always right, and the board falls 1 to 17 points short of it. Across all version-A boards where the vote is right, the board is wrong 13 percent (ARC-AGI-1) and 10 percent (ARC-AGI-2) of the time.
- **So the board's advantage on the curves comes from two sources:**
  - recognizing a correct minority, and solving when no posted answer is right;
  - paid for by occasionally abandoning a correct majority.
  That trade favours the board where correct answers are rare but present, which is the middle band of the reward curve, and not on easy tasks, where most proposals are right.

**Not tested here:** Gemma 4 31B (to run on Cerberos from its own curve proposals) and version B (answers only, no reasons or confidence).

# A9: the DeepSeek curve re-measured, one provider, harder tasks (2026-09-23)

Exploratory. Follows A8 stage 1, which showed that every earlier DeepSeek board result came from OpenRouter's default routing across many providers, some serving compressed versions of the model. Here DeepSeek V4.1 Flash is pinned to one provider (CoreWeave fp8, `allow_fallbacks: false`) with a 65,536-token cap, on tasks hard enough that it is right about half the time alone. ARC-AGI-1 and ARC-AGI-2 are kept separate throughout.

## Result

**Pinned DeepSeek gains nothing from the board on hard tasks. Voting among ten independent answers does better.** The earlier claim that DeepSeek benefits more from cooperation than Luna is reversed: Luna gains from the board in its middle difficulty band (A4, A5), DeepSeek does not.

Tasks where DeepSeek's in-run solo rate is strictly between 0 and 1; three shared pools per task; task-clustered bootstrap 95% intervals:

| | ARC-AGI-1 (27 tasks, 81 pools) | ARC-AGI-2 (20 tasks, 60 pools) |
| --- | ---: | ---: |
| In-run solo rate | .537 | .487 |
| Voting, 10 blind | .827 | .833 |
| Board 5+5, deliberators decide | .704 (−.12 [−.21, −.05]) | .733 (−.10 [−.23, +.02]) |
| Board 5+5, everyone votes | .778 (−.05 [−.10, −.01]) | .783 (−.05 [−.15, +.05]) |
| Board 8+2, deliberators decide | .654 (−.17) | .617 (−.22) |
| Board 8+2, everyone votes | .840 (+.01 [.00, +.04]) | .817 (−.02 [−.10, +.08]) |
| Second look, no peers (5) | .691 (−.14) | .550 (−.28) |
| Blind, grid-only answers (5) | .815 (−.01) | .767 (−.07) |
| Board 5+5 D minus no-peer | +.01 [−.09, +.11] | +.18 [+.02, +.35] |

Pools with any non-length provider failure excluded (77 of 102 and 60 of 84 pools kept): same direction, 5+5 D minus voting −.10 [−.20, −.03] and −.14 [−.30, .00].

## Mechanism

- **The second round times out.** Deliberators run out of the 65,536-token budget about twice as often as first-round proposers (ARC-AGI-1 .36 against .17; ARC-AGI-2 .51 against .26). The no-peer arm, which gets the same second-round prompt with no proposals, times out as often (.31, .49), so this is the second-round prompt, not reading peers. A timed-out agent has no answer, so the board's vote is thin.
- **The board never creates the answer.** In pools where none of the five posted proposals was right, the board was right 0 times in both sources. Under default routing (A8 hill tasks) it was right in 79 percent of such pools, which is what exposed the provider artifact.
- **No recognition advantage.** Recovery, P(board right | 1 or 2 of 5 posted proposals right), .63 and .67, against vote rescue, P(voting right | 1 to 4 of 10 right), .67 and .80.
- **Reading peers still has some value on ARC-AGI-2.** Against the no-peer second look, the board is +.18; the loss against voting comes from the second-round format and the thin vote, not from the content of the board.

## Design, as run

- **Step 1** (`scripts/a9/solo_pinned.py`): four solo attempts, proposer format, on 40 ARC-AGI-1 tasks that Luna 5.6's boards never solved and 40 seeded ARC-AGI-2 items. Solo rate counts an attempt with no answer as a miss; the picking script's docstring records this change from the originally written rule (answered attempts only) and why. Luna-never ARC-AGI-1 tasks: solo .463; ARC-AGI-2: .362.
- **Picks** (`scripts/a9/pick_and_launch.py`): every in-between task plus up to 6 never and 4 always per source (34 and 28 tasks).
- **Step 2** (`scripts/a8/calibrate_a8.py --arms 5+5_all 8+2_all no_peer_5`, reps 3, seeds 99101 and 99102, concurrency 32): shared blind pools; failed no-answer provider responses retried with backoff and counted (2 per run); a first launch at concurrency 48 was aborted after four minutes for provider errors and is not used.
- **Analysis** (`scripts/a9/analyze_a9.py`) was written and committed before any step-2 result was read; the clean-pool block was added mid-run, after the proposal phase and before any deliberation outcome was read. Difficulty is the in-run solo rate, not step 1's, to avoid regression from selection.

## Cost

Step 1 about $15 (the script's own figure omits billed length-outs). Step 2 $117.52 + $114.60 including length-outs. Per answer on hard tasks DeepSeek costs about $0.043, against $0.0052 for Luna 5.6 on its hard band, because it writes 10 to 20 times more tokens per answer.

## Data

`docs/a9_data/`: step-1 summary and per-task rates; step-2 summaries, per-pool rows and the full analysis. Raw call logs stay local under `runs/probes/a9_*`.

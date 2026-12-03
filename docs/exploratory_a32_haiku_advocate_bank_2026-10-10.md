# A32: the devil's advocate on Claude Haiku 5.5's banked pools (registered 2026-10-10 at 18:14 EDT, before any call)

Exploratory. Kevin's go, 2026-10-10: "Let's do the three-role run. You can register and send the $11 step." It changes no earlier result. It builds on A30 (pull request 30).

## Why

The paper's three-role result (A28) shows voters giving way to boards and boards gaining a devil's advocate, each where it pays, in one run on GPT-6 Luna. To test the same thing on Haiku we first need to know where each role pays for Haiku. Voting and the plain board are measured on Haiku's pools (A30). The advocate has never been run on Haiku.

This step measures it, on the pools Haiku already has. It is the measurement A28's design was built from: all three institutions on the same natural pools. From it come the environments, thresholds, power and price of a three-role evolution, which will be registered separately and brought to Kevin before any of its calls.

## What is fixed before the run

- **Haiku's task classes** (`docs/a32_data/haiku_task_classes.json`, from `scripts/a32/classify_tasks.py`): A25's rule and A28's environments, applied to all 36,966 proposer answers Haiku has on file for the 158 tasks.
  - **Trap** (3 or more of 5 random answers agree on a wrong answer in at least 30% of boards): **35 tasks**, against Luna's 13. Haiku's wrong answers agree far more often.
  - **Hill** (not a trap, solo rate .05 to .5): 31. **Easy** (solo rate above .5): 61. **Hard** (below .05): 31.
  - About 26 of the 35 trap tasks are ones Haiku solves at most 5% of the time, so the right answer is rarely among the posted five.
- **What is already measured on these pools** (voting among 10 and the plain 5 + 5 board; pool-weighted, task-clustered 95% intervals):

  | Environment | Tasks | Pools | Pools with a 3-of-5 consensus (leader wrong) | Voting | Plain board | Board minus voting |
  | --- | --- | --- | --- | --- | --- | --- |
  | Trap | 35 | 185 | 141 (126) | 11.9% | 22.7% | +10.8 [+3.0, +19.0] |
  | Hill | 31 | 363 | 98 (21) | 57.3% | 60.9% | +3.6 [−3.4, +10.2] |
  | Easy | 61 | 193 | 177 (4) | 99.0% | 98.5% | −0.5 [−3.1, +1.6] |
  | Hard | 31 | 123 | 17 (17) | 2.4% | 9.8% | +7.3 [+1.8, +13.7] |

## Design

- **Pools:** Haiku's 864 natural 10-agent pools from A30: the reward curve (158 tasks, 3 pools each) and the confirmation pools (39 tasks, 10 each). Each is rebuilt from the call logs and checked against the committed rows, or the run refuses (`scripts/a32/common.haiku_pools`).
- **The advocate board:** A22's, unchanged (`scripts/a22/advocate.run_board`): on the pool's five posted answers, 1 devil's advocate makes the strongest honest case against the leading answer, and 4 deciders read the proposals and the case and answer; the board's answer is their plurality. A22's prompts, shown-order rule and seed rule; seed 132001.
- **On every pool,** as in A22's curve part, so the always-on board and the triggered one (advocate where 3 or more posted answers agree, the plain board elsewhere) can both be read.
- **Calls:** 864 advocates and 3,456 deciders, 4,320 in all.
- **Model, request and transport** as in A30 (Haiku 5.5 on Anthropic's endpoint, temperature 1.0, medium effort, 32,768 tokens; the Batch API with the answer cache, stragglers of up to 200 sent synchronously, the circuit breaker). Two waves: the advocates, then the deciders.

## Endpoints (`scripts/a32/analyze_a32.py`; task-clustered bootstrap, 10,000 draws, seed 20261010)

All descriptive: this is a measurement for a design.

- By environment and over all pools: voting, the plain board, the always-on advocate board and the triggered advocate board; board minus voting; triggered advocate minus board.
- On consensus pools: advocate board minus plain board, by whether the leading answer is right.
- **Go indicator, A25's rule:** on the Trap tasks' consensus pools, the advocate board beats the plain board by at least 5 points with the interval above 0. Luna's value on its trap boards was +9.5 [+2.5, +17.5].
- **What decides the three-role evolution** is not this indicator alone but the replay built on this bank (A28's method): the evolution will be proposed only if the replay gives it at least .80 power at the banked effect for both of its primaries. Otherwise the result here is the finding, and the choice goes back to Kevin.

**Predictions, recorded before the run:**

1. On Trap consensus pools where the leading answer is wrong, the advocate board beats the plain board.
2. On Easy pools the triggered advocate board is not below the plain board by more than 2 points.
3. The go indicator is met.

## Cost and stop rules

- **Projected:** about $11 at batch prices. **Ceiling:** $20 of this run's own spending, read from its batch ledger. **Balance floor:** $60.
- **Watcher:** `python scripts/a32/run_and_watch.py --detach`.

## Checks before launch

- Offline tests: the advocates go out as one wave and the deciders as the next, and reading the boards afterwards sends nothing; the analysis on made-up rows; the pool loader against the A30 runs.
- The whole pipeline was run offline on all 864 pools with fake advocate replies.
- No live smoke test: a batch wave can take a day. The first wave is the check, guarded by the circuit breaker and the answer cache, as in A30's stage 2.

---

# Results (2026-10-10; run 18:14:45 to 18:39:55 EDT)

**The run.** 4,320 calls as registered (864 advocates, 3,456 deciders), in two batch waves, 25 minutes. Two calls ran out of tokens and were retried; none failed after retry; every advocate's case was readable. Cost: **$7.70** (the run's own batch ledger), against $11 projected. Data: `docs/a32_data/` (`rows.jsonl`, `summary.json`, `batch_ledger.jsonl`, `analysis.json`).

## The three institutions on the same 864 pools

Pool-weighted accuracy; differences with task-clustered 95% intervals.

| Environment | Tasks | Pools | Voting | Plain board | Advocate board, triggered | Advocate board, always on | Board minus voting | Triggered advocate minus board |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Trap | 35 | 185 | 11.9% | 22.7% | 28.6% | 30.3% | +10.8 [+3.0, +20.5] | **+5.9 [−1.1, +12.7]** |
| Hill | 31 | 363 | 57.3% | 60.9% | 61.7% | 58.7% | +3.6 [−3.5, +10.5] | +0.8 [−1.0, +3.0] |
| Easy | 61 | 193 | 99.0% | 98.5% | 97.9% | 96.9% | −0.5 [−2.7, +1.6] | −0.5 [−2.2, +1.1] |
| Hard | 31 | 123 | 2.4% | 9.8% | 8.9% | 7.3% | +7.3 [+1.8, +13.5] | −0.8 [−2.4, 0.0] |
| All | 158 | 864 | 49.1% | 53.8% | 55.2% | 53.8% | +4.8 [+0.9, +8.5] | +1.4 [−0.4, +3.4] |

On pools where 3 or more of the 5 posted answers agree (advocate board minus plain board):

| | Pools | All | Leading answer wrong | Leading answer right |
| --- | --- | --- | --- | --- |
| Trap | 141 (126 wrong) | **+7.8 [−1.6, +17.0]** | +7.9 [−1.8, +18.0] | +6.7 [0.0, +16.7] |
| Hill | 98 (21 wrong) | +3.1 [−4.0, +11.1] | 0.0 [−13.6, +15.0] | +3.9 [−4.2, +13.1] |
| Easy | 177 (4 wrong) | −0.6 [−2.5, +1.2] | 0.0 (4 pools) | −0.6 [−1.8, 0.0] |
| All | 433 (168 wrong) | +2.8 [−0.9, +6.5] | +5.4 [−2.5, +13.3] | +1.1 [−1.5, +4.1] |

**Go indicator (A25's rule): not met.** On the Trap tasks' consensus pools the advocate board is 7.8 points above the plain board, above the 5-point bar, but the interval includes 0. Luna's value was +9.5 [+2.5, +17.5].

**Why the interval is wide.** On those 141 pools the advocate turned a wrong board right 15 times and a right board wrong 4 times. Eleven of the 15 rescues are on three tasks (2f0c5170, 73c3b0d8, c92b942c: 4, 4 and 3 pools); three of the 4 losses are on one (1ae2feb7). The gain is real on a few tasks and absent on most: about 26 of the 35 trap tasks are ones Haiku almost never solves, so there is nothing for an advocate to rescue the board to.

**Predictions.**

1. *On Trap consensus pools where the leading answer is wrong, the advocate board beats the plain board.* Direction held (+7.9 points); not established (interval includes 0).
2. *On Easy pools the triggered advocate board is not below the plain board by more than 2 points.* Held (−0.5).
3. *The go indicator is met.* **Not held.**

**Reading.** The pattern is Luna's, weaker and noisier: the advocate helps where Haiku's wrong answers herd, does nothing on the hill tasks and costs about half a point where voting is already right. The always-on board is worse than the triggered one in every environment except Trap, as on Luna. The plain board's premium over voting sits on the Trap and Hard tasks (+10.8, +7.3), not on Hill.

## The replay: is a three-role evolution on Haiku worth proposing?

`scripts/a32/replay.py` (A28's replay and rules, unchanged, on these 864 pools; `docs/a32_data/pool_bank.jsonl`, `design_trap_easy_*.json`). Design as A28's: Trap against Easy, 12 generations, 36 boards a generation, population 12, every group a pure voter at the start, a random-parent control in lockstep.

| Seeds | P1 (board): power at the banked effect / at half | P2 (advocate): power at the banked effect / at half | Both met, tasks resampled | Price (mean, 95th percentile) |
| --- | --- | --- | --- | --- |
| 24 | 1.00 / 1.00 | **.99** / .44 | .79 | $180, $186 |
| 16 | 1.00 / 1.00 | .94 / .34 | .75 | $120, $125 |
| 12 | 1.00 / .98 | .85 / .28 | .67 | $90, $94 |

- **The registered bar (.80 power at the banked effect for both primaries) is cleared** at 24 seeds, and also at 16 and 12.
- **The banked effect is itself uncertain** (the go indicator above). The column "both met, tasks resampled" allows for that: 1,000 worlds in which each environment's tasks are redrawn with replacement, one whole experiment replayed in each, against the thresholds fixed on the real bank. At 24 seeds both primaries are met in 79% of worlds (the board primary in 96%, the advocate primary in 81%).
- Predicted shares at 24 seeds (bank): boards hold 64% of the Trap populations over generations 1 to 11 and 90% at the end, against 13% and 16% on Easy; advocates are 43% of Trap's board groups (66% of all groups at the end), against 11% on Easy.
- Price at Haiku's batch price from the banked tokens (the plain board $0.006 to $0.008 a board, the advocate board $0.006 to $0.007). No proposer calls: boards are drawn from the 36,966 answers already on file (at least 90 a task in both environments). Running every institution on every board would cost $247.
- Tokens lost to retried calls are 0.3% of the total in both A30's board calls and this run's (6 length-outs in 8,640 calls).

The three-role evolution is registered separately (A33) and goes to Kevin before any of its calls.

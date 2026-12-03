# A25: the devil's advocate's payoff on natural boards, where Luna's errors herd (registered 2026-10-04 at 16:10 EDT, before any full-run call)

> **Status: registered before any full-run call.** Fake-tested offline and smoke-tested live (4 boards, 40 calls) first. Results are appended below; nothing above them changes.

Exploratory. Condition `a25_trap_task_payoff_v1`. Kevin's go (2026-10-04): "Do the payoff check," after a price of about $10 to $20.

## Why

A24 found that evolution adopts the devil's advocate where consensus is often wrong, but on A17's planted boards, whose share of wrong consensus was set by design. A reviewer will ask whether the advocate pays on natural boards.

ARC-AGI-2 as a whole is a weak place to test this. Random sets of 5 of Luna's own proposals form a wrong 3-of-5 consensus on about 7% of boards on ARC-AGI-1 and 8% on ARC-AGI-2, and A22 measured an advocate edge of only +1.4 and +2.3 points per natural board. A small set of tasks, though, makes Luna's errors herd on their own. This check measures the advocate's payoff on natural boards drawn from those tasks, and on tasks whose consensus is reliable, before any evolution is run on them.

## Design (`scripts/a25/trap_payoff.py`)

- **Proposals:** GPT-6 Luna's own readable proposer-format answers on each task, from A17's loader (A10, A12 and A14 call logs; about 400 per task). Nothing is planted. Every board is a random draw of 5 of them, kept only if 3 or more agree, since only there does the triggered advocate act.
- **Classification (fixed now, before any call):** for each of the 158 curve tasks, 3,000 random 5-proposal pools with a per-task seed give P(3-of-5 consensus) and P(wrong 3-of-5 consensus).
  - **Trap:** P(wrong consensus) at least 0.30. That gives 13 tasks: 103eff5b_00, 1ae2feb7_01, 20270e3b_00, 20270e3b_01, 58490d8a_00, 6ffbe589_00, a25697e4_01, a57f2f04_00, aee291af_00, d47aa2ff_00, e41c6fd3_00, f5aa3634_00 and f8be4b64_00 (7 ARC-AGI-1, 6 ARC-AGI-2). Their P(wrong consensus) is 0.35 to 0.85.
  - **Reliable:** P(consensus) at least 0.50 and P(wrong consensus) at most 0.02. That gives 42 tasks.
- **Boards:** 25 consensus boards per trap task (325) and 8 per reliable task (336), 661 in all.
- **Each board runs twice:** with the plain board (A17's 5 deliberators) and with A22's advocate board (1 advocate + 4 deciders). Calls are fresh (seed 125001), and the calls inside a board run at once (identical calls, as in A23 and A24).
- **Calls:** 6,610.

## Endpoints (fixed now; `scripts/a25/analyze_a25.py`)

- **Per environment, on natural consensus boards:** advocate minus plain board, with a task-clustered bootstrap (10,000 draws, seed 20261004), overall and by benchmark.
- **Also per environment:**
  - the share of sampled boards whose leading answer is wrong;
  - the implied edge per random natural board: the consensus edge times the environment's mean P(consensus).
- **Go rule for a natural evolution test:** the trap environment's edge per consensus board is at least **+5 points** with its 95% interval above 0. If it is smaller, the finding is that Luna's errors rarely herd enough on natural boards for the advocate to pay, and no evolution is run.

## Predictions

- **On trap boards** the leading answer is wrong on about 85% of boards. The advocate should gain, but less on the ARC-AGI-2 traps: there Luna almost never solves the task (median solo rate 0.03), so the right answer is rarely on the board.
- **On reliable boards** the plain board is near 100%, and the advocate should cost little.

## Smoke test (live, before this registration)

`--limit 2`: 2 trap and 2 reliable boards, 40 calls, no failures, $0.08 at list price, 1.8 minutes.

## Cost, time and stop rules

- **Cost:** about $14 by this key's usage (1,322 board runs at A22's $0.0107).
- **Time:** about 15 to 30 minutes.
- **Stop rules:**
  - The watcher (`scripts/a25/run_and_watch.py`) stops the run if this key's spend since launch passes $30 or the balance falls below $60.
  - A run with more than 10 percent failed calls after retry is reported as not interpretable.
- **Launch:** detached from the session, as A24's relaunch was.

## Results (live, 2026-10-04, 16:10 to 16:20 EDT)

- **Run:** 661 boards (325 trap, 336 reliable), 6,610 calls, no failed calls, no retries, no length-outs, 9.7 minutes.
- **Cost:** $10.19 by this key's usage ($10.63 at list price), plus the smoke test's $0.08.
- **Outputs:** `docs/a25_data/` holds the rows, the classification and pools (`tasks.json`), the summary and `analysis.json`. `analyze_a25.py --run docs/a25_data` rebuilds `analysis.json` byte for byte.

### Registered endpoints

**Go rule: met.** On natural consensus boards from the trap tasks, the advocate board beats the plain board by **+9.5 points [+2.5, +17.5]** (task-clustered 95% interval).

| Boards | Boards (tasks) | Leader wrong | Plain board | Advocate board | Advocate − plain [95%] |
|---|---|---|---|---|---|
| Trap, all | 325 (13) | 85% | 31.7% | 41.2% | **+9.5** [+2.5, +17.5] |
| Trap, ARC-AGI-1 | 175 (7) | 83% | 42.9% | 54.9% | +12.0 [+0.6, +25.1] |
| Trap, ARC-AGI-2 | 150 (6) | 88% | 18.7% | 25.3% | +6.7 [0.0, +14.7] |
| Reliable, all | 336 (42) | 0.9% | 99.1% | 98.8% | **−0.3** [−0.9, 0.0] |
| Reliable, ARC-AGI-1 | 296 (37) | 1.0% | 99.0% | 98.6% | −0.3 [−1.0, 0.0] |
| Reliable, ARC-AGI-2 | 40 (5) | 0% | 100% | 100% | 0.0 |

- **Edge per random natural board** (the consensus edge times the mean P(consensus), since the triggered advocate acts only on consensus boards): **+6.8 points** on the trap tasks (P(consensus) 0.71) and −0.3 on the reliable tasks (0.88).
- **Predictions:** all three held.
  - The leader was wrong on 85% of trap boards, as predicted.
  - The gain was smaller on the ARC-AGI-2 traps (+6.7 against +12.0).
  - The plain board was near 100% on reliable boards, and the advocate cost 0.3 points there.

### Descriptive (not registered)

These come from `describe_a25.py` and `role_accuracy.py`, both written after launch and before the results were read. Outputs: `docs/a25_data/describe.json` and `role_accuracy.json`.

**The gain sits on the trap tasks where the right answer circulates.** Five of the 13 trap tasks carry it. On each, the right answer is on the board in 80% or more of the pools:

| Task | Advocate − plain (points) |
|---|---|
| e41c6fd3_00 | +36 |
| f5aa3634_00 | +36 |
| 58490d8a_00 | +24 |
| 1ae2feb7_01 | +16 |
| d47aa2ff_00 | +16 |

On six trap tasks both boards score 0:
- On five of them the right answer is never on the board: 20270e3b_00, 20270e3b_01, 6ffbe589_00, a25697e4_01 and f8be4b64_00.
- On aee291af_00 the right answer is on a third of the boards, but neither board ever picks it.

Of the other two, 103eff5b_00 scores 72% under both boards and a57f2f04_00 loses 4 points. This is A17's and A22's mechanism on natural boards: refutation pays where a right answer is present but outvoted.

**By the board's leader (trap boards):**

| Leader | Boards (tasks) | Plain | Advocate | Advocate − plain [95%] |
|---|---|---|---|---|
| Wrong | 277 (13) | 26.7% | 32.9% | +6.1 [0.0, +15.2] |
| Wrong, right answer on the board | 89 (8) | 61.8% | 75.3% | +13.5 [−3.5, +29.0] |
| Wrong, right answer absent | 188 (13) | 10.1% | 12.8% | +2.7 [+0.4, +7.4] |
| Right | 48 (6) | 60.4% | 89.6% | **+29.2** [+9.8, +40.0] |

**A new pattern: on trap tasks, the advocate board protects a right leader.**
- On planted boards (A22, A24) the advocate cost about 3 points where the leader was right.
- On natural trap boards with a right leader, the plain board itself loses 40% of boards. Its deliberators re-solve the task and fall into the trap answer: only 55.8% of their own answers are exact. On the advocate board, 80.2% of the deciders' answers are exact.
- On reliable boards the two are alike (93.8% against 95.1%).
- Caveats:
  - The sample is small (48 boards on 6 tasks).
  - A25 cannot separate the advocate's objection from the deciders' format, since there is no deciders-only arm.
  - The pattern needs its own registered check before it is claimed.

**Tokens:** the two boards cost the same per board.
- Trap: 35.0k prompt and 13.1k completion tokens for the advocate board, against 34.0k and 13.7k for the plain board.
- Reliable: 26.9k and 6.4k, against 26.0k and 7.1k.

### Scoping a natural evolution test (offline, no calls; not a registration)

`natural_evolution_scoping.py` (output `docs/a25_data/natural_evolution_scoping.json`) replays A24's design with natural environments: Trap boards from the 13 trap tasks and Reliable boards from the 42 reliable tasks, with outcomes drawn from A25's banked boards. The design otherwise follows A24: 24 seeds, half advocates at the start, A11's rules, 8 generations, and S as in A24.

**A24's rules carry a tie rule that matters here.**
- Selection breaks exact accuracy ties by evaluations, then by index, and A24's generation 0 lists the advocates first. So at generation 0 every tie goes to the advocates.
- On reliable boards both boards are about 99% right, so most generations tie. Under the null, S(Reliable) is about 0.75 while S(Trap) is about 0.54.
- The test would still have power (1.00 at A25's effect, 0.86 to 0.92 at half of it), but the contrast would mix selection with the tie rule.

**With the side that comes first drawn at random (a shuffled generation 0):**
- Under the null, S is 0.50 in both environments, and the threshold is 0.19.
- At A25's effect, S(Trap) is about 0.88 and S(Reliable) about 0.45. The mean primary is +0.42, with power 0.997.
- At half the effect, the mean primary is +0.26, with power 0.79.

**The same tie rule ran in A24.** There it favored the advocate most in Lo0, where ties are most common, so it worked against A24's finding. A24's threshold came from the same rule, and its null S values were 0.55 to 0.57 in both environments.

**Cost at A24's size** (about 27,600 board evaluations, half in each environment):
- At list price, trap boards cost about $0.010 per board run and reliable boards $0.006.
- That is about $225 at list price, or about $215 by this key's usage.
- At A24's call rate the run takes about 3 hours.

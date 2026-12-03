# A24: does evolution adopt the devil's advocate where consensus is often wrong? A better-powered design (registered 2026-10-04 at 08:29 EDT, before any full-run call)

> **Status: registered before any full-run call.** Code fake-tested offline and smoke-tested live (120 calls) first. Results are appended below; nothing above them changes.

Exploratory. Condition `a24_advocate_evolution_v2`. Kevin's go (2026-10-04): "I topped up ... Let's do 24 seeds. It'd be really cool to get an adversary evolution because then we'd have three roles and we'd be closer to the pin factory." The price was about $300.

## Why a second design

A23's live evolution moved the right way, but neither of its registered tests was met at 8 or 16 seeds:
- the 16-seed mean D(Hi) − D(Lo) was +0.120, against 0.1429;
- selection fixed the advocate in 7 of 16 Hi populations and 1 of 16 Lo populations.

A design study on A23's outcome bank (replays only, no model calls; assuming half the bank's effect, about what A23 saw live) found three free changes that lift the 16-seed power from about 0.51 to about 0.86:
1. **Compare the selection arms across environments directly** (S below), instead of subtracting each environment's random-parent control. Those controls drift widely and add only noise. Under the null both environments share the same selection and mutation process, so the Hi − Lo contrast needs no control to be centered at 0.
2. **A clean contrast:** Lo0, where consensus is never wrong (0 of 36 boards), instead of 4 of 36. Live, A23's advocate cost only about 2 points where the leader was right, so a Lo with some wrong boards was close to neutral.
3. **Half the groups start with the advocate,** so selection acts from generation 1.

Lowering the mutation rate made power worse, and larger populations made no real difference.

## Design (A23's code and rules, three changes)

- **Gene:** one, the advocate (0 = plain board, 1 = the advocate board: 1 devil's advocate + 4 deciders).
- **Boards:** A23's 1,060 planted ARC-AGI-1 consensus boards (3 or more of 5 posted answers agree): 666 with a right leader, 394 with a wrong one.
- **Environments:** 36 boards per generation, drawn fresh each generation.
  - **Lo0:** 0 of the 36 boards have a wrong leader.
  - **Hi:** 27 of the 36 do.
- **A11's rules** (`scripts/a23/common.evolve`, unchanged except for the start):
  - population 12; the top 4 are kept; 8 offspring by crossover; the gene flips with probability 0.1;
  - ranking on the current generation;
  - a random-parent control in lockstep;
  - 8 generations.
  - **New:** 6 of the 12 groups in each arm start with the advocate (`--initial 0.5`).
- **Evaluation:** each genotype present in either arm is evaluated once per board per generation with fresh calls, shared by its copies and both arms. The calls inside a board run at once, with at most 320 calls in flight.
- **Seeds:** 124101 to 124124 (24 per environment, 48 populations). The call-seed tag is 124100, so no call repeats an A23 call.
- **Runner:** `scripts/a23/evolve.py --envs Lo0 Hi --initial 0.5 --tag 124100`.
  - The defaults are unchanged: A23's analysis still rebuilds byte for byte.
  - A test checks the half start and the unchanged default.

## Endpoints (fixed now)

- **S:** per environment and seed, the mean over generations 1 to 7 of the selection arm's advocate share.
- **Primary:** the mean over the 24 seeds of **S(Hi) − S(Lo0)**, seeds paired. **Met** if it exceeds **0.1314**.
  - That is the 95th percentile of the same statistic under the bank null, where both genotypes draw from the plain board's three bank outcomes (`scripts/a24/thresholds.py`, computed before any live call).
  - Power: 1.00 against the bank's draws and **0.95** against half the bank's effect.
- **Secondary, descriptive** (`scripts/a24/analyze_a24.py`):
  - per environment, the mean S with a seed bootstrap interval;
  - the number of seeds with S(Hi) > S(Lo0);
  - A23's D (selection minus control) per environment and its Hi − Lo0 contrast;
  - final counts of populations at 75% advocates or more, and at 25% or fewer;
  - the control's mean share;
  - selection minus control mean accuracy;
  - the live payoff of the advocate and its break-even share.

## Predictions (fixed now, from the bank)

- **Mean S:** Hi about 0.80 against Lo0 about 0.30 at the bank's effect; 0.71 against 0.42 at half of it. Under the null both are about 0.55 to 0.57.
- **Primary met.**
- **In Lo0** the advocate should mostly die out; **in Hi** it should mostly fix.

## Smoke test (live, before this registration)

Lo0, seed 124199, 6 boards per generation, 2 generations, half start: 24 evaluations, 120 calls, no failures, $0.24 at list price, 3.3 minutes. Generation 0 had 6 of 12 advocates in both arms, as designed.

## Cost, time and stop rules

- **Cost:** about $295 at A22's $0.0107 per 5-call board. The full-size fake run made 27,612 evaluations (138,060 calls).
- **Time:** about 2.5 to 4 hours, with 384 boards and 320 calls in flight.
- **Stop rules:**
  - The watcher (`scripts/a24/run_and_watch.py`) stops the run if this key's spend since launch passes $360 or the balance falls below $60. The balance before launch was $633.72.
  - A run with more than 10 percent failed calls after retry is reported as not interpretable.

## Launch commands (from the worktree root)

The first line is the watcher. The second line is the analysis.

```
caffeinate -is ../evo-blackboard/.venv/bin/python -u scripts/a24/run_and_watch.py > runs/a24/watch_stdout.log 2>&1
../evo-blackboard/.venv/bin/python scripts/a24/analyze_a24.py --evolve runs/a24/evolve --out runs/a24/analysis.json
```

## Fake run (offline, before any live call)

All 48 populations ran with the fake model: 27,612 evaluations and 138,060 calls in 1.1 minutes, each starting at a share of 0.5. `analyze_a24.py` produced every endpoint.

## Aborted first launch (added 2026-10-04 08:45, before any result was computed)

- **What happened:** the run launched at 08:30:37. At about 08:39 a reset of the Claude Code session ended the session's process tree, the watcher and the evolution with it.
- **How far it got:** generation 0 was under way, with 1,143 of its 3,456 board evaluations done. No generation record was written and nothing was analyzed.
- **Cost:** $13.25 by this key's usage.
- **The partial logs are kept** under `runs/a24/*_aborted_0839*` and are not used.
- **Relaunch:** identical design, seeds and settings, into `runs/a24/evolve` as registered. This time it runs fully detached from the session (a launcher starts the watcher in its own session and exits), so another reset cannot end it.

## Results (added 2026-10-04 11:45; nothing above was changed)

The relaunch ran from 08:41:46 to 11:43, 181 minutes.
- **Calls:** 137,880 in 27,576 board evaluations, with no failed calls after retry (3 retried) and 1 length-out.
- **Cost:** $288.40 by this key's usage ($307.05 at list price), plus the aborted launch's $13.25.
- **Outputs:** `docs/a24_data/` holds the generation records, the evaluations, the summary and `analysis.json`. The analysis rebuilds `analysis.json` byte for byte.

**Primary: met.** The mean over 24 seeds of S(Hi) − S(Lo0) is **+0.440**, against the null threshold of 0.131. Hi is above Lo0 in **21 of 24** seeds; of the other three, two are near ties (−0.012) and one went the other way (−0.667).

| | Mean S (seed bootstrap 95%) | Control mean share | Mean D | Final 75% advocates or more | Final 25% or fewer | Selection minus control accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| Hi (27 of 36 boards wrong) | **0.823** [0.738, 0.894] | 0.471 | +0.352 | 20 of 24 | 0 of 24 | +1.9 points |
| Lo0 (none wrong) | **0.383** [0.245, 0.530] | 0.513 | −0.130 | 6 of 24 | 15 of 24 | +0.5 points |

**Mean selection-arm advocate share by generation** (both arms start at 0.50):
- **Hi:** 0.50, 0.82, 0.80, 0.86, 0.81, 0.77, 0.81, 0.90.
- **Lo0:** 0.50, 0.43, 0.41, 0.40, 0.40, 0.35, 0.33, 0.36.
- **The random-parent controls** stay at 0.44 to 0.54 throughout.

**More measures:**
- **A23's measure:** the D contrast is +0.482.
- **Live payoff of the advocate** (5,157 wrong-leader pairs and 8,595 right-leader pairs): gain **+8.9**, cost **2.7**, break-even **0.23**, the same value as A22's.

**Reading.**
- **With a design powered for it, evolution adopts the devil's advocate where consensus is often wrong and mostly drops it where consensus is reliable.** This is the registered test, met by a wide margin (+0.44 against a threshold of 0.13), and the result sits at the bank's prediction (0.80 against 0.30).
- **Where three quarters of the boards carry a false consensus,** selection lifted the advocate from half the groups to 82% by the first generation and kept it there: 20 of 24 populations ended at 75% or more and none below 25%.
- **Where consensus is never wrong,** selection moved the other way, more slowly: 15 of 24 populations ended at 25% or fewer. The advocate costs only about 3 points there, against a net gain of about 6 points per board in Hi.
- **The controls,** which ignore payoffs, stayed near the starting half in both environments, so the movement is selection, not drift.
- **The payoff under selection** (break-even 0.23) matches A22's measurement and the bank's (0.28) and A23's (0.20 to 0.27).
- **Across A22 to A24:** a third role, an adversary whose job is to doubt the consensus, pays where consensus is often wrong, and evolution finds it there and not elsewhere. That is the division of labor evolving where it pays.

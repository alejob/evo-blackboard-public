# A27: evolution of the devil's advocate on natural boards (registered 2026-10-05 at 23:29 EDT, before any full-run call)

> **Status: registered before any full-run call.** Fake-tested offline (full size) and smoke-tested live first (below). Results are appended below; nothing above them changes.

Exploratory. Condition `a27_natural_adversary_evolution_v1`. Kevin's go (2026-10-05): "We are topped up. Let's do 24 Seeds," after a price of about $215 and the replay's power.

## Why

A24 found that evolution adopts the devil's advocate, an adversary whose job is to doubt the consensus, where consensus is often wrong, and mostly drops it where consensus is never wrong. It found this on A17's planted boards, where the share of wrong consensus is set by design. A reviewer can say the environment was built for the adversary.

A25 then measured the advocate on natural boards: random draws of 5 of Luna's own answers, nothing planted.
- On the 13 tasks where Luna's wrong answers herd, it pays **+9.5 points [+2.5, +17.5]** per consensus board.
- On the 42 tasks where its consensus is reliable, it costs **0.3 [−0.9, 0.0]**.

A27 asks whether evolution finds the adversary on natural boards: adopts it where it pays, and leaves it where it does not.

## Design (`scripts/a27/natural_evolve.py`)

**Environments**, from A25's fixed classification (`docs/a25_data/tasks.json`):
- **Trap:** the 13 trap tasks (7 ARC-AGI-1, 6 ARC-AGI-2).
- **Reliable:** the 42 reliable tasks.

**Boards.** Each generation's 36 boards are natural consensus boards. Each draws a task uniformly from the environment's tasks, then a fresh random set of 5 of GPT-6 Luna's own proposer-format answers on it (A17's loader), redrawn until 3 or more agree. On these boards the triggered advocate always acts. The boards are seeded per seed, environment and generation, and shared by all genotypes and both arms.

**Evolution** follows A24 exactly, with one change:
- **A24's rules:**
  - one gene (0 = plain board of 5 deliberators, 1 = A22's advocate board of 1 advocate and 4 deciders);
  - A11's rules: population 12, top 4 kept, 8 offspring by crossover, gene flip probability 0.1 per offspring, ranking on the current generation;
  - a random-parent control arm in lockstep on the same boards;
  - half advocates at generation 0, 8 generations;
  - each genotype present is evaluated once per board per generation (fresh calls), shared by its copies and both arms.
- **The one change:** generation 0's order is shuffled per arm (`scripts/a23/common.evolve`'s new `start_rng`; A23's and A24's runs are unaffected).
  - **Why:** selection breaks exact accuracy ties by evaluations, then by index. A24's generation 0 listed the advocates first, so every tie at generation 0 went to the advocates.
  - **Why it matters here:** on reliable boards both institutions are about 99% right, so ties are common. A25's offline scoping showed the old rule would push the null share on reliable boards to about 0.75.
  - **Effect:** with the shuffle, the null share is 0.50 in both environments.
- **Scale:** seeds 127101 to 127124, both environments (48 populations); call-seed tag 127100. About 27,600 evaluations and 138,000 calls (the full-size fake run made 27,432 and 137,160).

## Endpoints (fixed now; `scripts/a27/analyze_a27.py`)

**S** is the mean over generations 1 to 7 of the selection arm's advocate share, per environment and seed.

- **Primary:** the 24-seed mean of **S(Trap) − S(Reliable)**, seeds paired. Met if it exceeds **0.1637**.
  - **Where 0.1637 comes from:** the 95th percentile of the same statistic under the null, replayed from A25's outcome bank with A27's exact rules (`scripts/a27/thresholds.py`, `docs/a27_data/thresholds.json`, computed before any live call).
  - **The replay's model:** board strata of task × leader right or wrong × right answer posted or not, drawn by banked frequency; under the null, both genotypes draw the plain board's outcomes; 3,000 replays per cell.
  - **Power:** **1.00** at A25's effect and **0.91** at half of it.
- **Secondary (descriptive):**
  - per environment: the mean S with a seed bootstrap interval;
  - the seeds with S(Trap) > S(Reliable);
  - A23's D (selection minus control) and the D contrast;
  - final-generation counts at 75% or more and at 25% or fewer;
  - the control's share;
  - selection minus control accuracy;
  - the selection share by generation;
  - the live payoff (advocate minus plain on the same board in the same generation) per environment, overall and by whether the leader is right, task-clustered.

## Predictions (Claude's, before the run, from the bank replay)

- **Trap:** selection carries the advocate up, with mean S about **0.89** (about 0.76 if the live effect is half A25's). Most populations end at 75% advocates or more.
- **Reliable:** the advocate is neutral, so selection should neither adopt nor drop it. Mean S is about **0.45 to 0.47**, with final shares scattered around half. Because ties are common, some populations drift to either end.
  - This differs from A24's Lo0, where the advocate cost about 3 points and was dropped. Here the prediction is adoption where it pays and indifference where it is neutral.
- **Primary:** about **+0.44** (about +0.29 at half the effect).
- **Live payoff:** close to A25's: about +9 points on trap boards, with the leader wrong on about 85% of them, and about 0 on reliable boards.

## Fake test and smoke test (before this registration)

- **Fake run (full size, FakeModel):** 48 populations, 27,432 evaluations and 137,160 calls in 2.0 minutes. The analysis produced every endpoint. Trap boards had a wrong leader 84% of the time and reliable boards 0.5%, as in A25.
- **Smoke test (live):** seed 127199, both environments, 6 boards per generation, 2 generations.
  - 48 evaluations and 240 calls, no failures, $0.40 at list price, 4.0 minutes.
  - Generation 0 was shuffled in both arms, as designed.
  - Tokens per evaluation: about 30,700 prompt and 10,700 completion.

## Cost, time and stop rules

- **Cost:** about $220 to $230 at list price and about $215 by this key's usage: about 27,600 evaluations at about $0.010 per trap board and $0.006 per reliable board.
- **Time:** about 3 hours, with 384 boards and 320 calls in flight, as in A24.
- **Stop rules:**
  - The watcher (`scripts/a27/run_and_watch.py`) stops the run if this key's spend since launch passes $300, or the account balance falls below $60. The balance before launch was $558.27.
  - A run with more than 10 percent failed calls after retry is reported as not interpretable.
- **Launch:** detached from the session, as A24 to A26 were.

## Results (live, 2026-10-05 23:31 to 2026-10-06 02:03 EDT)

- **Run:** 48 populations (24 seeds × 2 environments), 27,432 board evaluations and 137,160 calls. No failed calls after retry (6 retried), no length-outs.
- **Cost:** $212.41 by this key's usage ($221.21 at list price), 151 minutes.
- **Outputs:** `docs/a27_data/` holds the generation records, the evaluations (each board's pool ids included), the summary and `analysis.json`. `analyze_a27.py --evolve docs/a27_data/evolve` rebuilds `analysis.json` byte for byte.

### Registered endpoints

**Primary: met.** The 24-seed mean of S(Trap) − S(Reliable) is **+0.399**, against the null threshold of 0.164. Trap is above Reliable in **21 of 24** seeds.

| | Mean S [seed bootstrap 95%] | Final ≥ 75% advocates | Final ≤ 25% | Control share | D | Selection − control accuracy |
|---|---|---|---|---|---|---|
| Trap | **0.896** [0.874, 0.918] | 23 of 24 | 0 | 0.52 | +0.380 | +3.2 points |
| Reliable | **0.498** [0.351, 0.646] | 11 of 24 | 10 | 0.47 | +0.025 | −0.2 points |

- **By generation (selection arm, mean of 24):**
  - Trap: 0.50, 0.81, 0.87, 0.91, 0.92, 0.94, 0.91, 0.91.
  - Reliable: 0.50, 0.47, 0.48, 0.50, 0.53, 0.49, 0.51, 0.50.
  - The random-parent controls stayed between 0.41 and 0.58 in both.
- **D contrast** (selection minus control, Trap minus Reliable): +0.355.

**Live payoff**, the advocate board minus the plain board on the same board in the same generation, task-clustered:

| | Pairs | Leader wrong | Advocate − plain | Leader right | Leader wrong |
|---|---|---|---|---|---|
| Trap | 6,804 | 84% | **+8.1** [+2.9, +14.1] | **+11.5** [+5.3, +17.8] (80.3% → 91.8%, 1,113 pairs) | +7.5 [+2.3, +14.4] (24.1% → 31.6%) |
| Reliable | 6,804 | 0.5% | −0.2 [−0.6, +0.1] | −0.2 [−0.5, +0.1] | (31 pairs) |

**Predictions:** all held.
- Mean S: Trap 0.896 against the predicted 0.89. Reliable 0.498 against 0.45 to 0.47; the advocate was neutral there and selection neither adopted nor dropped it.
- Primary +0.399 against the predicted +0.44 (+0.29 at half the effect).
- Most Trap populations ended at 75% or more (23 of 24). Reliable populations scattered to both ends (11 high, 10 low).
- Live payoff: +8.1 on trap boards against A25's +9.5, and about 0 on reliable boards.

### Descriptive (not registered)

- **The per-seed contrast splits in two:** 12 seeds at +0.44 to +0.88 and 12 at −0.07 to +0.16. The split comes from the Reliable populations, not the Trap ones.
  - On reliable boards the two institutions tie on most boards. Selection breaks exact ties by evaluations, which favors whichever genotype is more numerous, so a neutral gene drifts to one end or the other.
  - A Reliable population that drifted to the advocate makes the contrast small. One that drifted away makes it large.
  - Trap populations rose in 23 of 24 seeds.
- **A25's right-leader finding holds at scale.** On trap tasks the advocate board holds a right leader that the plain board loses: 91.8% against 80.3% over 1,113 pairs, now a registered secondary with a task-clustered interval (+11.5 [+5.3, +17.8]). A25 saw it on 48 boards. As there, the experiment cannot separate the advocate's objection from the deciders' format.

### Reading

On natural boards, with nothing planted, evolution adopts the adversary where Luna's own errors herd and it pays, and is indifferent where it is neutral. A24 showed the other direction: it drops the adversary where it costs. Together, the adversary's evolution tracks its payoff on both sides. The pin factory's third role, a specialist whose job is to doubt the consensus, evolves where it pays on the model's own mistakes, not only in an environment built for it.

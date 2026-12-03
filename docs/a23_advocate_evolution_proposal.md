# A23 proposal: does evolution adopt a devil's advocate where consensus is often wrong? (scoping, not registered)

Written 2026-10-03 at Kevin's request ("scope the advocate-gene evolution experiment, with a price"). Nothing here has run except a free replay on recorded outcomes. Any run needs Kevin's go, a registration and a fake test first.

## The question

A22 measured the triggered devil's advocate against the plain board on the same boards (ARC-AGI-1, boards where 3 or more of the 5 posted answers agree):
- it gains +10.2 where the consensus is wrong;
- it costs about 3 points where the consensus is right;
- the break-even share of wrong consensus is 0.23.

If evolution is a strategic replicator (Kevin's thesis), a population should adopt the advocate where consensus is wrong more often than that, and not where it is wrong less often.

## Design sketch (A11's machinery, one new gene)

- **Gene:** advocate, either off or on when 3 or more of the 5 posted answers agree. Everything else is fixed at the plain board, the measured 5 + 5 structure with reasons and confidence.
- **Environments:** A17's planted ARC-AGI-1 boards where 3 or more posted answers agree, drawn so that a share p have a wrong leader.
  - **Lo:** p = 0.10, about Luna's natural rate (0.11 on the curve, 0.155 on version A).
  - **Hi:** p = 0.75, an environment prone to false consensus.
  - **A gradient** adds p = 0.25 (about the break-even) and p = 0.50.
- **Selection:** A11's rules.
  - Population 12; the top 4 are kept; 8 offspring come from uniform crossover of two of the 4.
  - The advocate gene flips with probability 0.1 per offspring (0.6 × 1/6, one gene of six).
  - Ranking is on the current generation, with copies pooled.
  - A random-parent control arm runs in lockstep on the same boards.
  - Generation 0 has no advocate; the run lasts 8 generations.
- **Two changes from A11, both forced by the size of the signal:**
  - **36 boards per generation instead of 12:** the replay below shows 12 is too little evidence.
  - **Each genotype is evaluated once per board per generation:** its copies and both arms share that evaluation (common random numbers). A11 evaluated every group separately; at 36 boards that would cost about 12 times as much.
- **Primary (to be fixed at registration):** D = mean over generations 1 to 7 of the selection arm's advocate share minus the control's, in Hi minus in Lo, across seeds; analogous to A11's adoption endpoint.

## Free replay on recorded outcomes (`scripts/a23/replay_scoping.py`; no model calls)

Each board's outcome for each genotype is its single recorded draw: A17's plain board, and A22's advocate board. 4,000 simulated runs per cell. The replay is optimistic: a board always gives the same outcome, so it leaves out decider noise.

| Boards per generation | p = 0.10 | p = 0.25 | p = 0.50 | p = 0.75 |
| --- | --- | --- | --- | --- |
| 12 (A11's) | D −0.04, final share 0.22 | 0.00, 0.29 | +0.05, 0.39 | +0.10, 0.50 |
| 24 | −0.02, 0.24 | +0.02, 0.32 | +0.10, 0.49 | +0.16, 0.63 |
| 36 | −0.03, 0.23 | +0.03, 0.35 | +0.13, 0.54 | **+0.22, 0.72** |

**What the replay shows:**
- **8 seeds at 12 boards per generation:** the mean D at p = 0.75 ranges from −0.05 to +0.25 (5th to 95th percentile). An A11-sized run would likely be inconclusive.
- **8 seeds at 36 boards per generation:** the same range at p = 0.75 is +0.06 to +0.38, and the gradient tracks the break-even. There is no adoption at 0.10, drift near 0.25, and adoption at 0.50 and 0.75.

## Options and prices (this key's usage, at A22's \$0.0107 per 5-call board)

1. **Payoff bank, about \$45** (about \$77 with ARC-AGI-2's 735 consensus boards).
   - Two more independent draws of the plain board and of the advocate board on all 1,060 ARC-AGI-1 consensus boards: 4,240 board runs, 21,200 calls.
   - The replay then draws one of three outcomes per evaluation, with realistic noise, at any p and any evidence level, for free.
   - It gives the full gradient figure, adoption against the share of wrong consensus with the break-even line. It also says whether option 2 is worth running. About 1.5 hours.
2. **Live evolution, about \$90 for Lo and Hi** (about \$185 for the four-point gradient).
   - 8 seeds per environment, 36 boards per generation, 8 generations, per-genotype evaluation.
   - At most 540 board runs per seed and environment, about 46,000 calls in all. About 2 to 4 hours.
3. **Fully A11-faithful live evolution, about \$1,200.** Every group is evaluated separately at 36 boards per generation. Not recommended.

**Recommended:** option 1, then option 2 if the bank's gradient holds, about \$135 in all.

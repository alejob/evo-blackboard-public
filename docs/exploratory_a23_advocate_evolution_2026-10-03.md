# A23: does evolution adopt the devil's advocate where consensus is often wrong? (registered 2026-10-03, before any full-run call)

> **Status: registered 2026-10-03 at 20:13 EDT, before any full-run call.** Code fake-tested offline and smoke-tested live (270 calls) first. Results are appended below; nothing above them changes.

Exploratory. Condition `a23_advocate_evolution_v1`. Kevin's go: 2026-10-03, "Do 1 and 2 now", after a price of about $45 for the outcome bank and about $90 for the live evolution. The scoping note is `docs/a23_advocate_evolution_proposal.md`.

## Question

A22 measured the triggered devil's advocate against the plain board on ARC-AGI-1 boards where 3 or more of the 5 posted answers agree:
- it gains +10.2 where the consensus is wrong;
- it costs about 3 points where the consensus is right;
- the break-even share of wrong consensus is 0.23.

If evolution tracks payoffs (Kevin's strategic-replicators thesis), a population should adopt the advocate where consensus is wrong more often than that, and not where it is wrong less often.

## Boards (both parts)

A17's planted ARC-AGI-1 boards, versions A and C, where 3 or more posted answers agree: 666 with a right leader and 394 with a wrong one. They are rebuilt with A19's builder and checked against A17's committed rows (`scripts/a23/common.consensus_boards`). On every such board the triggered advocate acts.

## Part 1: the outcome bank and the replay (`scripts/a23/bank.py`, `analyze_a23.py` part 1)

- **Bank:** two more independent draws of the plain board (A17's 5 deliberators, structure and prompt) and of the advocate board (A22's 1 advocate + 4 deciders) on all 1,060 boards. Seed 123001: 4,240 board runs, 21,200 calls. With A17's and A22's own draws, every board then has three draws of each institution.
- **Replay:** populations evolve under exactly the live run's rules (`scripts/a23/common.evolve`, the same code), and each evaluation draws one of the board's three outcomes for that genotype.
  - Environments: 4, 9, 18 and 27 of 36 boards per generation with a wrong leader (p = 0.11, 0.25, 0.50, 0.75).
  - 2,000 replayed population pairs each, seed 20261003.
- **Reported (descriptive):** the bank's gain, cost and break-even share. Per environment:
  - the mean adoption D;
  - the selection arm's final and late (generations 4 to 7) advocate share;
  - the 5th to 95th percentile of an 8-seed mean D.
- **The null:** both genotypes draw from the plain board's three outcomes. It gives the threshold T for part 2's primary.
- **Prediction:** adoption rises with p and crosses from below to above the control near the break-even. The scoping replay on single draws gave final selection shares of 0.23, 0.35, 0.54 and 0.72.

## Part 2: live evolution (`scripts/a23/evolve.py`)

- **Gene:** advocate, 0 (plain board) or 1 (advocate board). Everything else is fixed.
- **Environments:** 36 boards per generation drawn without replacement, fresh each generation.
  - **Lo:** 4 of the 36 boards have a wrong leader (0.11, about Luna's natural rate: 0.11 on the curve, 0.155 on version A).
  - **Hi:** 27 of 36 (0.75).
- **A11's rules:**
  - population 12; the top 4 are kept; 8 offspring are uniform crossovers of two of the 4;
  - the gene flips with probability 0.1 per offspring (0.6 × 1/6);
  - ranking on the current generation, ties to the genotype with more evaluations, then index;
  - a random-parent control arm in lockstep on the same boards;
  - generation 0 has no advocate; 8 generations.
- **Evaluation:** each genotype present in either arm is evaluated once per board per generation with fresh calls. Its copies and both arms share that evaluation (common random numbers).
- **Seeds:** 123101 to 123108, both environments (16 populations). Generation boards come from seed and environment; calls from seed, environment, generation, genotype and board.
- **Parallel calls:** inside each board the calls run at once (the plain board's 5 deliberators; the advocate board's 4 deciders after the advocate). At most 224 calls are in flight. Each call is identical to a sequential run's, which a test checks on the fake model.
- **Primary (fixed now):** the 8-seed mean of D(Hi) − D(Lo), seeds paired, where D = mean over generations 1 to 7 of the selection arm's advocate share minus the control's (A11's adoption measure). **Met** if it exceeds T, the 95th percentile of the same statistic under the bank null (2,000 simulated 8-seed sets). T is computed from the bank alone.
- **Secondary, descriptive:** per environment:
  - mean D with a seed bootstrap interval;
  - final shares;
  - the selection arm's mean accuracy minus the control's;
  - the number of seeds with D(Hi) > D(Lo);
  - the live payoff of the advocate: advocate minus plain on the same board in the same generation, by whether the leader is wrong, and the implied break-even share.
- **Prediction:** D(Hi) > 0 > D(Lo). The scoping replay (optimistic) gave about +0.22 and −0.03, an 8-seed range at p = 0.75 of +0.06 to +0.38, and power that is not high.

## Smoke tests (live, before this registration)

- **Bank** (`--limit 6`): 24 board runs, 120 calls, no failed calls, 2.6 minutes, $0.29 at list price.
- **Evolution, calls one after another** (Hi, seed 123199, 6 boards per generation, 2 generations): 18 evaluations, 90 calls, no failures, $0.19, 12.9 minutes. Each generation waited for its slowest board's five calls in a row.
- **Evolution, parallel calls** (Hi, seed 123198, same size): 12 evaluations, 60 calls, no failures, $0.11, 0.9 minutes. Parallel calls were adopted for the full run.

## Cost, time and stop rules

- **Cost**, at A22's $0.0107 per 5-call board by this key's usage:
  - bank: about $45 (4,240 board runs);
  - evolution: at most about $89 (8,316 board runs in the full-size fake run);
  - about $135 in all.
- **Time:** about two hours, both at once. The bank runs 96 boards in flight, one call each at a time; the evolution caps calls in flight at 224.
- **Stop rules:**
  - The watcher (`scripts/a23/run_and_watch.py`) stops both runs if this key's spend since launch passes $200 or the balance falls below $60.
  - A run with more than 10 percent failed calls after retry is reported as not interpretable.

## Launch commands (from the worktree root)

The first line is the watcher, which runs both parts. The second line is the analysis.

```
caffeinate -is ../evo-blackboard/.venv/bin/python -u scripts/a23/run_and_watch.py > runs/a23/watch_stdout.log 2>&1
../evo-blackboard/.venv/bin/python scripts/a23/analyze_a23.py --bank runs/a23/bank --evolve runs/a23/evolve --out runs/a23/analysis.json
```

## Fake runs (offline, before any live call)

- **Bank:** 4,240 board runs and 21,200 calls in 0.1 minutes.
- **Evolution:** all 16 populations, 8,316 evaluations and 41,580 calls, with the parallel path.
- **Analysis:** `analyze_a23.py` produced every endpoint on these, the null threshold included.
- **Tests:** 679 pass (1 skipped). The new ones cover the selection, control and mutation rules, the spread of a better genotype, the board pools (666 right, 394 wrong) and parallel-equals-sequential.

## Not in this version

- **ARC-AGI-2 consensus boards** (735), about $31 more for the bank.
- **The four-point gradient run live,** about $185.
- **Full groups with live proposers.** Here the posted proposals are A17's planted boards, so the environment's share of wrong consensus is set exactly.

## Results (added 2026-10-03 21:39; nothing above was changed)

Both runs launched at 20:13:46. The evolution finished after 68.6 minutes and the bank after 83.1, at 21:37.
- **Calls:**
  - bank: 21,200, with no failed calls after retry (1 retried) and no length-outs;
  - evolution: 41,760 calls in 8,352 board evaluations, with no failed calls (1 retried) and 1 length-out.
- **Cost:** $132.95 by this key's usage, against about $135 projected. At list price the summaries give $47.04 and $92.43.
- **Outputs:** `docs/a23_data/` holds the bank's rows, the evolution's generation records and evaluations, both summaries and `analysis.json`. The analysis rebuilds `analysis.json` byte for byte.

**Part 1, the bank:**
- Payoff over three draws per board and institution on all 1,060 boards: the advocate gains **+8.7** where the leader is wrong and costs **3.5** where it is right.
- The break-even share is **0.28**, against 0.23 from A22's single draws.

**Part 1, the replay** (2,000 populations per environment, 36 boards per generation, A11's rules):

| Boards with a wrong leader | Mean D | Final selection share | Late selection share | 8-seed mean D, 5th to 95th | Null mean D (final share) |
| --- | --- | --- | --- | --- | --- |
| 4 of 36 (0.11) | −0.047 | 0.21 | 0.20 | −0.17 to +0.08 | +0.005 (0.30) |
| 9 of 36 (0.25) | −0.005 | 0.31 | 0.27 | −0.14 to +0.14 | −0.003 (0.30) |
| 18 of 36 (0.50) | +0.114 | 0.50 | 0.43 | −0.05 to +0.27 | +0.010 (0.30) |
| 27 of 36 (0.75) | +0.213 | 0.67 | 0.58 | +0.05 to +0.37 | +0.008 (0.33) |

**Part 2, live evolution. Primary: not met.** The 8-seed mean of D(Hi) − D(Lo) is **+0.150**, against T = 0.207, the bank null's 95th percentile. Hi is above Lo in 4 of 8 seeds.

| | Mean D (seed bootstrap 95%) | Final selection share | Final control share | Selection minus control accuracy |
| --- | --- | --- | --- | --- |
| Lo (4 of 36 wrong) | −0.079 [−0.253, +0.112] | 0.08 | 0.30 | +0.004 |
| Hi (27 of 36 wrong) | +0.071 [−0.016, +0.176] | 0.46 | 0.46 | −0.003 |

**Per seed** (selection arm, share of advocate groups by generation 0 to 7):
- **Hi:** three seeds fixed the advocate. 123103 went 0 to 0.92 by generation 5; 123105 reached 1.0 at generations 5 to 7; 123107 reached 1.0 at generation 4, then 0.83. Seed 123101 ended at 0.50. In the other four it rose to 0.42 to 0.83 at some point and fell back.
- **Lo:** the selection arm stayed at or below 0.25 in six seeds. It touched 0.42 once (123106, generation 3) before falling back to 0.08. In 123105 the advocate spread by chance to 1.0 at generation 3, then selection removed it (0.08 at generation 6, 0.25 at 7).
- **Control drift:** the random-parent control reached 0.58 or more in 8 of the 16 populations, up to 0.92 (Lo 123103, Hi 123107). D subtracts the control, so this drift is the main source of D's noise.

**Live payoff** (advocate minus plain on the same board in the same generation; 1,658 wrong-leader pairs and 2,086 right-leader pairs): gain **+6.6**, cost **2.4**, break-even **0.27**.

**Post hoc, not registered:**
- **The selection arm's late advocate share** (generations 4 to 7): Hi 0.48 against Lo 0.12, and Hi above Lo in **all 8 seeds**.
- **The control's:** Hi 0.35 against Lo 0.30, with Hi above Lo in 5 of 8.
- **Final selection arm at 75% advocates or more:** 3 of 8 Hi populations and 0 of 8 Lo.

**Reading.**
- **The replay shows evolution tracking the measured break-even.**
  - Where consensus is wrong on 11% or 25% of boards (below the break-even of about 0.28), selection does not adopt the advocate; it ends below the null's drift.
  - At 50% and 75% it does: final selection shares of 0.50 and 0.67, and mean D of +0.11 and +0.21.
  - Under the null nothing moves.
- **The live run points the same way but does not meet its registered test.**
  - Selection kept the advocate out where consensus is usually right, and removed it in the one seed where chance had spread it. It drove the advocate to fixation in 3 of 8 populations where consensus is usually wrong.
  - But the registered measure subtracts a random-parent control that drifts widely, and its 8-seed mean (+0.15) falls short of the null threshold (+0.21).
  - The scoping replay had warned that power was modest; the observed D(Hi) of +0.07 sits at the low end of its range.
- **The live payoffs match A22 and the bank.** Gain +6.6 against cost 2.4 gives a break-even of 0.27, so the institution's value is stable across three independent measurements.
- **Next steps** (not registered; Kevin's call):
  - more seeds (the replay suggests about 16 per environment for good power);
  - a lower mutation rate, so the control drifts less;
  - or the four-point gradient live.

## Extension (registered 2026-10-03 at 21:49 EDT, after the results above and before seeds 123109 to 123116 ran)

Kevin's go: "Let's go ahead and do more seeds before we push", after a price of about $90; he added $200 to the account first. The eight-seed result above remains the registered test. The extension is reported separately and never replaces it, as with A11's extension.

- **Design:** identical to part 2, with the same code and flags. Seeds 123109 to 123116, both environments, 16 more populations, output `runs/a23/evolve_ext`.
- **E1, replication on the new seeds alone:** the original rule. The mean of D(Hi) − D(Lo) over the 8 new seeds, paired, must exceed **0.2068** (the registered 8-seed threshold).
- **E2, all 16 seeds** (123101 to 123116): the mean must exceed **0.1429**.
  - That is the 95th percentile of the 16-seed mean under the bank null, computed from the bank alone before the new seeds ran (`scripts/a23/extension_thresholds.py`; 4,000 random 16-seed sets, seed 20261004).
  - Its power against the bank replay is 0.91; the 8-seed test's is 0.69.
- **Descriptive:**
  - per environment, the mean D with a seed bootstrap interval, for the new seeds and for all 16;
  - final-generation fixation counts (selection share at least 0.75);
  - the selection arm's and the control's late advocate share (generations 4 to 7), Hi against Lo, counted per seed pair. This comparison was found post hoc on the first eight seeds (selection Hi above Lo in 8 of 8, control in 5 of 8). It is pre-specified here for the new seeds only.
- **Analysis:** `scripts/a23/analyze_extension.py --original runs/a23/evolve --extension runs/a23/evolve_ext`.
  - It was fake-tested on a fake run of the new seeds.
  - It refuses to pool if the extension repeats a population.
  - It reproduces the original eight seeds' numbers (+0.1503; late selection share Hi above Lo in 8 of 8).
- **Cost and stop rules:**
  - About $88 by this key's usage: the first run's evolution share, 8,352 evaluations.
  - The watcher (`scripts/a23/run_and_watch_ext.py`) stops the run if this key's spend since launch passes $120 or the balance falls below $60.
  - About 70 minutes.

## Extension results (added 2026-10-03 23:18; nothing above was changed)

The run launched at 21:49:53 and finished after 85.5 minutes, at 23:16.
- **Calls:** 42,300 in 8,460 board evaluations, with no failed calls after retry (1 retried) and no length-outs.
- **Cost:** $91.14 by this key's usage; $94.40 at list price.
- **Outputs:** `docs/a23_data/` holds `evolve_ext_*` and `extension_analysis.json`. The analysis rebuilds `extension_analysis.json` byte for byte.

**E1, the new seeds alone: not met.** Mean D(Hi) − D(Lo) is **+0.089**, against 0.2068. Hi is above Lo in 5 of 8.

**E2, all 16 seeds: not met.** Mean D(Hi) − D(Lo) is **+0.120**, against 0.1429. Hi is above Lo in 9 of 16.

| | Mean D (seed bootstrap 95%) | Late selection share | Late control share | Selection arm at 75% or more advocates, final generation |
| --- | --- | --- | --- | --- |
| Lo, new seeds | −0.005 [−0.128, +0.141] | 0.28 | 0.33 | 1 of 8 |
| Hi, new seeds | +0.085 [−0.107, +0.259] | 0.46 | 0.32 | 4 of 8 |
| Lo, all 16 | −0.042 [−0.154, +0.074] | 0.20 | 0.32 | 1 of 16 |
| Hi, all 16 | +0.078 [−0.029, +0.178] | 0.47 | 0.34 | 7 of 16 |

**More measures:**
- **Late share per seed pair:** the comparison pre-specified for the new seeds has the selection arm's late share higher in Hi than in Lo in **5 of 8** new seeds; the control's is higher in 4 of 8. Over all 16 seeds the counts are 13 and 9, but the first eight entered post hoc.
- **Selection in Hi fixed the advocate** in 123112, 123113, 123115 and 123116, ending at 0.92 to 1.00.
- **In Lo, selection removed it twice after chance spread it:** in 123111 it reached 0.92, and in 123115 0.83, both falling to 0 to 0.08. In 123112 it ended at 0.75, alongside a control that had drifted to 0.67 to 0.75.
- **Live payoff:**
  - new seeds: 1,624 wrong-leader pairs and 2,228 right-leader pairs; gain +9.1, cost 1.4, break-even 0.14;
  - all 16 seeds: gain +7.8, cost 1.9, break-even 0.20.

**Reading.**
- **The extension does not change the verdict.** The live registered tests are not met at 8 seeds, on the replication or at 16 seeds, though the 16-seed mean (+0.120) comes close to its threshold (+0.143).
- **The direction is the same in every summary.**
  - D is positive in Hi and slightly negative in Lo.
  - Selection fixed the advocate in 7 of 16 Hi populations and 1 of 16 Lo populations.
  - The selection arm's late share is 0.47 against 0.20, while the controls sit at 0.34 and 0.32.
  - In Lo, selection twice removed an advocate that chance had spread to most groups.
- **The advocate's payoff is not the problem.** Live, it gained 7.8 points against a wrong consensus and cost 1.9 against a right one.
- **What limits the live test is how weakly selection with 12 groups, the top 4 kept, and a per-generation evaluation on 36 boards turns a payoff of about +4 to +6 points per board into a shift in share, against a control that drifts widely.** The bank replay, which uses the same rules, predicted a larger mean D(Hi) − D(Lo) (about +0.26) than the live runs produced (+0.120). The live effect is about half that, and no stronger with more seeds.
- **Defensible claims for the paper:**
  - the devil's advocate's payoff and break-even, measured four times (break-even 0.20 to 0.28);
  - evolution that tracks the break-even in the replay on measured outcomes;
  - live evolution that moves the right way but does not pass its registered test at 16 seeds.

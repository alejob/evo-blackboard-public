# A6: does selection move communication toward a known reward? (registered 2026-09-23, before launch)

Exploratory series, Kevin's worktree. Condition `group_structure_a6_v1`; never pooled with A3, A4, A5, or any v3 condition. Registered before any A6 data exist. The endpoint code (`scripts/a6/analyze_a6.py`) was written and fake-tested (on `analysis_scratch/a6/fake_launch/`) after launch and before any A6 generation had been inspected; it also checks the pairing claim (generation-0 populations and control-arm genome sequence identical across cells for a seed).

## 1. Question

Kevin: do we know enough about the reward function to test whether the agents evolve communication toward it? A5 and the pooled atlas of every earlier Luna run (28,192 outcomes, all reproduced exactly; `analysis_scratch/a6/e1_*`) say yes for the main axes. A6 asks whether selection on accuracy alone moves group structure toward what that reward function favours, where it favours something, and does not where it does not.

## 2. What we know about the reward function

- **Cells.** HILL-12 (`scripts/a6/split_hill12.json`): tasks where a 5+5 board beats compute-matched voting; raw hill height +.33, shrunk for regression to the mean to +.29 (A5 split-half reliability .74 overall, .65 in the hard band; cross-run slope for the reasons board .52). NO-REWARD-12 (`scripts/a6/split_noreward12.json`): tasks where no measured structure beats voting (shrunk +.01). The cells are difficulty-matched: mean single-worker accuracy .149 and .162.
- **Landscape spread** across the 144 genotypes: SD .106 on HILL, .033 on NO-REWARD (A3 pools .054, A4 peak .049, A4 flat .035).
- **Gene effects on HILL**, from the atlas: deliberating instead of pure voting +.32; read half or two peers about −.10 each; reasons and confidence on the board about +.09; five proposers best (8, 6, 4 or 2 proposers −.07 to −.08); verify-first −.08. On NO-REWARD every gene is within about ±.05. So on HILL, `adopt_policy` is not neutral; the drift references are the control arm and the NO-REWARD cell.

## 3. Design (existing machinery, unchanged)

`scripts/group_structure_evolution.py` as in A3/A4: both arms of a seed in lockstep on shared blind pools, repo constructor unchanged, fitness = accuracy under the fixed 10-call budget, fitness memory. Knobs: population 12, 8 generations, 12 tasks, **1 replicate pool per task per generation** (12 pools; the offline analysis found two seeds at one pool beat one seed at two pools at equal cost), Luna medium effort, 16,384 max tokens.

Seeds 91001 and 91002, used in BOTH cells. Same seed gives the same generation 0, the same control-arm sequence and the same constructor random stream, so the two cells differ only through fitness, and the cell contrast is paired by seed. Seeds were fixed by rule (the next unused block), not chosen by looking at their control trajectories.

Four runs: `runs/a6/{hill,noreward}_seed{91001,91002}`.

## 4. Registered predictions

- **P1 (primary, reward specificity).** For each seed s: G(cell, s) = mean over generations 1 to 7 of (selection accuracy minus control accuracy), and C(s) = G(HILL, s) − G(NO-REWARD, s). Prediction: C(s) > 0 for both seeds, and the mean of C over the two seeds is at least +0.04. Under a flat landscape the offline simulation (analysis_scratch/a6/e2_q4c_gap_windows.json, one pool per task, generations 1 to end) gives the SD of a single G as about .018 (.023 with generic no-reward penalties), so C per seed has SD about .025 and the mean over two seeds about .018; a mean C of +.04 with both seeds positive happens by chance about one time in a hundred. The same simulation forecasts G(HILL) about +.13 at the full shrunk hill height and about +.065 at half of it. The seed is the unit; no single seed's task-clustered interval is used for inference.
- **P2 (direction of structure, secondary).** On HILL, over generations 5 to 7, selection minus control is positive for: the share of deliberating genotypes (proposers not 10); read_scope=all among deliberating genotypes; five proposers among deliberating genotypes. Reported as the difference in differences (HILL minus NO-REWARD), per seed and averaged. Frequencies are computed among deliberating genotypes, because selection removes pure voting even on a flat landscape (offline: .22 to .04), which would otherwise inflate every board allele.
- **P3 (no direction where there is no reward).** On NO-REWARD, selection minus control on each of those frequencies stays within the range the control arm's drift produces (reported, no threshold).
- **Reported without thresholds.** Reasons-and-confidence posting (the between-cell difference is only about .03 to .07); the population's mean value on the HILL map, selection minus control; in-run pure voting accuracy from `pools.jsonl` as a per-generation reference; the per-generation gap series for every run.

**What would falsify the claim:** C(s) at or below zero in either seed, or the HILL selection arm moving away from the favoured alleles relative to control.

## 5. What this does not test

It tests whether selection follows a reward we already measured, not whether selection discovers rewards we did not know. The HILL tasks were chosen from the data that measured them; the shrinkage above is the forecast of what fresh pools will show. A fresh-pool confirmation of the final populations (about $20 to $40) is optional and will be decided after the runs, before looking at their endpoints.

## 6. Cost, time, guards

Estimated about $51 to $60 per run at one pool per task (both arms), about $210 to $240 for four runs; about 3 to 4 hours each; all four run concurrently at 20 calls in flight each. Reconciliation every generation; transport failures retried once and flagged; a generation over 10 percent failed calls stops the run; `--resume` continues from the last complete generation. The DeepSeek recognition sweep's supervisor was paused before launch because DeepSeek is costing about three times its estimate; its three running chunks finish, the other six wait for a top-up.

## 7. Launch (2026-09-23, 01:22 EDT)

```
cd ~/Desktop/evo-blackboard-a2
for c in hill12 noreward12; do for s in 91001 91002; do
  setsid caffeinate -is ../evo-blackboard/.venv/bin/python scripts/group_structure_evolution.py --mode live \
    --replicate-seed $s --generations 8 --population 12 --reps-per-task 1 --call-concurrency 20 \
    --split scripts/a6/split_$c.json --out runs/a6/${c%12}_seed$s
done; done
```

Provenance: cells, reliability and gene effects from the offline evidence stage of an A6 design workflow (`analysis_scratch/a6/`: `e1_reward_map.json`, `e1_reliability.json`, `e1_cells.json`, `e1_genes.json`, `e2_*`, `cost_projection.py`); the simulation, judging and red-team stages of that workflow were stopped so the runs could launch tonight. Fable is to review this registration before the endpoints are computed.

## 8. Results (2026-09-23, 06:15 EDT; analysis `scripts/a6/analyze_a6.py`, output `runs/a6/analysis_a6.json`)

All four runs: 8 generations, reconciliation ok, zero failed calls; cost $50.92, $50.93, $48.56, $46.12 ($196.53 total), about 4.7 h each. Pairing checks pass: generation-0 populations and the control-arm genome sequence are identical across cells for each seed.

| Run | Selection minus control by generation, 0 to 7 | G (gens 1 to 7) |
| --- | --- | ---: |
| HILL 91001 | +.076 +.083 +.007 -.007 +.125 .000 -.056 +.118 | +.039 |
| NO-REWARD 91001 | -.028 +.007 .000 +.021 -.070 -.063 +.028 -.028 | -.015 |
| HILL 91002 | +.014 +.083 +.007 -.007 +.007 +.007 -.049 +.083 | +.019 |
| NO-REWARD 91002 | +.021 -.076 +.042 +.014 -.014 -.056 +.063 -.035 | -.009 |

**P1: met as registered, at the threshold.** C = +.054 (seed 91001) and +.028 (seed 91002), both positive; mean +.0407 against the registered +.04. Against the simulated null (SD of the two-seed mean about .018) this is about 2.3 standard deviations. The effect is real in direction but far smaller than forecast: G(HILL) was forecast at about +.13 (full hill) or +.065 (half hill) and came in at +.039 and +.019.

**P2: not supported.** Selection did not move structure toward the favoured alleles specifically on HILL (generations 5 to 7, selection minus control, HILL minus NO-REWARD): share deliberating +.17 and .00; read all among deliberating -.10 and +.03; five proposers -.10 and +.33; reasons and confidence +.05 and +.25 (reported without threshold). In seed 91001 the control arm happened to hold the favoured structures at high frequency (read all .97, five proposers 1.00), the A4 failure mode; in seed 91002 selection raised read-all by about .45 in BOTH cells, so the change was not reward-specific.

**Reading.** Both arms captured most of the board premium on HILL, because almost every genotype deliberates (selection and control both ran 10 to 30 points above in-run pure voting in late generations). What remains for selection to find is the finer structure (read all, five proposers, reasons), worth about 5 to 10 points each, and at 12 pools per generation that signal is at or below the fitness noise (the generation-0 gap, identical populations, was +.076 in one run). So A6 shows selection doing modestly better than drift where the reward exists and not where it does not, but not selection converging on the rewarded communication structure.

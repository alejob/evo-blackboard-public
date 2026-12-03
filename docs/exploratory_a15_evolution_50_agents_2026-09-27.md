# A15: does communication evolve where it pays in groups of 50 agents? (A13 at 50 agents)

Registered 2026-09-27, before launch and before any result of the A14 check was read. Exploratory. Condition `a15_evolution50_v1`; never pooled with any other condition.

**Launch conditions, all required:**
1. The A14 check passes: at 50 agents, the HILL-12 board premium is at least +0.15 with the interval's lower end above zero, and the NO-REWARD-12 premium is at most +0.05 (`docs/exploratory_a14_reward_map_50_agents_2026-09-27.md`, section 3).
2. Kevin says go.
3. The OpenRouter balance covers the estimate below plus the $60 floor.

If the check fails, this document is not run. New cells are chosen from the 50-agent map and registered separately.

## Why

A11 at 10 agents and A13 at 25 used the same cells, seeds and code. At 25, communication was adopted where it pays in all 8 seeds and withheld where it does not in all 8; at 10, withholding held in 3 of 8. A15 repeats A13 exactly with 50 agents per group, so group size is again the only difference. At 25 the withholding count is already 8 of 8 and cannot rise, so the scaling test below uses a continuous measure that can still move.

## Design

- `openai/gpt-6-luna`, medium effort, `max_tokens` 32,768. Script `scripts/group_structure_evolution.py --agents 50`, unchanged since A13. The genome is unchanged. The proposer allele is read as tenths of the group, so the alleles 10, 8, 6, 5, 4 and 2 give 50, 40, 30, 25, 20 and 10 proposers, and the rest deliberate (checked in code on 2026-09-27).
- Cells: A10's HILL-12 and NO-REWARD-12 (ARC-AGI-1), unchanged. Start `--initial voters`, ranking `--ranking current_generation`, population 12, 8 generations, 12 tasks per generation, one pool (50 blind proposals) per task, selection and random-parent control arms in lockstep on shared pools.
- Seeds 105001 to 105008, the seeds of A11 and A13, each on both cells: 16 runs, paired with the 10- and 25-agent runs by seed.
- Call concurrency 32 per run, 512 in flight. The A14 map ran 576 in flight; if it had any transport failures, concurrency drops back to A13's 24.

## Endpoints

**Replication at 50: the A11 eight-seed rules, unchanged.**
- **Adoption D**, per seed: HILL minus NO-REWARD of the mean over generations 1 to 7 of the selection arm's share of deliberating groups minus the control arm's. Met if mean D is at least 0.16 and D is positive in at least 5 of 8 seeds.
- **Accuracy C**, per seed, the same contrast on accuracy. Met if mean C is at least 0.035 and C is positive in at least 5 of 8.
- **Withholding count** (descriptive): seeds where the selection arm's board share on NO-REWARD averages at most .5 over generations 4 to 7 while HILL averages at least .75.

**Scaling test S1, 25 to 50, paired by seed.**
- W = the selection arm's board share on NO-REWARD over generations 4 to 7 at 50 agents, minus the same seed's value at 25. At 25 those shares are .146, .146, .083, .104, .188, .042, .167 and .354 (seeds 105001 to 105008).
- Reading rule, fixed now:
  - "sharper at 50" if W is negative in at least 7 of 8 seeds (one-sided sign test, p ≤ .035);
  - "weaker at 50" if W is positive in at least 7 of 8;
  - otherwise "no detectable change from 25 to 50".
- Reported with it, without thresholds: per-seed differences in D, C and the HILL late share, with sign counts; same-generation board minus voting in each cell at 50.

**Analysis**, fake-tested on 16 fake 50-agent runs (2026-09-27; the fake model has no reward, and the analysis found none):
```
../evo-blackboard/.venv/bin/python scripts/a11/analyze_a11.py --runs-root runs/a15 --seeds 105001 105002 105003 105004 105005 105006 105007 105008 --d-threshold 0.16 --min-positive 5 > docs/a15_data/analysis_a15.json
../evo-blackboard/.venv/bin/python scripts/a15/paired_25_50.py --a50 docs/a15_data/analysis_a15.json --out docs/a15_data/paired_25_50.json
```

## Power

To be computed before launch with the A13 surrogate (`scripts/a13/sim_a13.py`) on the 50-agent landscape from the A14 map, and appended here as a dated amendment. It will not change any endpoint or rule above.

## Cost, time and stop rules

- **Cost:** about $1,100 to $1,250. That is A13's $534 times 2.0 to 2.3, for twice the proposals per pool and deliberators who read up to twice as many proposals.
- **Time:** about 11 to 16 hours at 32 calls in flight per run.
- **Stop rules:** stop every A15 run if the account balance falls below $60, or if this key's spend since the A15 launch passes $1,450. A run with more than 10 percent failed calls after retry is reported as not interpretable.

## Launch command (per cell and seed)

```
nohup caffeinate -is ../evo-blackboard/.venv/bin/python scripts/group_structure_evolution.py --mode live --agents 50 --replicate-seed S --generations 8 --population 12 --reps-per-task 1 --split scripts/a10/split_{hill,noreward}12.json --model openai/gpt-6-luna --effort medium --max-tokens 32768 --call-concurrency 32 --ranking current_generation --initial voters --out runs/a15/{cell}_seed{S} > runs/a15/{cell}_seed{S}.log 2>&1 &
```

## Amendment 1 (2026-09-28, before any second-look call and before any A15 call)

The A14 check failed on NO-REWARD-12 (A14, results part 1). Kevin chose a second look at the two cells (A14, amendment 2). Launch condition 1 above is replaced by: **the A14 second look returns ELIGIBLE** (H and N both pass). Conditions 2 and 3 and everything else are unchanged.

## Amendment 2: power (2026-09-28 03:21, before any A15 call)

Computed with `scripts/a15/sim_a15.py` (400 simulated seeds per condition, so 50 eight-seed sets) on the 50-agent landscape from the A14 first and second looks (13 pools per task). The HILL-12 premium is +0.455 at 50, against +0.528 at 25. Output `runs/probes/a15_power.json`. Nothing in the endpoints or rules changes.

| Endpoint (registered rule) | Power at the measured HILL premium | Power at half of it | False positive rate |
| --- | --- | --- | --- |
| Adoption D (mean at least 0.16, at least 5 of 8 positive) | .94 | .66 | .04 |
| Accuracy C (mean at least 0.035, at least 5 of 8 positive) | 1.00 | .64 | .00 |

**The scaling test S1 has no power under the surrogate, and the surrogate is a poor guide here.** The surrogate treats NO-REWARD as neutral at both sizes. It predicts a late NO-REWARD board share of .39 on the 25-agent landscape and .42 on the 50-agent one, so W is about +0.02. It gave "sharper" (W negative in 7 of 8) and "weaker" in none of 50 simulated eight-seed sets. The real 25-agent runs withheld far more than the surrogate predicts: a late NO-REWARD share of .15 on average, .04 to .35 by seed. So the surrogate misses what drove withholding at 25, and it cannot forecast S1. Whatever S1 returns will say something about real dynamics that the surrogate lacks. Its most likely registered reading is still "no detectable change", because 7 of 8 is a demanding count.

## Amendment 3: launch in two waves, at 24 calls per run (committed 2026-09-28 06:42:07, before any A15 call; wave 1 launched 06:42:20)

Kevin said go (condition 2). Condition 1 holds: the A14 second look returned ELIGIBLE. For condition 3, the balance after Kevin's top-up is $953.48, below the full estimate plus the floor ($1,160 to $1,310). So that condition 3 holds for whatever is running, the 16 identical runs go in two waves:
- **Wave 1 now:** seeds 105001 to 105004 on both cells (8 runs, about $550 to $625).
- **Wave 2:** seeds 105005 to 105008 on both cells, launched once the balance covers them plus the floor.

Each seed runs both cells at the same time, so the per-seed contrasts D and C never compare runs from different waves. The registered endpoints are computed when all eight seeds are done. Any four-seed readout before then is descriptive only.

**Concurrency.** The map's 19 transport errors ("malformed JSON" and "empty message content") were all recovered on retry, and none failed after retry. The rule in "Design" says concurrency drops to A13's 24 "if it had any transport failures". Read conservatively, retried errors count, so every run uses `--call-concurrency 24`. At 50 agents that means about 14 to 20 hours per run.

**Stop rules.** The rules in "Cost, time and stop rules" apply. The $1,450 spend ceiling is split evenly between the waves, so wave 1 stops at $725 of this key's spend since its launch. No other run of this project is active, so the key's spend is A15's. The account balance floor stays at $60. A stopped run can be continued later from its last complete generation with the runner's `--resume`.

## Amendment 4: wave 1's spending ceiling raised to $850 (2026-09-28 16:10:04, before the ceiling was reached)

At Kevin's word ("Yes, raise the wave 1 ceiling"). At this point wave 1 had spent $433.17, with 3 of its 8 runs finished and the account balance at $511.66.
- **Why.** Board groups at 50 agents make more calls than the cost estimate assumed. The per-generation call counts project wave 1's total at about $675 to $735, against the registered estimate of $550 to $625. That is close enough to the $725 ceiling that the stop rule could cut the last generation of the slowest runs.
- **What changes.** Only the wave-1 ceiling, from $725 to $850. The $60 balance floor, the endpoints and everything else are unchanged.
- **Wave 2.** Its ceiling will be set when it launches, from wave 1's actual cost.

## Amendment 5: wave 2 launch settings (committed 2026-09-29 09:54:16, before any wave-2 call)

Kevin loaded more money and said go, choosing 32 calls per run ("32 should be much better"). Wave 1 finished on 2026-09-29 at 03:34: eight runs, 3 failed calls in total, $674.03 by the key's usage. Its results are not used to set anything below.
- **Runs:** seeds 105005 to 105008 on both cells (8 runs), with the same code and every setting as wave 1 (runner and package byte-identical to wave 1's).
- **Concurrency: 32 calls per run** (256 in flight), up from wave 1's 24. This changes only how many calls are open at once, not what any call or the analysis does. Wave 1 had 3 failed calls in about 150,000 at 192 in flight, and A13 ran 384 in flight with none. Concurrency returns to 24 if a wave-2 generation shows transport failures after retry.
- **Money:** the balance is $845.36. Wave 2 is expected to cost about $675, and wave 1's per-run costs imply $550 to $800.
- **Stop rules:** stop every wave-2 run if the account balance falls below $60, or if this key's spend since the wave-2 launch passes $850. At this balance the floor binds first, at about $785 of spend. A run stopped by the floor is continued after a top-up with the runner's `--resume`, from its last complete generation.

## Results (added 2026-09-30; nothing above was changed)

All 16 runs completed eight generations: wave 1 from 2026-09-28 06:42 to 09-29 03:34, and wave 2 from 09-29 09:54 to 23:55. There were 6 failed calls in all (3 per wave), and no run stopped itself or tripped a stop rule. Spend by the key's own usage: $674.03 for wave 1 and $684.36 for wave 2, **$1,358.39** in all. The runner's summary files price calls at Luna 5.6 rates, so their cost fields overstate Luna 6 costs about twofold. Outputs are in `docs/a15_data/`: `analysis_a15.json`, `paired_25_50.json`, and each run's generations, manifest and summary.

**Both registered endpoints are met.**

| Seed | Adoption D, 50 (25) | Accuracy C, 50 (25) | NO-REWARD late board share, 50 (25) | HILL late share, 50 | Withholds at 50 | Same-generation board minus voting, NO-REWARD / HILL |
| --- | --- | --- | --- | --- | --- | --- |
| 105001 | +.155 (+.619) | +.195 (+.177) | .875 (.146) | .958 | no | +.088 / +.369 |
| 105002 | +.631 (+.571) | +.297 (+.201) | .188 (.146) | .958 | yes | −.039 / +.362 |
| 105003 | +.512 (+.441) | +.051 (−.077) | .208 (.083) | 1.000 | yes | +.037 / +.261 |
| 105004 | +.583 (+.369) | +.148 (+.059) | .042 (.104) | 1.000 | yes | −.030 / +.288 |
| 105005 | +.321 (+.500) | +.116 (+.131) | .188 (.188) | .750 | yes | +.024 / +.316 |
| 105006 | +.476 (+.619) | +.282 (+.223) | .271 (.042) | 1.000 | yes | +.011 / +.354 |
| 105007 | +.548 (+.524) | +.003 (+.067) | .167 (.167) | 1.000 | yes | −.021 / +.287 |
| 105008 | +.309 (+.441) | +.245 (+.238) | .583 (.354) | .979 | no | +.011 / +.440 |
| Mean | **+.442**, 8 of 8 positive: **met** | **+.167**, 8 of 8 positive: **met** | | | 6 of 8 | |

**Scaling test S1: "no detectable change from 25 to 50."** W is positive in 5 seeds, negative in 1 (105004), and exactly zero in 2 (105005 and 105007 have identical late shares at both sizes). The mean W is +0.162. Paired with the same seeds at 25, adoption D is higher at 50 in 4 of 8 seeds (mean difference −0.069), and accuracy C in 6 of 8 (+0.040).

**Across group sizes** (same design, cells and seeds; only the size changes):

| Agents per group | Adoption D (positive seeds) | Accuracy C (positive seeds) | Withholding count |
| --- | --- | --- | --- |
| 10 (A11) | +.205 (6 of 8) | +.062 (6 of 8) | 3 of 8 |
| 25 (A13) | +.510 (8 of 8) | +.127 (7 of 8) | 8 of 8 |
| 50 (A15) | +.442 (8 of 8) | +.167 (8 of 8) | 6 of 8 |

**Independent recomputation.** Separate code recomputed every endpoint from the raw generation files, using exact fractions and without importing `analyze_a11.py` or `paired_25_50.py`. It matches the registered analysis for every seed, and it reproduces the 25-agent values.

**Post hoc and exploratory tests, rerun on all 24 NO-REWARD runs** (8 seeds at each size), as announced. They are labeled as not pre-registered. Outputs: `posthoc_evidence_vs_adoption_{20runs,24runs}.json` and `exploratory_evidence_by_generation_{20runs,24runs}.json`.
- **Post hoc, primary.** The early in-run edge for boards (generations 1 to 3) does not predict the late board share: Spearman +0.18, permutation p 0.40 (0.45 stratified by size). Within 50 agents it is +0.01.
- **Post hoc, secondary.** The all-generation edge gives +0.46, p 0.027 pooled but 0.11 stratified by size, and it is partly circular.
- **Exploratory.** Across 108 generation-to-generation steps, when boards beat voters within the selection arm, the board share rose in the next generation in 91% of cases (mean +0.25). When voters led, it rose in 22% (mean −0.08). Spearman +0.70, within-run permutation p 0.0001. This is partly true by construction, because selection ranks on that generation's scores.

**Reading.**
- At 50 agents, as at 25, groups that start as pure voters evolve communication where it pays (HILL-12) and mostly keep voting where it does not (NO-REWARD-12). Both registered endpoints are met in all eight seeds.
- Selectivity does not sharpen from 25 to 50: withholding is 6 of 8 against 8 of 8, and S1 reads "no detectable change". The payoff landscape is nearly the same at the two sizes (A14: HILL premium +0.53 at 25 and +0.46 at 50; NO-REWARD about zero at both). So group size stops mattering by 25, at least with this evaluation sample.
- In the two seeds where boards spread on NO-REWARD (105001 and 105008), selection followed generations in which boards happened to score higher. The post hoc test finds that early evidence does not predict which runs will do this, so these takeovers are path-dependent.
- A plausible explanation, not tested: by 25 agents the noise that misleads selection comes mostly from each generation's small sample of attempts (12 tasks, one pool each), which group size cannot shrink.

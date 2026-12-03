# A13: does communication evolve where it pays in groups of 25 agents? (A11 at 25 agents)

Registered 2026-09-25 before launch. Exploratory. Kevin asked for the setup; the launch waits on funding (OpenRouter top-up or Prime Intellect credits). Everything below is fixed now.

## Why

At 10 agents, A11 (eight seeds) met its eight-seed tests: communication was adopted where it pays in seven of eight seeds and withheld where it does not in three. The 25-agent reward curve (A12) shows the same cells separate more sharply at 25: on HILL-12 voting .31 against .83 for the reasons-and-confidence board (premium +.53, against +.27 at 10); on NO-REWARD-12 voting .53 against .50 (−.03). A13 repeats A11 exactly with 25 agents per group, so the only difference from the 10-agent result is group size.

## Design

- `openai/gpt-6-luna`, medium effort, `max_tokens` 32,768; `scripts/group_structure_evolution.py` with the new opt-in `--agents 25` (default 10 unchanged: fake runs byte-identical; unit test; 506 tests pass). The genome is unchanged; the proposer allele is read as tenths of the group, so alleles 10, 8, 6, 5, 4, 2 give 25, 20, 15, 13, 10 and 5 proposers, and the rest deliberate. Read scopes (all, half, two), final vote, post content and adoption policy are unchanged.
- Cells A10's HILL-12 and NO-REWARD-12 (ARC-AGI-1), unchanged. Start `--initial voters`. Ranking `--ranking current_generation`. Population 12, 8 generations, 12 tasks per generation, one pool (25 blind proposals) per task, selection and random-parent control arms in lockstep on shared pools.
- Seeds 105001 to 105008, the same seeds as A11 (paired with the 10-agent runs by seed), each on both cells: 16 runs, call concurrency 24 each (384 in flight; checked for rate-limit failures in the first 20 minutes).

## Endpoints (the A11 eight-seed rules, unchanged, for a like-for-like comparison)

- **Primary (adoption):** per seed, D = HILL minus NO-REWARD of the mean over generations 1 to 7 of selection-arm minus control-arm share of deliberating groups. Success: mean D ≥ 0.16 and D > 0 in at least 5 of 8 seeds.
- **Secondary (accuracy):** per seed, C = HILL minus NO-REWARD of the mean over generations 1 to 7 of selection minus control accuracy. Success: mean C ≥ 0.035 and C > 0 in at least 5 of 8.
- **Withholding count (descriptive), as in A11:** selection board share on NO-REWARD averages at most .5 over generations 4 to 7 while HILL averages at least .75.
- **10 versus 25 (descriptive):** per seed and endpoint, the 25-agent value minus the A11 10-agent value for the same seed.
- Analysis: `scripts/a11/analyze_a11.py --runs-root runs/a13 --seeds 105001 ... 105008 --d-threshold 0.16 --min-positive 5`.

## Power (offline surrogate, `scripts/a13/sim_a13.py`)

Landscape from the 25-agent curve on these cells. With the rules above (the surrogate's own eight-seed null threshold is 0.128, so 0.16 is conservative): adoption power .99 at the measured premium and .93 at half; accuracy .99 and .97. The surrogate under-predicted adoption on NO-REWARD at 10 agents, so these are a guide, not a forecast.

## Cost, time, stop rule

About $690 (the A11 eight-seed spend, $255.73, times 2.7 for 2.5 times the calls plus longer deliberator prompts); likely range $600 to $750. About 7 hours for a typical run and 10 for the slowest at 24 calls in flight per run. Stop if the account balance falls below $60.

## Results (added 2026-09-26 after all sixteen runs finished; nothing above was changed)

All sixteen runs completed eight generations with no failed calls, at 384 calls in flight; the stop rule never fired. Spend $534.01 by the account balance. Outputs: `docs/a13_data/analysis_a13.json` and, for the paired comparison, `docs/a13_data/analysis_a11_8seeds_for_comparison.json`.

**Both registered endpoints met, decisively.**

| Seed | Adoption D, 25 (10) | Accuracy C, 25 (10) | Selection board share on NO-REWARD, generations 4 to 7, 25 (10) | Same-generation board minus voting, NO-REWARD / HILL |
| --- | --- | --- | --- | --- |
| 105001 | +.619 (−.012) | +.177 (+.078) | .15 (.90) | +.010 / +.292 |
| 105002 | +.571 (+.071) | +.201 (+.132) | .15 (.96) | −.073 / +.230 |
| 105003 | +.441 (+.429) | −.077 (+.016) | .08 (.19) | −.133 / +.175 |
| 105004 | +.369 (+.441) | +.059 (+.123) | .10 (.29) | +.067 / +.162 |
| 105005 | +.500 (−.202) | +.131 (−.004) | .19 (.65) | −.065 / +.233 |
| 105006 | +.619 (+.583) | +.223 (+.137) | .04 (.12) | −.033 / +.298 |
| 105007 | +.524 (+.107) | +.067 (−.035) | .17 (.46) | +.019 / +.250 |
| 105008 | +.441 (+.226) | +.238 (+.048) | .35 (.73) | −.011 / +.345 |
| Mean | **+.510**, 8 of 8 positive (≥ .16: **met**) | **+.127**, 7 of 8 positive (≥ .035: **met**) | | |

- **Withholding in 8 of 8 seeds** (A11 at 10 agents: 3 of 8). Final-generation selection board share: HILL 1.00 in seven seeds and .92 in one; NO-REWARD .08 to .42.
- **Paired with the 10-agent seeds (descriptive):** D is higher at 25 in 7 of 8 seeds (mean difference +.305), C in 6 of 8 (+.065), and the NO-REWARD board share is lower at 25 in all 8.
- Within a generation, boards beat voting on HILL by +.16 to +.35 in every seed. On NO-REWARD they score below voting in five of eight seeds, within +.02 of it in two more, and +.07 above it in one (range −.13 to +.07).

**Reading.** With 25 agents per group and selection that compares groups on the same tasks, groups that start as pure voters evolve a communication structure where it pays and keep voting where it does not, in every seed. The same design at 10 agents met its tests but withheld communication in only three of eight seeds. Two plausible reasons, not separated here: at 25 a group's answer on a task varies less from one attempt to the next, so selection's comparisons are less noisy; and on NO-REWARD the board is slightly worse than voting at 25 rather than neutral, so selection has a reason to remove it. The paired design (same seeds, same cells, same code, only group size changed) makes group size the only difference between the two results.

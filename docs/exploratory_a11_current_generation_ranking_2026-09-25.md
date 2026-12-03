# A11: does communication spread only where it pays when selection compares groups on the same tasks?

Registered 2026-09-25 before launch. Exploratory follow-up to A10. Kevin approved the run and up to four seeds; Alejandro approved the ranking redesign on 2026-09-23.

## Why

A10 met its registered endpoint (selection gained more over the control on HILL than on NO-REWARD), but board adoption was not reward-specific: selection spread boards in both cells. Within a generation, on the same pools, boards and voting scored the same on NO-REWARD (board minus voting −.014 to +.002 in four runs) and boards won by about +.20 on HILL. The spread on NO-REWARD therefore came from the ranking, which pools accuracy across generations that drew different pools: a new genotype, almost always a board, is scored on one generation while the voting genotype carries hundreds of evaluations from others.

## Design

Identical to A10 option B except the ranking.

- `openai/gpt-6-luna`, medium effort, `max_tokens` 32,768; `scripts/group_structure_evolution.py`, unchanged constructor, population 12, 8 generations, 12 tasks per generation, one pool per task, ten-call budget, selection and random-parent control arms in lockstep on shared blind pools.
- Cells: A10's HILL-12 and NO-REWARD-12 (ARC-AGI-1), unchanged.
- Start `--initial voters`: every generation-0 group is a pure voter.
- **Ranking `--ranking current_generation`** (new opt-in flag, default unchanged, fake runs byte-identical, unit test): each member is ranked by its genotype's accuracy on the current generation's shared pools, all copies pooled; ties go to the genotype with more evaluations in memory, then index.
- Seeds 105001, 105002, 105003, 105004, each run on both cells (paired). Eight runs, call concurrency 24.

## Endpoints

- **Primary (adoption):** per seed, D = [mean over generations 1 to 7 of selection-arm minus control-arm share of deliberating groups] on HILL minus the same on NO-REWARD. **Success: mean D over the four seeds ≥ 0.21 and D > 0 in at least three of four seeds.** 0.21 is the 95th percentile of the four-seed mean under the simulated null (HILL flattened); the rule's simulated false-positive rate is .053.
- **Secondary (accuracy):** per seed, C = G(HILL) − G(NO-REWARD) as registered for A10. Success: mean C ≥ 0.035 and C > 0 in at least three of four seeds.
- Descriptive: final-generation deliberating share and allele frequencies in the selection arm by cell; the same-generation board-minus-voting difference by cell.

## Power (offline surrogate, `scripts/a11/sim_a11.py`)

Four seeds, rule above. Adoption: .61 if the HILL premium is as measured, .33 at half, .23 at a third. Accuracy: .85, .48, .29. In the surrogate, the new ranking lowers the final deliberating share on NO-REWARD from .73 (A10's ranking) to .45 while HILL stays near .9. The surrogate under-predicted A10's adoption (it gave .73 on NO-REWARD where the runs reached .97), so these figures are a guide, not a forecast.

## Cost and stop rule

About $39 per seed pair by A10's option-B runs at the account balance rate, about $156 in total. Balance at registration $255.05. If the balance falls below $60, stop and report.

## Results (added 2026-09-25 after all eight runs finished; nothing above was changed)

All eight runs completed eight generations with no failed calls; the stop rule never fired. Spend $157.58 by the account balance. Endpoints from `scripts/a11/analyze_a11.py` (committed and fake-tested before launch); output in `docs/a11_data/analysis_a11.json`.

| Seed | Adoption D | Accuracy C | Final selection board share, HILL | Final, NO-REWARD | Same-generation board minus voting, NO-REWARD |
| --- | ---: | ---: | ---: | ---: | ---: |
| 105001 | −.012 | +.078 | 1.00 | 1.00 | +.061 |
| 105002 | +.071 | +.132 | .92 | .92 | +.014 |
| 105003 | +.429 | +.016 | 1.00 | .25 | −.029 |
| 105004 | +.441 | +.123 | 1.00 | .58 | +.032 |
| Mean | **+.232** (≥ .21, 3 of 4 positive: **met**) | **+.087** (≥ .035, 4 of 4 positive: **met**) | | | |

On HILL, boards beat voting within a generation by +.16 to +.21 in every seed.

**Trajectories (selection arm, groups with a board, of 12, generations 0 to 7).** HILL: 105001 0,2,1,3,6,12,12,12; 105002 0,2,5,11,12,11,12,11; 105003 0,0,2,3,7,12,12,12; 105004 0,0,1,4,12,12,12,12. NO-REWARD: 105001 0,2,1,3,7,12,12,12; 105002 0,2,5,5,12,11,12,11; 105003 0,0,2,1,3,3,0,3; 105004 0,0,1,1,3,1,3,7. In 105003 the random-parent control drifted to 11 of 12 boards on both cells while selection held NO-REWARD at 0 to 3.

**Reading.** When selection compares groups on the same tasks, communication is adopted where it pays: in all four seeds boards took over on HILL by generation 4 or 5. It was withheld where it does not pay in two of four seeds (105003 held NO-REWARD at 0 to 3 boards while its control drifted to 11; 105004 stayed at 1 to 3 until the last generation) and not in the other two, where the NO-REWARD trajectory tracked HILL almost exactly. What separates the two pairs is not established: the same-generation board-minus-voting differences on NO-REWARD are small in every seed (−.029 to +.061) and do not order the outcomes cleanly (105002 spread boards at +.014, 105004 mostly withheld them at +.032). The registered primary endpoint is met, just above its threshold, and rests on two of four seeds; this is moderate evidence, not a settled result.

**Against A10 option B** (same design, pooled ranking): final NO-REWARD board share 1.00 and .92 in A10, against 1.00, .92, .25 and .58 here; the HILL share is at or near 1.00 in both.

## Extension (registered 2026-09-25 after the first four seeds and before seeds 105005 to 105008 ran)

Kevin approved four more seeds after the result above. The four-seed result above remains the registered test; the extension is reported separately and never replaces it.

- Seeds 105005, 105006, 105007, 105008, both cells, design and code identical to the first four (same runner flags, cells, model, concurrency).
- **E1, the new seeds alone (replication):** the original rule. Adoption: mean D ≥ 0.21 and D > 0 in at least 3 of 4. Accuracy: mean C ≥ 0.035 and C > 0 in at least 3 of 4.
- **E2, all eight seeds:** adoption mean D ≥ 0.16 and D > 0 in at least 5 of 8 (0.16 is the 95th percentile of the eight-seed mean under the simulated null; the rule's simulated false-positive rate is .050; power .88 if the HILL premium is as measured, .58 at half). Accuracy mean C ≥ 0.035 and C > 0 in at least 5 of 8.
- **Withholding count (descriptive):** a seed withholds communication where it does not pay if the selection arm's board share on NO-REWARD averages at most .5 over generations 4 to 7 while HILL averages at least .75. This definition was written after seeing the first four seeds (it classifies 105003 and 105004 as withholding, 105001 and 105002 as not) and before the new seeds ran. Reported: count out of eight, and out of the four new seeds.
- Analysis: `scripts/a11/analyze_a11.py` with `--seeds 105005 105006 105007 105008` (E1) and `--seeds 105001 ... 105008 --d-threshold 0.16 --min-positive 5` (E2). The defaults reproduce the four-seed analysis exactly (checked).
- Cost about $160; balance at registration $295.57; stop if it falls below $60.

## Extension results (added 2026-09-25 after seeds 105005 to 105008 finished; nothing above was changed)

All eight extension runs completed eight generations with no failed calls; the stop rule never fired. Spend $98.15 by the account balance. Outputs: `docs/a11_data/analysis_a11_E1.json`, `docs/a11_data/analysis_a11_E2.json`.

| Seed | Adoption D | Accuracy C | Selection boards of 12 by generation, HILL | NO-REWARD | Withholds |
| --- | ---: | ---: | --- | --- | --- |
| 105005 | −.202 | −.004 | 0,0,1,5,3,1,1,5 | 0,0,1,1,3,6,10,12 | no |
| 105006 | +.583 | +.137 | 0,1,2,7,12,12,12,12 | 0,1,2,0,0,0,1,5 | yes |
| 105007 | +.107 | −.035 | 0,1,1,1,3,7,12,12 | 0,1,1,4,3,1,6,12 | no |
| 105008 | +.226 | +.048 | 0,0,2,9,12,11,12,12 | 0,0,2,2,3,8,12,12 | no |

- **E1, the new seeds alone: not met.** Adoption mean D +.179 (threshold .21; 3 of 4 positive). Accuracy mean C +.037 with 2 of 4 positive (3 required).
- **E2, all eight seeds: met.** Adoption mean D +.205 (threshold .16), positive in 6 of 8. Accuracy mean C +.062, positive in 6 of 8.
- **Withholding: 3 of 8 seeds** (105003, 105004, 105006), 1 of the 4 new ones.

**Reading.** Over eight seeds, selection that compares groups on the same tasks adopts communication more where it pays than where it does not, and the registered eight-seed tests pass; the replication on the four new seeds alone does not pass its own rule. Seed to seed the outcome varies widely. Boards took over HILL in seven of eight seeds (in 105005 they never did, and the final population was mostly voters). On NO-REWARD, selection withheld boards through generation 7 in three seeds; in others boards arrived there later than on HILL (105007 and 105008 by one to three generations) or at the same time (105001, 105002). Descriptively, and not registered: in six of eight seeds boards reached HILL strictly before NO-REWARD. The consistent finding is that communication is adopted where it pays; withholding it where it does not pay happens in a minority of seeds. With one pool per task and twelve tasks per generation, each genotype's score is noisy, and a board that is neutral on average beats voting by chance often enough to spread; less noisy fitness (more pools per task) or a cost to communicating would sharpen withholding.

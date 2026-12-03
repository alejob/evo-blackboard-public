# A10: reward-directed evolution on GPT-6 Luna, from a mixed population (A) and from pure voters (B)

Registered 2026-09-24, before launch. Exploratory. Kevin approved both options and the budget; Alejandro approved the redesign (fitness-only ranking) in his email of 2026-09-23.

## Question

Do groups of GPT-6 Luna agents evolve the communication structure that pays, on tasks where it pays, and not on difficulty-matched tasks where it does not? A starts from the runner's usual mixed population (A6's design, new model). B starts with every group a pure voter, so any communication has to arise by mutation and survive selection.

## Model and measurement behind the cells

- Model `openai/gpt-6-luna`, medium effort, `max_tokens` 32,768, OpenRouter default routing (OpenAI, Azure and Bedrock serve the same closed weights). In calibration and curve runs Luna 6 had no length-outs and essentially no failures.
- Reward map from the A10 reward curve and cell confirmation: 13 shared pools per candidate task, empirical-Bayes-shrunk premium of the 5+5 board with reasons and confidence over ten-way voting (`scripts/a10/task_atlas.py`, `docs/a10_data/`).
- Cells, ARC-AGI-1, by the rule in `scripts/a10/make_cells_and_power.py`:

| Cell | Tasks | Solo | Voting | 5+5 prc board | Shrunk premium |
| --- | ---: | ---: | ---: | ---: | ---: |
| HILL-12 | 12 | .184 | .314 | .699 | +.271 |
| NO-REWARD-12 | 12 | .223 | .487 | .410 | +.023 |

NO-REWARD is matched on solo rate; its voting accuracy is higher, a property of tasks where the board adds nothing (a coherent plurality).

## Design

- Runner `scripts/group_structure_evolution.py`, unchanged constructor (4 survivors, uniform crossover, mutation 0.6), population 12, 8 generations, 12 tasks per generation, one pool per task (`--reps-per-task 1`), the ten-call budget, selection and random-parent control arms in lockstep on shared blind pools, fitness = pooled accuracy of the genotype in its arm.
- Ranking `--ranking fitness_only` for both options (new opt-in flag; the default distinct-first rule is unchanged and gives byte-identical fake runs). Under the default rule a pure-voting genotype can hold at most one elite slot, which biases any start toward boards (A7 note).
- A: `--initial default`, seeds 103001 and 103002, each seed run on both cells (paired).
- B: `--initial voters`, seeds 104001 and 104002, each seed run on both cells (paired).
- Eight runs, call concurrency 24 each.

## Endpoints

- Primary, for each option separately: per seed, C = G(HILL) − G(NO-REWARD), where G = mean over generations 1 to 7 of selection-arm accuracy minus control-arm accuracy. **Success: C > 0 in both seeds and mean C ≥ 0.035.** The threshold is at or above the 95th percentile of the two-seed mean under the simulated null (HILL flattened) for every gene-model shape (0.021 to 0.034).
- Secondary: selection minus control share of near-optimal structures (4 to 6 proposers, every deliberator reads all proposals) on HILL minus NO-REWARD; allele frequencies in the final populations (posting reasons and confidence, read scope, proposer count); for B, the generation at which deliberating groups first exceed half of the selection arm on each cell.
- Analysis with `scripts/a6/analyze_a6.py` (A6's registered endpoint code) per option, plus a structure summary; costs recomputed at Luna 6 prices ($0.10 and $0.50 per million), since the runner's built-in cost line uses Luna 5.6 prices.

## Power (offline surrogate, `runs/probes/a10_power.json`)

| | Luna 6 premium as measured | Premium shrinks to a third (as A6's did) |
| --- | ---: | ---: |
| A, 2 seeds | .90 to .99 | .23 to .55 |
| B, 2 seeds | .58 to .79 | .20 to .32 |

The structure endpoint is weak in simulation for both options (at most .65 for A, .15 for B). If B's two seeds disagree in sign, seeds 104003 and 104004 may be added; any such addition is reported as a post-registration extension.

## Cost and stop rule

About $36 per A run and $28 per B run at measured Luna 6 prices, about $260 in total. Balance at registration $477.96. If the balance falls below $60, stop and report.

## Results (added 2026-09-24 after all eight runs finished; nothing above was changed)

All eight runs completed eight generations with no failed calls; the stop rule never fired. Pairing checks pass (identical generation 0 and identical control sequences across cells within each seed). Spend $222.91 by the account balance ($185.82 from the runs' own token counts at Luna 6 prices; the balance figure is the one to use).

**Primary endpoint: met for both options.** `scripts/a6/analyze_a6.py`, threshold 0.035:

| Option | C, first seed | C, second seed | Mean C | Registered rule |
| --- | ---: | ---: | ---: | --- |
| A, mixed start (103001, 103002) | +.077 | +.103 | +.090 | met |
| B, voters start (104001, 104002) | +.120 | +.038 | +.079 | met |

Selection beat the random-parent control by more on HILL than on NO-REWARD in every seed of both options. Effect sizes are close to the surrogate's forecast (A about +.08 to +.16, B about +.05 to +.07), unlike A6, whose effect came in at about a third of forecast.

**What evolved on HILL** (modal selection-arm genotypes in the final generation): 6 or 5 proposers, every deliberator reads all proposals (three of four runs), proposals posted with reasons and confidence (all four runs). That is the optimum of Luna 6's measured reward curve: reasons and confidence add most, reading only two proposals erases the gain, two deliberators are too few.

**Adoption is not reward-specific.** In the selection arm, deliberating groups reached 97 percent of the last three generations in both cells for both options; the diff-in-diff of the deliberating share is 0.0 in every seed. From the voters start, selection took boards to 11 or 12 of 12 by generation 4 or 5 in both cells, while the control stayed at 3 to 7 of 12. The finer structure (read all, five proposers, reasons and confidence) was more strongly selected on HILL than on NO-REWARD in three of four seeds (diff-in-diff up to +.94) and reversed in one (B 104002, read all −.63).

**Mechanism behind non-specific adoption (diagnostic).** Fitness is pooled accuracy across generations, and each generation draws fresh pools. A new genotype enters with 12 evaluations from one generation; the voting genotype carries hundreds. In the voters-start runs on NO-REWARD, new board genotypes took elite slots with scores of .50 to .67 on 12 evaluations against the voting genotype's well-estimated .38 to .42. Because nearly every new genotype is a board, this noise favours boards whether or not they pay. A shrunk (Bayesian) fitness, or ranking within a generation on common pools, would remove it; that is a change for a future run, not this one.

**Reading.** Groups of Luna 6 agents evolve toward the communication structure that pays, and they gain from it where it pays and not elsewhere; this holds starting from a population that already communicates and starting from no communication at all. Whether communication itself is adopted only where it pays is not shown: under this runner, boards spread in both cells.

Data: `docs/a10_data/evolution/` (per-run summaries, generation records and the two analysis outputs).

# A4: evolution on both sides of Luna's peak (design, pre-registered before launch)

Exploratory series, Kevin's worktree. Condition `group_structure_a4_v1`; never pooled with A3 or any v3 condition. Drafted 2026-09-21 after the Monday call; Alejandro's tracker may renumber it.

## 1. Question

The 2026-09-20 sweep (`docs/cooperation_demand_profile_2026-09-20.md`) measured, for Luna at medium effort, how much a shared board is worth over compute-matched voting as a function of how often one Luna fails the task alone. It is a payoff landscape, measured with hand-written structures and zero generations of selection. A4 asks whether selection acting on group structure recovers that landscape: does a population evolve deliberative, rationale-sharing structure where the curve says it pays, and not where the curve says it does not?

One correction to the record first. The 12 A3 evolution tasks were not in the sweep. Their blind accuracy, from the 320 shared blind draws per task in the A3 runs, is: 0.04, 0.05, 0.06, 0.07, 0.11, 0.13, 0.13, 0.20, 0.26, 0.33, 0.39, 0.88 (pooled 0.22). So A3 did not run on the flat part of the curve; it ran on a set that straddles it, four tasks near impossible, three at the peak, two on the shoulder, two on the flat, one easy. The A3 result (selection beats drift; champion about +5 over voting with an interval through zero) is what the curve predicts for a pooled mixture of those bands. A4 separates the bands.

## 2. Bands

Placement uses one variable only: single-worker blind accuracy from the sweep (30 draws per task), the same x axis as the curve. No arm's record enters the choice. Tasks used in A3 are excluded from the evolution draws and appear only as held-out tasks, where their 320-draw blind accuracy is more precise than the sweep's.

| Band | Blind accuracy alone | Sweep tasks | Curve (5+5 rationale board minus voting) |
| --- | --- | --- | --- |
| Peak | [0.05, 0.25): one Luna fails 75 to 95 percent | 17, plus 4 A3 | +33 [+11, +56] at 0.05 to 0.15; +7 [-11, +26] at 0.15 to 0.30 |
| Flat | [0.30, 0.50): one Luna fails 50 to 70 percent | 22 | +5 [-6, +16] |

The gap between the bands (0.25 to 0.30) is a deliberate buffer. Within each band the evolution pool of 12 is drawn with `random.Random(20260921)`, stratified proportionally across the two halves of the band, so pool and held-out have matched difficulty. Every other band task is held out. Split files: `scripts/a4/split_luna_peak.json` (12 evolve, 9 held out including the 4 A3 tasks; pool mean blind 0.153, held-out 0.149) and `scripts/a4/split_luna_flat.json` (12 evolve, 10 held out; pool mean blind 0.380, held-out 0.360). Per-task sweep gaps for these draws are in `scripts/a4/sweep_envelope_by_band.json`; at 3 pools per task they are noise and are not used for anything below. The band-level curve values above are the registered prior.

Voting accuracy in the sweep on the drawn pools: peak 0.34, flat 0.74. Neither band is at ceiling or floor for a ten-call group.

## 3. Design (A3 unchanged, run twice)

Everything from A3 carries over without modification: `scripts/group_structure_evolution.py`, genome `evo_blackboard/experiments/group_structure.py`.

- Group budget fixed at 10 Luna calls per task, medium effort, 16,384 max tokens.
- Genome: `proposers` (10, 8, 6, 5, 4, 2), `read_scope` (all, half, two), `final_vote` (deliberators, everyone), `post_content` (grid; grid plus rationale plus confidence), `adopt_policy` (neutral marker). 144 genotypes. Pure voting (10 proposers) and the hand-written 5+5 are in the space and seeded into generation 0.
- Population 12, 8 generations, 2 replicate pools per task per generation (24 evaluations per genotype per generation), 4 elites, uniform crossover, mutation 0.6, fitness memory (pooled accuracy over all of a genotype's evaluations in its arm), elites re-measured each generation.
- Common random numbers: each (task, replicate) pool of 10 blind proposals is drawn once and shared by all 24 genotypes of both arms. Pure voting on the same pools is therefore observed for free in every generation.
- Control arm: random parents and random elites, same pools, same process, in lockstep.
- Two seeds per band: peak 81001 and 82001, flat 83001 and 84001. Four runs, each with its selection and control arm.

## 4. Confirmation (after the runs, fresh pools)

Per band, one `scripts/group_structure_confirm.py` run at 20 replicate pools per task on the 12 evolution tasks (240 pools), arms: both selection champions, both control champions, `pure_sampling_10`, hand-written `5+5_prc`. Champion rule as in A3: highest pooled accuracy among genotypes with at least 48 evaluations in the arm. A second confirmation on the held-out band tasks at 10 pools per task (90 and 100 pools), same arms.

Effort comparator, reported alongside and not evolved: five high-effort Lunas voting, on the same tasks, from `scripts/mixed_ability_probe.py` pools. It is matched on dollars rather than calls, so it is a comparison, not an arm of the genome.

## 5. Registered predictions

Let premium(band) be the selection champion's accuracy minus `pure_sampling_10` on the 240 fresh pools of that band, averaged over the two seeds' champions, with a task-clustered bootstrap interval.

- **P1, the contrast (primary).** premium(peak) minus premium(flat) is at least +0.08, and the task-clustered 95 percent interval of the difference excludes zero. The curve's prior for the difference is about +0.11 (peak prior about +0.16 from the band mixture, flat prior about +0.05).
- **P2, peak.** premium(peak) is at least +0.10 on the evolution tasks and at least +0.05 on the held-out band tasks.
- **P3, flat.** premium(flat) is at most +0.05 on the evolution tasks, with the interval's upper end below +0.12.
- **P4, structure.** In generations 5 to 7 of the peak runs, the selection arm carries `post_content` = rationale plus confidence in at least 75 percent of the population and `proposers` of 6 or fewer in at least 75 percent, in both seeds. In the flat runs the same two frequencies are reported, with the prediction that at least one of them is below 75 percent in each seed. Both are compared with the control arm's frequencies, which are the drift reference.
- **P5, positive and negative controls, both bands.** Selection minus control over generations 5 to 7 is positive in every run (selection avoids the structures that lose, such as reading two peers, at every difficulty; this is not a test of the thesis). The marker `adopt_policy` stays within the control arm's distribution in every run.
- **P6, envelope, reported without a threshold.** premium(band) against the band's curve prior, and the within-run version: the selection population's mean accuracy minus pure voting on the shared pools of generations 5 to 7 (72 pools times 12 genotypes per run).

What would falsify the thesis: P1 fails with premium(flat) as large as premium(peak), or P2 fails with the peak population converging on pure voting. What would weaken it without falsifying: P1 holds but P4 does not, meaning selection finds an advantage at the peak through a structure other than rationale sharing, which is a result of its own and is reported as such.

## 6. Guards and hygiene

- Fake-mode dry run of both splits passed (2026-09-21) before any live call.
- Reconciliation every generation; transport failures retried once and flagged; a generation with more than 10 percent failed calls stops the run; `--resume` continues from the last complete generation. Luna has had zero failed calls in every run to date.
- Runs are launched with `setsid` and `caffeinate -is` from this worktree, never from inside a Monitor. Concurrency 40 per run; at most two runs at once until the first generation of each has reconciled.
- Secret scan before every commit. No results are pooled across conditions. Nothing here touches the v3 runner or the TASK-082 files.
- Analysis: `scripts/group_structure_analysis.py evolution --run` per run; confirmation arms by `... confirm --dir --a --b`; the band contrast and P4 frequencies need a short new script (`scripts/a4/band_contrast.py`, to be written before launch, tested in fake mode).

## 7. Cost and time

Measured A3 rates: $120 and $105 per seed for 8 generations with both arms (about 21,000 calls), 6.3 and 5.7 hours at concurrency 40. Confirmation: $20 per 120 pools with six arms.

| Item | Peak band | Flat band |
| --- | --- | --- |
| Two evolution seeds, both arms | $230 | $230 |
| Confirmation, 240 fresh pools, six arms | $40 | $40 |
| Held-out confirmation, 90 and 100 pools | $15 | $17 |
| Effort comparator, five high-effort voters | $25 | $25 |
| Band total | about $310 | about $312 |

Both bands: about $620 at list price, or about $570 without the effort comparator. Wall clock about 13 hours with two runs at a time, about 7 hours with all four at once. Current balance about $400, so the account needs about $250 more before launch, from the grant's unspent $7,000.

## 8. Launch commands (not yet run)

```
cd ~/Desktop/evo-blackboard-a2
P=../evo-blackboard/.venv/bin/python
for s in 81001 82001; do /usr/bin/python3 -c "import os,sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])" caffeinate -is $P scripts/group_structure_evolution.py --mode live --replicate-seed $s --split scripts/a4/split_luna_peak.json --out runs/a4_two_band/luna_peak_seed$s > runs/a4_two_band/luna_peak_seed$s.log 2>&1 & done
for s in 83001 84001; do /usr/bin/python3 -c "import os,sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])" caffeinate -is $P scripts/group_structure_evolution.py --mode live --replicate-seed $s --split scripts/a4/split_luna_flat.json --out runs/a4_two_band/luna_flat_seed$s > runs/a4_two_band/luna_flat_seed$s.log 2>&1 & done
```

Launch requires Kevin's word and a loaded balance.

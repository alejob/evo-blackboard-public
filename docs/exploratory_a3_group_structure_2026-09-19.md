# Exploratory A3: what the A2 replicates showed, and the redesigned pilot

Exploratory work by Kevin Vallier and Claude (Fable 5.1) on the 12 evolution
tasks only. Alejandro's validation and final tasks are untouched, and nothing
here is pooled with any v3.x condition. Written before any A3 live data exists.

## 1. Result of the A2 replicates (2026-09-19, $180)

Two selection seeds, each with a task-matched random-parent control, single-trial
units, 8 generations, population 12, 8 tasks per generation. All 32 generations
reconciled, zero failed calls.

| Seed | Selection minus control, generations 0 to 7 | Last three | Gen-0 noise floor |
| --- | --- | ---: | ---: |
| 52001 | -.02 +.11 +.04 -.04 +.08 +.04 +.10 +.05 | +0.066 | -0.02 |
| 53001 | +.06 -.14 -.05 -.05 -.01 -.01 -.03 -.06 | -0.035 | +0.06 |

No selection effect distinguishable from noise. `verify_first`, which fixed in the
first pilot seed, ended at 0.17 and 0.00; one random-parent control fixed
`post_content = proposal` in 12 of 12 by drift alone.

## 2. Two diagnoses, both from the 3,072 logged trials

**The fitness signal was noise.** Identical rule-sets on the same tasks in the same
generation differ by 0.16 accuracy on average (103 pairs); the spread across
different rule-sets is 0.14 to 0.16. The same genotype's centred accuracy in
consecutive generations correlates at r = 0.21. The blind round alone, which no
board rule can influence, explains 32 percent of outcome variance.

**The search space held nothing better than the baseline.** Linear probability
model with task fixed effects, task-cluster bootstrap intervals:

| Allele (vs reference) | Effect on accuracy | 95% CI |
| --- | ---: | --- |
| read two random peers (vs all four) | -0.070 | [-0.121, -0.032] |
| read one random peer (vs all four) | -0.127 | [-0.202, -0.052] |
| two board rounds (vs one), at +46% tokens | +0.020 | [-0.023, +0.058] |
| verify_first (vs free) | -0.015 | [-0.038, +0.007] |
| never_adopt (vs free) | +0.006 | [-0.047, +0.059] |
| only_if_disagreement (vs always) | -0.003 | [-0.031, +0.028] |
| rationale / rationale + confidence (vs grid only) | -0.036 / +0.020 | both span 0 |

Only how much of the board a worker reads matters, and the hand-written rule
already reads all of it. Decision rules the harness could apply (skip the board
when two or more blind answers agree, pool blind and board votes) were evaluated
off-policy on the same logs and change accuracy by less than 1.5 points, because
wrong answers agree with each other too.

**What does have leverage** (emulated from the same logs, task-weighted):

| Structure, 10 calls unless noted | Accuracy |
| --- | ---: |
| 5 blind workers only (5 calls) | 0.319 |
| 10 blind workers, plurality (pure sampling) | 0.452 |
| 5 propose + 5 deliberate, read all | 0.512 |
| 5 propose + 5 deliberate, read two / read one | 0.456 / 0.410 |
| 5 propose + 3 / 1 deliberators, read all | 0.455 / 0.406 |
| 15 / 20 blind workers | 0.529 / 0.576 |

At equal compute, deliberation beats pure sampling by about 6 points when every
proposal is read, ties it when two are read, and loses to it when one is read.
Structure spans 20 points; board wording spans 3.

## 3. The A3 design

Every group spends exactly **10 calls** per task. The genome decides how.

| Gene | Alleles | Role |
| --- | --- | --- |
| `proposers` | 10, 8, 6, 5, 4, 2 (deliberators = 10 - proposers) | structure |
| `read_scope` | all, half, two posted proposals per deliberator | structure |
| `final_vote` | deliberators only, everyone | structure |
| `post_content` | grid only, grid + rationale + confidence | information |
| `adopt_policy` | free, verify_first | **neutral marker** (measured null in A2) |

144 genotypes. Pure sampling and the hand-written 5+5 rule are both in the space
and both seeded into generation 0, so the compute-matched comparison is part of
the search. Deliberators are fresh workers who see the posted proposals, as in
every earlier condition (a board-round prompt never contained the worker's own
first answer).

Noise fixes:

1. **Common random numbers.** Blind proposals are rule-independent, so each
   (task, replicate) pool of 10 proposals is drawn once and shared by all 24
   rule-sets of both arms. Eliciting rationale and confidence from every proposer
   does not move blind accuracy (0.208, 0.216, 0.227 across the three elicitation
   formats in A2), so what is elicited is constant and the gene controls only what
   the board shows. This removes the largest noise component from every
   comparison and makes pure sampling free to evaluate.
2. **Three times the evaluations.** Every rule-set meets all 12 tasks twice per
   generation (24 evaluations, not 8), at about half the calls per evaluation.
3. **Fitness memory.** Ranking uses pooled accuracy over every evaluation the
   genotype has had in its arm, distinct genotypes first. Elites are re-measured
   each generation, so a lucky score cannot hold an elite slot. The constructor
   still sees genomes and ranks only.
4. **No token penalty.** Calls are equal by construction; tokens are reported.

Both arms of a seed run in one process, in lockstep, on the same pools. The
constructor is the TASK-069/071 algorithm unchanged (4 elites, uniform crossover,
mutation 0.6); the control draws parents and elites at random.

## 4. Pilot predictions, fixed now

- **P1.** Selection minus control, averaged over generations 5 to 7, is at least
  +0.06 in both seeds. Generation 0 (identical populations, shared pools) is the
  noise floor.
- **P2 (positive control).** `read_scope = all` rises in the selection arm beyond
  the neutral distribution. **P3 (negative control).** The marker `adopt_policy`
  does not.
- **P4.** On 120 fresh shared pools, each seed's selection champion beats pure
  sampling by at least 5 points. Champion against hand-written 5+5 is reported
  without a threshold; the hand-written rule may already be near the optimum.
- Champion rule: highest pooled accuracy among genotypes with at least 48
  evaluations in the arm.

## 5. Cost and guards

Two seeds (71001, 72001), 8 generations, about 21,000 calls per seed: about $150
per seed, plus about $40 for confirmation. Reconciliation every generation;
transport failures retried once and flagged; a generation with more than 10
percent failed calls stops the run; `--resume` continues from the last complete
generation and reproduces an uninterrupted run exactly in fake mode. 29 offline
tests pass.

Analysis scripts used for section 2 are in `docs/a2_replicates_data/`.

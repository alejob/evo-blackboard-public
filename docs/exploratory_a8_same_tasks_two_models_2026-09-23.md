# A8: same tasks, two models (design for review; nothing run, nothing spent)

Exploratory series, Kevin's worktree. Written 2026-09-23 for Fable's review before anything goes to Alejandro. Kevin chose design B: run the A6 machinery on the same tasks under DeepSeek V4.1 Flash, where the board pays heavily, and under Luna, where it barely pays, and test whether selection acts where the payoff map says it should, across models. Offline work only; all numbers below come from existing data and simulation (`scripts/a8/`).

## 1. The reward map on the A8 cell

The cell is the ten A5 recognition-sweep tasks where DeepSeek's 5+5 board, deliberators deciding, beats voting by at least .35 (content-averaged, 20 pools each; `scripts/a8/split_a8_hill.json`, map in `runs/probes/a8_reward_map.json`, built by `scripts/a8/reward_map_a8.py`, which re-aggregates the saved grids exactly under both vote rules).

| Task | DeepSeek solo | DeepSeek voting | DeepSeek 5+5 board | Luna solo | Luna voting | Luna 5+5 board |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 195ba7dc | .01 | .00 | +1.00 | .86 | 1.00 | .00 |
| 4e469f39 | .07 | .00 | +1.00 | .54 | .80 | +.08 |
| 3391f8c0 | .10 | .05 | +.95 | .26 | .40 | +.40 |
| 40f6cd08 | .10 | .05 | +.88 | .10 | .10 | +.30 |
| 0a1d4ef5 | .15 | .05 | +.70 | .95 | 1.00 | .00 |
| 0bb8deee | .13 | .20 | +.65 | .62 | .85 | +.15 |
| 0c9aba6e | .45 | .40 | +.60 | .75 | 1.00 | .00 |
| 4e45f183 | .22 | .20 | +.50 | (no Luna data) | | |
| 103eff5b | .46 | .60 | +.40 | .47 | .95 | +.03 |
| 20981f0e | .55 | .60 | +.40 | .52 | 1.00 | -.15 |

Mean board premium: DeepSeek +.71, Luna +.05. Five of the ten tasks sit at or near Luna's voting ceiling, so part of Luna's flatness here is that there is no room; the design treats that as part of Luna's payoff map, and the write-up must say so.

**Which structure pays for DeepSeek.** Relative to the 5+5 board with deliberators deciding: 8 proposers and 2 deliberators, deliberators deciding, .95; the same with everyone voting, .29; 5+5 with everyone voting, .80. So the gene that matters for DeepSeek is who decides (the deliberators, when proposers outnumber them), not how many deliberators there are. For Luna on these tasks no gene matters much.

## 2. A red flag that must be resolved first

On these ten tasks, in the 94 A5 pools where **none** of the five posted proposals was correct, DeepSeek's board still reached the right answer 79 percent of the time (97 percent when at least one was correct). A board cannot relay a correct answer that is not on it. So much of DeepSeek's premium may not be communication at all. Two candidate explanations, both artifacts of our protocol:
- **Answer format.** Proposers are asked for a grid plus reasons plus confidence; deliberators are asked for a grid only. If that format costs DeepSeek accuracy, its "solo" rate is understated and its "board premium" overstated.
- **Prompting.** The deliberator prompt differs from the proposer prompt; seeing any attempts, even wrong ones, may simply prompt better reasoning.

Either would also change the reading of the published DeepSeek curve (the +40 hump) and the cooperation-demand framing. Stage 1 measures both directly before any evolution money is spent.

## 3. Speed: pin one provider

OpenRouter serves DeepSeek V4.1 Flash through 26 providers and by default routes toward the cheapest, including 4-bit quantizations and one provider that does not support structured outputs. Every DeepSeek call we have made went through that mix, which likely explains the slow calls (about 2.6 hours per 1,000 calls at concurrency 12 in A5), the 3 to 16 percent failed calls, and the parse errors, and means our DeepSeek measurements mixed model versions. The runner and the probes now accept `--provider-json` (default off, existing conditions unchanged; tested). Plan: pin DeepInfra's 8-bit endpoint (cheapest 8-bit provider supporting structured outputs and seeds) with fallbacks disabled; if it fails stage 1's thresholds, try CoreWeave, then Parasail. Pinning also freezes the serving condition, as the repo's rules require.

## 4. Stage 1: calibration (about $10 to $12, a few hours)

`scripts/a8/calibrate_a8.py`, both models, the ten A8 tasks, 4 shared pools each (DeepSeek pinned; Luna as in A6). Arms, deliberators deciding unless noted: pure voting (10); 5+5 read all; 5+5 read two; 5+5 verify-first; 8+2 (also re-scored with everyone voting); **no-peer** (5 deliberators given the board prompt with no proposals); **grid-only blind** (5 solvers asked for a grid only). Per-call latency and failures are recorded. Fake-mode run passes.

Decision rules, fixed now:
1. **If DeepSeek's no-peer or grid-only arm comes within .15 of its 5+5 board, stop.** The premium is mostly prompting or format, and an evolution run would select prompts, not communication. Report that, correct the curve's interpretation, and redesign.
2. Otherwise, re-estimate DeepSeek's read-scope and verify effects from the probe, rerun the simulation, and register the stage-2 thresholds before launch.
3. Provider accepted if failed calls after retry stay under 5 percent and median call time is at most half of A5's; otherwise try the next provider.

## 5. Stage 2: evolution (after stage 1 passes)

The A6 machinery unchanged: default start, population 12, 6 generations, the ten A8 tasks with one pool each, repo constructor and ranking. Seeds 99001, 99002, 99003 under both models (same seed gives the same generation 0 and control sequence, so each model pair is matched). DeepSeek pinned to the accepted provider; Luna as before. Six runs.

**Primary endpoint.** For each seed, C_Gd = (selection minus control accuracy **among deliberating members**, averaged over generations 1 to 5) under DeepSeek, minus the same under Luna.

Why among deliberating members: the ranking rule ranks one copy of each distinct genotype first, and all pure voters count as one genotype, so selection removes pure voting regardless of reward. On DeepSeek, where voting is terrible, that alone would raise the whole-population gap. Simulated with a reward-blind selection arm on the real DeepSeek landscape, the whole-population contrast averages +.040, and it passes a flat-landscape test 39 percent of the time at two seeds. Among deliberating members the same reward-blind artifact averages -.007.

**Test.** All three seeds positive, and the mean at or above the 95th percentile of the reward-blind null (currently +.072 at three seeds; to be recomputed after stage 1).

**Simulated power (current surrogate).**

| Condition | Power |
| --- | ---: |
| Measured DeepSeek hill, Luna-proportional read and verify penalties | .95 |
| Half the hill | .47 |
| No read or verify penalties | .32 |

The spread is the reason for stage 1: the power depends on DeepSeek gene effects we have not measured.

**Secondary endpoints, reported without thresholds.**
- The whole-population contrast against the reward-blind null.
- The share of deliberators-decide genotypes among deliberating members with at least five proposers, DeepSeek minus Luna.

**What would falsify it.** C_Gd at or below zero in any seed.

## 6. Cost and time

- **Stage 1:** about $10 to $12.
- **Stage 2:** about 7,000 calls per run.
  - DeepSeek at DeepInfra prices (mean 5.8k prompt and 9.0k completion tokens per call): about $33 per run.
  - Luna: about $26 per run.
  - Total about $180.
- **Wall clock:** at the A5 pace a DeepSeek run takes about 18 hours; stage 1 tells us the pinned provider's pace. Luna runs take about 4 hours.

## 7. Caveats

- The cell was chosen on DeepSeek's measured premium: the claim is that selection acts on a known hill, not that it finds unknown ones.
- The DeepSeek map was measured under the mixed-provider routing; stage 1 re-measures it pinned.
- The reward-blind null is simulated, not observed.
- Luna's flatness here is partly ceiling.
- If the red flag in section 2 holds, A8 as written should not run.

## 8. Stage 1 result (DeepSeek, 2026-09-23; `runs/probes/a8_stage1_dsv41_coreweave/`, $9.06)

Provider race first (`runs/probes/a8_provider_race.json`, 12 identical calls each, fallbacks off): CoreWeave 8-bit median 15 s, Parasail 43 s, DeepInfra 58 s, no failures, 36 of 36 correct. Stage 1 then ran on CoreWeave at concurrency 24: 1,480 calls in about 2 h 15 m; 14.9 percent failed after one retry, all with finish_reason "length": the reasoning used up the 32,768-token output budget and left no answer (12 percent of proposer calls, 16 to 19 percent of deliberator calls, whose prompts are longer). This is a budget limit, not the provider or concurrency; any further DeepSeek work should raise --max-tokens (CoreWeave allows far more) and treat these as a known failure mode.

**On a pinned 8-bit provider there is no hill.** One DeepSeek solves these ten tasks alone in 94 percent of successful calls (82 percent counting failures), and ten-way voting is correct in 40 of 40 pools. Every board arm is at or below voting (5+5 .975, 8+2 .85, read-two .875, verify .875; among successful calls every arm is .93 to .98). The no-peer and grid-only controls are within .10 of the board, so the registered stop rule fires; but the more basic finding is that the premium the A5 map showed (+.71) came from the provider mix, not from the board:

| Task | Solo, mixed routing (A5) | Voting, mixed | Solo, pinned | Voting, pinned |
| --- | ---: | ---: | ---: | ---: |
| 195ba7dc | .01 | .00 | 1.00 | 1.00 |
| 4e469f39 | .07 | .00 | .97 | 1.00 |
| 3391f8c0 | .10 | .05 | .68 | 1.00 |
| 40f6cd08 | .10 | .05 | .33 | 1.00 |
| 0a1d4ef5 | .15 | .05 | 1.00 | 1.00 |
| 0bb8deee | .13 | .20 | 1.00 | 1.00 |
| 0c9aba6e | .45 | .40 | .97 | 1.00 |
| 4e45f183 | .22 | .20 | .53 | 1.00 |
| 103eff5b | .46 | .60 | .97 | 1.00 |
| 20981f0e | .55 | .60 | .78 | 1.00 |

**Consequences.** A8 stage 2 should not run as designed. Every DeepSeek measurement made through OpenRouter's default routing (the 2026-09-20 DeepSeek curve, the DeepSeek structure probe, the A5 DeepSeek chunks) mixed providers of very different quality and should not be cited until re-measured on a pinned provider; the Luna measurements are unaffected. The mechanism by which the mix produced a board premium is not yet identified (calls did not record the serving provider).

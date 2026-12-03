# A34: do institutions pay more where the agents' answers differ more? A within-model test on the live boards (registered 2026-10-11, before the analysis was run on the data; the commit time is the registration time)

Exploratory. No model call and no cost: it reads boards already run. Kevin's word, 2026-10-11: "Do 1". It changes no earlier result.

## The question

After A33, Kevin's proposal: DeepSeek was uninteresting because its agents did not differ enough from one another; if Haiku is less varied than Luna, that would explain why the advocate did not pay on Haiku; and variation among the agents may be part of what evolution needs.

A scratch look at the banked answers (not registered; `analysis_scratch/diversity_three_models_20261011.py` in the paper worktree) agrees on the fact. On the same tasks the chance that two wrong answers are the same answer is 11% for Luna, 22% for Haiku and, on the tasks it shares, 54% for DeepSeek.

That comparison has three models, so three data points. This analysis asks the same question inside each model, where there are thousands of boards: **on boards of the same task, does an institution pay more when the answers on the board differ more?**

## Why this can be read as cause and not just correlation

In the live three-role runs (A28 on GPT-6 Luna, A33 on Claude Haiku 5.5) every board is a random draw of ten of the model's banked answers on a task; the first five are posted. So two boards of the same task differ in how varied their answers are **by chance alone**. Comparing boards within a task holds the task, its difficulty and the model fixed.

## Data

- Every board record of A28 (`docs/a28_data/evolve/evals.jsonl`) and A33 (`docs/a33_data/evolve/evals.jsonl`): 20,736 boards each, Trap and Easy tasks, with the outcome of voting among the ten (always), of the plain board and of the triggered advocate board (where the run needed them).
- Which institutions ran on a board depended on what the population held in that generation, not on the board, except that the advocate board runs only where 3 or more posted answers agree. Each institution's answer on a board comes from its own seeded calls, so a board's outcome does not depend on whether it was needed.
- `scripts/a34/features.py` rebuilds each board's ten answers from the bank by the ids the run recorded and checks the rebuilt board against the run (which posted answers were right, the consensus flag, whether the leading answer was right, voting's outcome). A board that does not match stops the script. Output: `docs/a34_data/board_features_{luna,haiku}.jsonl`.

## Measures

- **Variety:** the number of different answers among the five posted, 1 to 5. It does not use which answers are right.
- **Board payoff:** plain board minus voting, on boards where the plain board ran.
- **Advocate payoff:** advocate board minus plain board, on boards where 3 or more posted answers agree and both ran. There variety is 1 to 3.

## Primaries (`scripts/a34/analyze_a34.py`), for each model separately

The pooled within-task slope of the payoff on variety (task differences removed), with a task-clustered bootstrap interval (10,000 draws, seed 20261011), over both environments together.

- **H1:** the board's payoff rises with variety. Supported in a model if the 95% interval of the slope is above 0.
- **H2:** the advocate's payoff rises with variety. Supported in a model if the 95% interval of the slope is above 0.

Four slopes. No correction for four tests; the intervals are reported as they are.

## Secondary (descriptive)

- The same slopes by environment.
- The two sides of each difference (voting, plain board and advocate board each against variety), so one can see which side moves.
- H1 with variety counted among all ten answers.
- **Does variety pay only by bringing the right answer onto the board?** The slopes separately for boards with and without the right answer among the five posted.
- The payoffs at each level of variety, by environment.
- **Does variety account for the gap between the models?** On Trap, each model's payoff recomputed at the other model's mix of variety levels. The two models' Trap tasks are not the same tasks, so this is a rough guide.

## What had already been seen when this was registered

- All of A28's and A33's registered results.
- From 11 October, on these same boards: the advocate's payoff on Trap consensus boards with a wrong leading answer, split by whether the right answer was among the five posted (Haiku 0.0 and +0.5 points; Luna +22.0 and +3.5); what the advocates named on those boards; and the advocate's net payoff by task.
- The scratch variety figures for the three models, from the banked answers.

**So H2 is partly foreshadowed.** A wrong-leader board with the right answer posted has at least two different answers, so the split above is close kin to H2 on Trap. What is new for H2 is the measure that does not use correctness, the within-task comparison, and the Easy and right-leader boards.

**Nothing about H1 had been seen:** no outcome of the plain board or of voting had been tabulated against any feature of a board's make-up.

## Predictions, recorded before the run

1. H1 is supported on Luna.
2. H1 is supported on Haiku, with a smaller slope than Luna's.
3. H2 is supported on Luna.
4. H2 is not supported on Haiku (the interval includes 0).
5. Among boards without the right answer posted, the board's payoff does not rise with variety in either model: variety pays by bringing the right answer within reach.
6. On Trap, Haiku's advocate payoff recomputed at Luna's mix of variety stays below 2 points: more variety alone would not have made Haiku's advocate pay.

## What each outcome would mean

- **H1 supported in both models:** variety among the agents is a cause of the board's payoff inside a model, which is what the comparison across models needs if it is to be more than three points on a line.
- **H2 supported on Luna only:** variety is necessary for the advocate but not sufficient; the model must also be able to use a dissent.
- **Neither supported:** the between-model pattern would have to be explained some other way, and the write-up would say so.

## Limits, stated now

- Two models, each with its own Trap and Easy tasks. Hill and Hard tasks are not in these runs.
- Variety here is variety among one model's own answers. It says nothing about mixing models.
- A within-task comparison answers "does a more varied board pay more on this task"; it does not by itself say how much of the difference between two models is due to variety. The reweighting is the only step toward that, and it is rough.

## Checks

`tests/test_a34_variety.py`, on made-up data: the slope ignores differences between tasks and recovers one planted within tasks; the reweighting; the analysis finds a planted advocate slope in one model and none in the other; a board is rebuilt from its ids and a mismatch stops the script.

---

# Results (2026-10-11; registered 01:18:16 EDT, commit `bad8164`; run immediately after)

**The rebuild.** All 41,472 boards (20,736 a model; 62 tasks for Luna, 96 for Haiku) were rebuilt from the banked answers and matched the runs' records on every check. Data: `docs/a34_data/` (`board_features_luna.jsonl`, `board_features_haiku.jsonl`, `analysis.json`, `posthoc_reach.json`).

## Primaries: the within-task slope of the payoff on variety (points per additional different answer among the five posted)

| | Luna | Haiku |
| --- | --- | --- |
| **H1**, board minus voting | −0.3 [−2.0, +1.6]: **not supported** (17,621 boards) | +1.1 [+0.3, +2.1]: **supported** (17,298 boards) |
| **H2**, advocate board minus plain board | +0.4 [−1.1, +2.0]: **not supported** (8,943 boards) | −0.8 [−1.5, −0.1]: **not supported**; the slope is below 0 (8,813 boards) |

**One of the four is supported, and it is small.** Inside a model, a board with more different answers on it does not, in general, pay more.

## Predictions

1. *H1 is supported on Luna.* **Not held.**
2. *H1 is supported on Haiku, with a smaller slope than Luna's.* Supported, yes; smaller than Luna's, no (Luna's is zero).
3. *H2 is supported on Luna.* **Not held.**
4. *H2 is not supported on Haiku.* Held.
5. *Among boards without the right answer posted, the board's payoff does not rise with variety in either model.* Held on Luna (+0.3 [−0.8, +2.3]); not on Haiku (+0.5 [+0.1, +1.0], small).
6. *On Trap, Haiku's advocate payoff recomputed at Luna's mix of variety stays below 2 points.* Held (+0.6 [−1.0, +2.6]).

Three of my six predictions were wrong or half wrong, all in the direction of expecting variety to matter more than it does.

## Secondary

- **By environment.** H1: Luna Trap −1.3 [−4.3, +1.9], Easy +1.0 [+0.3, +1.7]; Haiku Trap +1.7 [+0.6, +3.1], Easy +0.2 [−1.0, +1.2]. H2: Luna Trap +0.7 [−2.2, +3.6], Easy +0.1 [−0.2, +0.4]; Haiku Trap −1.0 [−2.1, −0.1], Easy −0.5 [−1.4, +0.3].
- **The two models' Trap boards are equally varied.** The mean number of different answers among the five posted is 2.76 on Luna's Trap boards and 2.77 on Haiku's (2.27 and 2.22 on consensus boards). Recomputing each model's Trap payoff at the other's mix of variety changes nothing: Haiku's board payoff +6.9 [+2.8, +11.8] against +6.6 as run, its advocate payoff +0.6 against +0.5; Luna's +15.7 and +10.0 against +16.4 and +10.4. **Variety counted this way explains none of the gap between the models on these boards.**
- **Payoff at each level of variety, Trap** (tasks pooled, so not a within-task comparison):

  | Different answers posted | Luna: board minus voting | Haiku: board minus voting | Luna: advocate minus board | Haiku: advocate minus board |
  | --- | --- | --- | --- | --- |
  | 1 | +9.8 [+0.8, +27.2] | +1.1 [0.0, +2.8] | +7.5 [+1.6, +14.3] | +0.3 [−1.5, +2.5] |
  | 2 | +21.3 [+9.0, +34.2] | +6.9 [+2.9, +11.3] | +13.8 [+4.7, +21.8] | +0.7 [−0.7, +2.5] |
  | 3 | +16.9 [+3.6, +33.0] | +8.1 [+3.0, +14.3] | +6.2 [+0.8, +12.6] | +0.4 [−2.0, +3.2] |
  | 4 | +10.7 [−1.4, +27.6] | +6.7 [+1.6, +13.7] | | |
  | 5 | +3.7 [−7.5, +18.9] | +6.0 [+0.8, +13.7] | | |

  On Luna the payoff peaks at two different answers and falls as the board scatters. On Haiku a unanimous board pays nothing and any disagreement pays about the same.
- **The two sides.** Neither voting nor the plain board moves clearly with variety in either model (all four intervals include 0 or touch it); on Haiku's consensus boards the plain board rises with variety (+1.3 [+0.3, +2.5]) and the advocate board does not (+0.5 [−0.3, +1.5]), which is why H2's slope is negative there.
- **Variety among all ten answers** (H1): Luna −0.5 [−1.5, +0.5]; Haiku +0.4 [−0.2, +0.9].

## After the registered results (descriptive, not registered): what does pay

Trap boards on which voting among the ten is wrong (`docs/a34_data/posthoc_reach.json`):

| | Luna | Haiku |
| --- | --- | --- |
| Share with the right answer among the five posted | 36.6% | 12.8% |
| Plain board right when it is posted | 54.5% [38.0, 69.7] | 52.7% [33.3, 71.5] |
| Plain board right when it is not posted | 7.3% [0.6, 22.2] | 1.5% [0.6, 2.7] |
| Plain board right on five identical wrong answers | 10.5% [1.0, 29.0] (545 boards) | 1.1% [0.0, 2.9] (927 boards) |

- **When the right answer is on the board, the two models' boards pick it up equally often, about half the time.**
- **Luna has it on the board three times as often**, and Luna's deliberators sometimes produce it themselves when nobody posted it. Those two differences reproduce the gap in the board's payoff (about +16 against +7 points).

## Reading

- **Variety as a head-count of different answers is not what pays.** Inside Luna it has no effect on either institution; inside Haiku it has a small effect on the board that amounts to "a unanimous board pays nothing"; and the two models' Trap boards are equally varied by this count while their payoffs differ by a factor of two and a half (board) and twenty (advocate).
- **What pays, for the board, is a narrower kind of variety: someone on the board holding the right answer when the majority is wrong.** Different wrong answers are noise. This is the part of Kevin's proposal that survives: Haiku's trap tasks are ones where its errors are complete, so the right answer is rarely in the room.
- **For the advocate, neither kind of variety explains Haiku.** A33 showed that Haiku's advocate adds nothing even with the right answer on the board. That difference is in how the model uses a dissent, not in what is on the board.
- **Where Haiku's lower variety does show** is in the number of tasks on which it herds at all (35 trap tasks against Luna's 13, and the scratch figures on the same 158 tasks), not in what a trap board looks like once you are on one.

## Limits

- The post hoc table is description, made after the registered results.
- The within-task slope answers a question about boards of the same task. It does not test whether a model that was more varied across the board would evolve institutions more readily; that needs either more models or variety supplied by design.
- Each model's Trap and Easy tasks are its own.

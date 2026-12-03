# A35: predicting from solo answers alone whether a group institution will pay ("reach"), checked by transfer between Luna and Haiku, for use on Gemma (registered 2026-10-11, before the check was run on the data; the commit time is the registration time)

Exploratory. No model call and no cost. Kevin's word, 2026-10-11: "let's do 1 and 3", where 3 was "a free prediction for Alejandro's Gemma runs, based on reach". It changes no earlier result.

## Why

Alejandro is running Gemma 4 31B on his Cerberos cluster. A prediction is worth most if it is written down before Gemma's institutions are run. A33 and A34 suggest what such a prediction should rest on. Two parts, stated in A34's post hoc section:
- **Reach:** how often the right answer is on the board when the majority is wrong.
- **Pick-up:** how often the deliberators act on it.

Reach comes from a model's solo answers alone. So the predictor here takes a model's answers, measures their composition, and combines that with pick-up rates measured on other models.

**No Gemma answers have reached this program yet.** The last message from Alejandro is from 9 October; the repository holds only A16's screen, 4 attempts on 40 tasks, which is too few to draw five-answer boards from. So this document does three things:
1. It fixes the predictor.
2. It checks the predictor now on the two models where the outcome is known, each predicted with the other's pick-up rates.
3. It fixes the procedure for Gemma, to be run when Gemma's answers arrive and before any of Gemma's board or advocate results are read.

## The predictor (`scripts/a35/reach_predictor.py`)

**Composition of a task**, from answers only: on random ten-answer boards with the first five posted, measure
- pV, the chance voting among the ten is right;
- pPost, the chance voting is wrong and the right answer is among the five posted;
- pNone, the chance voting is wrong and the right answer is not posted.

**A model's board constants**, pooled over its tasks:
- k_keep, the plain board's accuracy when voting is right;
- k_post, its accuracy when voting is wrong and the right answer is posted;
- k_none, its accuracy when voting is wrong and the right answer is not posted.

**Predicted board premium on a task** = pV × k_keep + pPost × k_post + pNone × k_none − pV.

**The advocate.** On boards where 3 or more posted answers agree, the cells are: lead right; lead wrong with the right answer posted; lead wrong without it.
- The predicted advocate gain is the sum over cells of P(cell) × (advocate rate − plain rate).
- The ceiling is the share of boards with a wrong lead and the right answer posted, times (1 − the plain board's rate there).

## The check, on Luna (A28) and Haiku (A33)

**Data.** The per-board files of A34, `docs/a34_data/board_features_{luna,haiku}.jsonl`: every live board of both three-role runs, Trap and Easy tasks. Composition is taken from the answers on each task's boards; the constants from the institution outcomes.

**Measures.** For each direction (Luna's constants on Haiku's composition, and Haiku's on Luna's), per environment:
- predicted against measured board premium, weighted by boards;
- across tasks with 30 or more plain-board boards, the Spearman correlation and the mean absolute error between predicted and measured per-task premiums.

The same with each model's own constants is reported as a sanity check. Advocate gains are reported the same way, descriptively.

**The bar for calling the board predictor useful**, fixed now:
- environment-level error within 5 points in both directions on Trap, and within 3 points on Easy;
- a per-task Spearman of at least 0.5 on Trap in both directions.

**What had already been seen when this was registered.** From A34's post hoc section, on Trap boards where voting is wrong:
- the right answer posted: Luna 36.6%, Haiku 12.8%;
- plain board right when posted: 54.5% and 52.7%;
- when not posted: 7.3% and 1.5%.

So the Trap constants k_post and k_none are known in aggregate. Not yet seen: the predictions they give per task and per environment in the other model, k_keep, Easy, and the advocate's cell rates under this decomposition.

**Predictions, recorded before the check.**
1. Trap, Haiku's constants on Luna: within 5 points.
2. Trap, Luna's constants on Haiku: the prediction is too high, by about 3 to 6 points. Luna's boards sometimes produce a right answer nobody posted (7.3% against 1.5%), and Haiku's trap boards mostly lack the right answer. This may miss the 5-point bar.
3. Easy: within 3 points in both directions.
4. Per-task Spearman on Trap of at least 0.5 in both directions.
5. The advocate does not transfer. Luna's rates predict a clear advocate gain on Haiku's Trap boards; Haiku's predict about zero on Luna's.

**What each outcome would mean.**
- **If the bar is met:** composition, from answers alone, carries most of what decides the board's payoff across the two models, and a prediction for Gemma from its answers is worth writing down.
- **If it is not met:** the prediction for Gemma will be reported as a range under the two models' constants, with that caveat.
- **The advocate's payoff** is not expected to be predictable from answers. For Gemma, it is reported as a ceiling and as two scenarios: Luna-like deciders and Haiku-like deciders.

## The procedure for Gemma, fixed now

**Input needed from Alejandro.** Gemma 4 31B's solo answers in the program's proposer format on the 158 tasks, or any subset, with each answer's grid, so identical answers can be grouped, and whether it is exact. The proposal phase of a 10-agent curve gives 30 answers per task, which is enough. Answers from solo calibration runs serve too.

**On receipt, before any of Gemma's board, advocate or evolution results are read:**
1. Build Gemma's bank and composition with `composition_from_bank` (3,000 draws per task, seed 20261011).
2. Classify Gemma's tasks by A25's and A28's rules (Trap: P(wrong 3-of-5 consensus) ≥ .30; Easy: solo above .5; Hill: .05 to .5; Hard: below .05).
3. Compute, per environment: the predicted board premium under Luna's and under Haiku's constants; the advocate ceiling; and the advocate gain under each model's rates.
4. Commit the prediction, with its time, before reading Gemma's institution results. Then compare once they are in.

## Limits, stated now

- Two models, each with its own Trap and Easy tasks; Hill and Hard tasks are not in these runs.
- The constants are pooled over tasks. A model whose pick-up differs by task type will be predicted less well.
- A16's Gemma screen (4 attempts on 40 tasks) is not used: too few answers per task.
- This predicts a premium from a model's answers. It does not say why a model's deliberators pick up a posted right answer at the rate they do.

## Checks

`tests/test_a35_reach_predictor.py`, on made-up data:
- the constants recover planted rates;
- with a model's own constants, the prediction matches the measured premium per task;
- transfer detects a model with a different pick-up;
- composition from a bank behaves at the extremes;
- the plurality rule breaks ties to the earliest answer, and unreadable answers abstain.

## Results (added 2026-10-11 after the check was run; nothing above was changed)

Command: `scripts/a35/reach_predictor.py validate`. Output: `docs/a35_data/validation.json`.

**The constants, pooled over Trap and Easy:**

| | k_keep | k_post | k_none | Advocate vs plain, lead wrong, right answer posted |
| --- | --- | --- | --- | --- |
| Luna | .955 | .557 | .075 | .740 vs .526 |
| Haiku | .975 | .574 | .015 | .574 vs .583 |

**Board premium, predicted against measured, in points:**

| Constants | Applied to | Trap: predicted / measured / error | Trap per-task Spearman | Easy: predicted / measured / error |
| --- | --- | --- | --- | --- |
| Luna's | Haiku | +12.4 / +6.6 / **+5.8** | .714 | −3.3 / +0.2 / **−3.5** |
| Haiku's | Luna | +18.1 / +16.4 / +1.7 | .762 | −1.9 / +0.4 / −2.3 |
| own (check) | Luna | +20.4 / +16.4 / +4.0 | .745 | −3.9 / +0.4 / −4.2 |
| own (check) | Haiku | +7.8 / +6.6 / +1.2 | .719 | −1.3 / +0.2 / −1.5 |

**The registered bar is not met.**
- Luna's constants on Haiku miss the 5-point bar on Trap (+5.8) and the 3-point bar on Easy (−3.5).
- The other direction meets both.
- The per-task Spearman on Trap meets 0.5 in both directions (.714 and .762).

**The predictions:**
1. Trap, Haiku's constants on Luna within 5 points: **held** (+1.7).
2. Luna's constants too high on Haiku by about 3 to 6 points: **held**, at the top of the range (+5.8).
3. Easy within 3 points both ways: **not held** (−3.5 one way).
4. Trap per-task Spearman of at least 0.5 both ways: **held**.
5. The advocate does not transfer: **held**. Luna's rates predict +3.7 on Haiku's Trap boards, against +0.5 measured. Haiku's rates predict −0.1 on Luna's, against +10.4 measured.

**Post hoc, chosen after seeing the table above** (`docs/a35_data/posthoc_constants_by_environment.json`). Even a model's own pooled constants miss its environment-level premium by up to 4 points. The reason: what a board does when voting is already right differs by environment. On Trap tasks Luna's board keeps a right vote 73% of the time and Haiku's 87%; on Easy tasks both about 98% to 99%.

With constants computed separately for Trap and Easy, the environment-level errors fall to:
- +4.0 (Luna's on Haiku) and −1.6 (Haiku's on Luna) on Trap;
- +1.0 and −1.1 on Easy.

That is within the registered tolerances. But the Trap per-task Spearman in the Luna-to-Haiku direction drops to .41. The environments can be assigned from answers alone, so this version is usable for Gemma. It is reported here as post hoc and does not replace the registered outcome.

**Reading.**
- From answers alone, the predictor ranks tasks by how much the board will pay fairly well across the two models.
- At the environment level it brackets the truth within about 4 to 6 points, depending on which model's constants are used. The bracket is tighter with constants per environment.
- The advocate cannot be predicted from answers. Whether the deciders act on a dissent is a property of the model, not of its answers.

**So the Gemma prediction will be reported:**
- as a range for the board's premium, under Luna's and Haiku's constants, per environment and with constants per environment;
- with the ranking of Gemma's tasks;
- for the advocate, as a ceiling plus the two scenarios.

It is still waiting on Gemma's answers.

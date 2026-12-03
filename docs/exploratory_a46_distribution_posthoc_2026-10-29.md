# A46 post hoc: is the group steadier than one continuing judge, task by task? (registered 2026-10-29, 16:00 Chile time, after an unregistered descriptive look and before any interval)

**POST HOC.** Exploratory, free (no calls; data already on disk), on A46's rows. It changes nothing in A46's registered results (`docs/exploratory_a46_one_context_at_group_budget_2026-10-29.md`). Kevin asked whether A43's group and A46's one continuing judge differ in the **distribution** of their performance, not only in average accuracy, which is all A46's registered test compared.

## What was seen first (unregistered, descriptive, no intervals)

Before this registration the referee looked at the rows descriptively. The measures and readings below were written after that look, so this is a post hoc analysis, and it is reported as one.

- **Boards split often** (both right / group only / conversation only / neither): Luna natural 409 / 71 / 62 / 98; Haiku natural 253 / 77 / 48 / 90.
- **The group looked steadier.** Tasks solved on every board, group against conversation: Luna natural 23 against 16, Haiku 15 against 9, Luna planted 39 against 35. Mean within-task p(1 − p): Luna natural 0.093 against 0.125, Haiku 0.096 against 0.113, Luna planted 0.062 against 0.097. Tasks never solved: Luna natural 3 against 1, Luna planted 7 against 1, Haiku 1 against 2.

## Why (the theory behind the measure)

The Condorcet jury theorem says that a majority vote pushes each task's success probability toward 0 or 1: toward 1 where a single judge succeeds more often than not, and toward 0 where it fails more often. A voting group should therefore be all-or-nothing by task, with more of its success variance lying **between** tasks than **within** them. One agent continuing its own reasoning has no such mechanism. (The judges are not independent: they share the model and see the same posted answers, which weakens the push but does not reverse it.)

A caution: raw within-task variance p(1 − p) is tied mechanically to mean accuracy (it is smaller near 0 and 1). So the primary measure normalizes it by the arm's total success variance.

## Arms

- **G**, the group: A43's deep board, five deep judges whose majority picks the answer (`deep_board_correct`).
- **C**, the conversation: A46's one-context judge, its final answer (`final_correct`). The one Luna natural board with no answered turn counts as wrong, as registered in A46.
- **L**, a third arm: A41's single long call (`long_correct`), to see whether steadiness is a group property or simply what any single agent lacks.
- **T1**, the conversation's turn 1 (`turn1_correct`): used only as a reference pair in the complementarity measures.

## Measures

For an arm, let p_t be its accuracy on task t. Every task is weighted equally; each set has the same number of boards on every task (Luna natural 10, Luna planted 3, Haiku natural 12), so task-weighted and board-weighted means are the same here.

1. **Primary: concentration.** With p̄ = mean_t p_t,

   concentration = 1 − mean_t[p_t(1 − p_t)] / [p̄(1 − p̄)],

   which equals Var_t(p_t) / [p̄(1 − p̄)]: the share of the arm's success variance that lies between tasks rather than within them. It runs from 0 (the same rate on every task) to 1 (every task all-or-nothing). If p̄ is 0 or 1, concentration is set to 1 (every task is then all-or-nothing); the number of resamples where this happens is reported.
   - **Statistic:** concentration(G) − concentration(C), in concentration units, with a task-clustered bootstrap 95% interval.
   - **Primary sets:** Luna natural (640 boards, 64 tasks) and Haiku natural (468 boards, 39 tasks). **Luna planted** (192 boards, 64 tasks, only 3 boards per task) is secondary.
   - **Finite-board floor:** with n boards per task, sampling noise alone gives an arm with the same true rate on every task a concentration of about 1/n (0.10 on Luna natural, 0.08 on Haiku, 0.33 on Luna planted). G and C are measured on the same boards, so the floor is about the same for both and largely cancels in the difference. As a **descriptive sensitivity** (no reading attaches), each arm's concentration is also reported with every p_t(1 − p_t) multiplied by n/(n − 1), which removes the floor (this version can fall below 0).
2. **Secondary reliability measures**, each as G − C with an interval: the share of tasks solved on every board (percentage points); the share of tasks never solved (percentage points); the mean within-task p(1 − p) (in p(1 − p) units).
3. **Context:** the same three plus concentration for **G − L** and **C − L**, with intervals (descriptive, except for the prediction below).
4. **Complementarity (descriptive):** for the pair (G, C), the discordant boards (G only right, C only right), the "either right" rate, and the oracle gain = P(either right) − max(P(G), P(C)), with intervals; for reference, the same for (G, L) and for (T1, C). **The oracle gain is not an implementable method** (it needs to know which answer is right) **and is at least 0 by construction**, so it gets no win or lose reading; it says only how much the two arms' successes fall on different boards.

Each arm's accuracy and concentration levels (G, C, L) are reported with intervals beside the differences.

## Bootstrap

The resampling scheme of A40's `clustered` (`scripts/a40/analyze_a40.py`): resample whole tasks with replacement from the sorted task list, `random.Random(20261026)`, 10,000 draws, interval from the sorted draws at positions int(0.025 × draws) and int(0.975 × draws) − 1. `clustered` takes only a per-row function, and concentration is a task-level statistic, so the script uses a small task bootstrap (`task_bootstrap`) with exactly the same resampling: draw for draw it picks the same tasks `clustered` would. Every statistic of a set is computed on the same resamples, so all differences are paired. As a check, the script recomputes A46's registered primary accuracy difference (G − C), which must reproduce +1.4 [−3.0, +5.8] (Luna natural), −5.7 [−13.5, +1.6] (Luna planted) and +6.2 [−1.9, +14.7] (Haiku natural).

## Readings, fixed before any interval was computed

On the primary statistic, concentration(G) − concentration(C), on Luna natural and Haiku natural:

- **Interval above 0 on both natural sets:** the group is steadier than one continuing agent at matched average accuracy. This is a distributional difference that A46's average test missed, as the jury theorem predicts.
- **Not distinguished (interval spans 0) on both, or below 0 on both:** no distributional advantage detected; the descriptive pattern does not survive.
- **Otherwise:** mixed, reported model by model.

Luna planted, the secondary reliability measures, the G − L and C − L comparisons (other than the prediction) and the complementarity measures are reported with intervals but do not change the reading.

## Prediction (from the jury theorem)

**concentration(G) > concentration(L)**: a vote of deep judges is more all-or-nothing by task than one deep call. It **holds** if the G − L concentration interval lies above 0 on both natural sets; if both point estimates are above 0 but an interval spans 0, it is reported as "direction as predicted, not distinguished"; otherwise it is not supported. The theorem makes no prediction for C against L.

## Procedure

- Script: `scripts/a46/distribution_posthoc.py` (`--runs runs/a46/luna runs/a46/haiku --out docs/a46_data/distribution_posthoc.json`). Unit tests on synthetic data only: `tests/test_a46_distribution.py` (an all-or-nothing arm gives concentration 1; the same rate on every task gives 0; the identity with the between-task variance share; the convention at p̄ of 0 or 1; the corrected version; the task bootstrap reproduces `clustered` draw for draw; the oracle gain; the readings).
- This registration, the script and the tests are committed **before** the script is run on the real rows. Before trusting the script's output, the descriptive counts above are recomputed independently from the rows and must match.

## Results (appended 2026-10-29, 16:02 Chile time, after commit 72e3ef8 registered everything above; nothing above was changed)

Data: `docs/a46_data/distribution_posthoc.json`. Two checks before trusting it:
- **Descriptive counts:** recomputed from the rows by separate code, every number in "What was seen first" matched (both right / group only / conversation only / neither, tasks solved on every board and on none, mean within-task p(1 − p), on all three sets).
- **Bootstrap:** the script's G − C accuracy difference reproduces A46's registered primary exactly, estimate and interval to four decimals, on all three sets (+1.4 [−3.0, +5.8], −5.7 [−13.5, +1.6], +6.2 [−1.9, +14.7]). No resample was degenerate (p̄ was never 0 or 1).

### Primary: concentration, the share of success variance lying between tasks (concentration units, 0 to 1)

| | Boards (tasks) | Accuracy G / C / L | Concentration G | Concentration C | Concentration L | **G − C** [95% interval] | Side |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Luna, natural | 640 (64) | 75.0 / 73.6 / 65.6% | 0.503 [0.372, 0.610] | 0.358 [0.247, 0.460] | 0.354 [0.254, 0.446] | **+0.146 [+0.051, +0.236]** | above 0 |
| Haiku, natural | 468 (39) | 70.5 / 64.3 / 58.1% | 0.539 [0.399, 0.655] | 0.506 [0.374, 0.619] | 0.366 [0.254, 0.474] | **+0.034 [−0.120, +0.181]** | spans 0 |
| Luna, planted (secondary) | 192 (64) | 75.0 / 80.7 / 65.6% | 0.667 [0.540, 0.780] | 0.375 [0.269, 0.487] | 0.492 [0.370, 0.604] | +0.292 [+0.148, +0.434] | above 0 |

**The reading that fired: mixed, reported model by model.**
- **Luna:** the group is steadier than one continuing judge at matched average accuracy (+0.146 [+0.051, +0.236], with average accuracy +1.4 [−3.0, +5.8]). On Luna this is a distributional difference A46's average test missed, in the direction the jury theorem predicts.
- **Haiku:** not distinguished (+0.034 [−0.120, +0.181]). The point estimate is small; the conversation is almost as concentrated as the group.
- Luna planted (secondary, 3 boards per task) agrees with Luna natural: +0.292 [+0.148, +0.434].

### The prediction: concentration(G) > concentration(L)

**Held.** G − L: Luna natural **+0.149 [+0.068, +0.224]**, Haiku natural **+0.173 [+0.083, +0.259]**, both above 0 (Luna planted +0.175 [+0.049, +0.305]). A vote of five deep judges is more all-or-nothing by task than one deep call, on both models.

**Context, C − L** (descriptive): Luna natural +0.003 [−0.095, +0.103]; Haiku natural **+0.139 [+0.008, +0.269]**; Luna planted −0.117 [−0.269, +0.033]. On Luna, continuing raised the average by 8.0 points over the long call (A46's secondary) but left success about as spread across boards as a single call's; the group's steadiness is something the conversation does not have. On Haiku, the conversation is already more concentrated than the long call and close to the group, so there steadiness is not simply what any single agent lacks.

**Sensitivity, corrected for the finite-board floor** (descriptive; each p_t(1 − p_t) times n/(n − 1)): G − C +0.162 [+0.057, +0.263] (Luna natural), +0.036 [−0.131, +0.198] (Haiku), +0.437 [+0.223, +0.651] (Luna planted); G − L +0.165 [+0.076, +0.248], +0.189 [+0.090, +0.283], +0.262 [+0.074, +0.458]; C − L +0.004 [−0.106, +0.115], +0.152 [+0.009, +0.293], −0.175 [−0.404, +0.049]. Every interval falls on the same side of 0 as in the uncorrected measure. Corrected levels: Luna natural G 0.448, C 0.286, L 0.283; Haiku G 0.497, C 0.461, L 0.309; Luna planted G 0.500, C 0.063, L 0.238.

### Secondary reliability measures

Shares of tasks in percentage points; within-task p(1 − p) in its own units (0 to 0.25).

| | Luna, natural | Haiku, natural | Luna, planted |
| --- | --- | --- | --- |
| Solved on every board, G / C (tasks) | 35.9 / 25.0% (23 / 16) | 38.5 / 23.1% (15 / 9) | 60.9 / 54.7% (39 / 35) |
| **G − C** | +10.9 [0.0, +21.9] | +15.4 [0.0, +30.8] | +6.2 [−6.2, +18.8] |
| Never solved, G / C (tasks) | 4.7 / 1.6% (3 / 1) | 2.6 / 5.1% (1 / 2) | 10.9 / 1.6% (7 / 1) |
| **G − C** | +3.1 [0.0, +7.8] | −2.6 [−7.7, 0.0] | **+9.4 [+3.1, +17.2]** |
| Within-task p(1 − p), G / C | 0.093 / 0.125 | 0.096 / 0.113 | 0.062 / 0.097 |
| **G − C** | **−0.032 [−0.052, −0.011]** | −0.018 [−0.048, +0.013] | **−0.035 [−0.069, −0.004]** |

Context, the same measures against the long judge (L solved every board on 8, 4 and 24 tasks; none on 2, 2 and 7):

| | Luna, natural | Haiku, natural | Luna, planted |
| --- | --- | --- | --- |
| Solved every board, G − L | +23.4 [+14.1, +34.4] | +28.2 [+15.4, +43.6] | +23.4 [+10.9, +37.5] |
| Solved every board, C − L | +12.5 [0.0, +23.4] | +12.8 [−2.6, +28.2] | +17.2 [0.0, +34.4] |
| Never solved, G − L | +1.6 [0.0, +4.7] | −2.6 [−7.7, 0.0] | 0.0 [−6.2, +6.2] |
| Never solved, C − L | −1.6 [−6.2, +3.1] | 0.0 [−7.7, +7.7] | −9.4 [−17.2, −3.1] |
| Within-task p(1 − p), G − L | −0.052 [−0.070, −0.035] | −0.058 [−0.082, −0.034] | −0.052 [−0.083, −0.021] |
| Within-task p(1 − p), C − L | −0.021 [−0.044, +0.003] | −0.041 [−0.072, −0.009] | −0.017 [−0.059, +0.024] |

The group's all-or-nothing pattern runs both ways, as the theorem says it should: it solves more tasks on every board, and on Luna's planted boards it also fails more tasks on every board than the conversation (7 against 1, +9.4 [+3.1, +17.2]). Where a single judge usually fails, the vote locks the failure in; the continuing judge, which can find an answer no one posted, escapes some of those tasks.

### Complementarity (descriptive; no win or lose reading)

The oracle gain is P(either right) − max(P(first), P(second)). It needs to know which answer is right, so it is **not an implementable method**, and it is **at least 0 by construction** (it equals the smaller of the two discordant shares). It measures only how far the two arms succeed on different boards.

| Pair | Set | Both / first only / second only / neither (boards) | Either right | Oracle gain (points) |
| --- | --- | --- | --- | --- |
| **G, C** | Luna natural | 409 / 71 / 62 / 98 | 84.7% [78.3, 90.5] | +9.7 [+6.9, +11.7] |
| | Haiku natural | 253 / 77 / 48 / 90 | 80.8% [71.6, 88.9] | +10.3 [+6.2, +14.1] |
| | Luna planted | 127 / 17 / 28 / 20 | 89.6% [83.9, 94.3] | +8.8 [+5.2, +12.5] |
| G, L (reference) | Luna natural | 410 / 70 / 10 / 150 | 76.6% [68.9, 83.4] | +1.6 [+0.6, +2.7] |
| | Haiku natural | 258 / 72 / 14 / 124 | 73.5% [63.2, 82.9] | +3.0 [+1.3, +4.9] |
| | Luna planted | 117 / 27 / 9 / 39 | 79.7% [71.4, 87.5] | +4.7 [+2.1, +8.3] |
| T1, C (reference) | Luna natural | 384 / 18 / 87 / 151 | 76.4% [70.0, 82.3] | +2.8 [+1.2, +4.7] |
| | Haiku natural | 273 / 20 / 28 / 147 | 68.6% [58.6, 77.8] | +4.3 [+0.6, +6.8] |
| | Luna planted | 129 / 1 / 26 / 36 | 81.2% [75.0, 87.0] | +0.5 [0.0, +1.6] |

Discordant shares for (G, C), G only / C only: Luna natural 11.1% [8.3, 14.2] / 9.7% [6.9, 12.7]; Haiku 16.4% [10.3, 23.3] / 10.3% [6.2, 14.5]; Luna planted 8.8% [5.2, 13.0] / 14.6% [9.4, 20.3].

The group and the continuing judge are right on different boards far more often than the group and the long judge, whose successes are nearly nested in the group's (the long judge alone is right on 9 to 14 boards of a set), and far more often than the conversation's first and last turns. Equal average accuracy (A46's primary) hides two methods that fail in different places.

### What this means

- **Kevin's question, answered: yes on Luna, not shown on Haiku.** On Luna the group and the continuing judge have the same average but a different distribution: the group is more all-or-nothing by task (it solves more tasks on every board, and on planted boards fails more tasks on every board), while the conversation's successes are spread more evenly across a task's boards. On Haiku the difference is small and not distinguished.
- **The jury-theorem signature is there against a single call on both models** (G more concentrated than L), which is what a majority vote should produce. Against the continuing judge it shows only on Luna, because on Haiku the continuing judge is itself nearly as concentrated as the group.
- **Different failures.** On the three sets, 9% to 16% of boards are right for the group only and 10% to 15% for the conversation only. The oracle gain is not a method, but it says that a way of choosing between the group's answer and the conversation's answer could in principle be worth up to about 10 points over the better of the two; nothing here shows such a rule exists.

### Caveats

- **Post hoc.** The measures and readings were written after a descriptive look at the same rows (listed above), though before any interval. The primary measure was motivated by theory, but the look made the steadier-group pattern visible first; the Luna result needs a fresh test before it is relied on.
- **Luna planted has only 3 boards per task.** Its finite-board floor is about 1/3, its corrected and uncorrected concentrations differ a lot (C 0.375 against 0.063), and it is secondary.
- **Concentration at extreme accuracies.** Its denominator p̄(1 − p̄) shrinks as accuracy nears 0 or 1, and the measure becomes unstable there. Here accuracies run from 58% to 81% (denominators 0.16 to 0.24) and no resample was degenerate. Normalizing removes the first-order tie between p(1 − p) and the mean, not every dependence on accuracy: on Luna natural the arms are within 1.4 points, but on Haiku the group is 6.2 points higher and on Luna planted the conversation is 5.7 points higher.
- **What "within a task" means.** A task's boards differ in their posted answers (and in how many are right), not only in the judges' own randomness. "Steadier" here means less dependent on which board of a task the method faced, posted answers included.
- One task family (ARC-AGI), two models; on Haiku the conversation wrote about a third of the group's output tokens. The conversation's turn 1 is a fresh draw, not A41's call, so C − L mixes what continuing adds with a fresh single-call draw.

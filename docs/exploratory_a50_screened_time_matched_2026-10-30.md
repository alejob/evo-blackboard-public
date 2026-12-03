# A50: the board against the continuing conversation at the board's finish time, on newly screened, never-used ARC tasks (registered 2026-10-30, before the first screening call)

Exploratory. Kevin's go, verbatim (relayed by the coordinator): "Go ahead with the full version, up to $50". The $50.00 hard cap covers the screen, the smoke test and the main run. It changes no earlier result. It builds on A48 and A49 (`docs/exploratory_a49_time_matched_2026-10-29.md`).

## Why

A49 tested a refined speed thesis, fixed in advance: **when the board finishes, its answer is better than the one the serial reasoner has reached by then.** It found the board ahead on both models but not distinguished:
- Luna: +7.0 points [−6.0, +21.0];
- Haiku: +14.1 [−3.1, +29.7].

A49's tasks had to come from the reward-curve set, so they had appeared in A40 to A47 for other comparisons. A50 runs the same comparison on ARC tasks that appear nowhere in the repository, chosen by a fresh solve-rate screen, with larger samples.

## Step 0: the candidate pool (`scripts/a50/candidates.py`, `docs/a50_data/candidates.json`, both in this commit)

- **Candidates:** every ARC task whose 8-character id appears nowhere in the repository's `docs/`, `runs/`, `tasks/`, `scripts/` or `evo_blackboard/configs` trees, and that is either an ARC-AGI-1 evaluation task, or an ARC-AGI-2 training task that is not an ARC-AGI-1 task (training or evaluation).
  - The scan reads regular files with the regex `(?<![0-9a-f])[0-9a-f]{8}(?![0-9a-f])`, without following symbolic links, and leaves out A50's own outputs.
  - **148 ARC-AGI-1 evaluation tasks and 233 ARC-AGI-2 training tasks, 381 in all,** the coordinator's count exactly.
  - Every local `runs/` folder across the evo-blackboard worktrees (23 folders, not in the repository) was also scanned. None of the 381 appears there either.
- **One problem per test input, following the curve set.** The brief said one problem per task (test input 00), "as in the curve set", unless the curve set did otherwise. It did. Its 158 problems include 14 that are a task's second or third test input (`_01`, `_02`), and 6 tasks contribute more than one problem.
  - So, as the brief directs in that case, each test input of a candidate task is its own problem, `<task>_<index>`: **151 ARC-AGI-1 problems and 274 ARC-AGI-2 problems, 425 in all.** 3 ARC-AGI-1 tasks and 36 ARC-AGI-2 tasks have more than one test input.
  - This raises the screen's cost by about 12% over a one-per-task screen.
  - Problems from one task share its worked examples, so the bootstrap's unit is the ARC task (below).

## Step 1: the screen (`scripts/a50/screen.py`)

- **Settings.** Each model answers each candidate problem on its own, in A49's solver format and settings: the curves' proposer prompt and schema (grid, reasons, confidence), medium effort, 32,768 output tokens. Luna runs on OpenAI's standard tier through OpenRouter; Haiku pinned to Anthropic with no fallbacks, temperature 1.0, and no top_p or seed. Calls are synchronous.
- **Staged.**
  - **Stage 1:** 3 attempts. A problem solved 3 of 3 is "above band (3 of 3)" and stops there.
  - **Stage 2:** every other problem gets 3 more attempts.
  - **Classes:** solved 0 of 6 is "below band"; **1 to 3 is "in band"**; 4 to 6 is "above band".
  - An attempt is one call with `one_call`'s single retry. A call that fails after its retry counts as not solved.
- **Selection is on solve rate only.**
- **Seeds:** `stable_seed("a50screen", model, problem, attempt)`. Screening answers never enter the main test, which uses the salt "a50".
- **Order.** Problems are queued in a fixed shuffled order per model (`stable_seed("a50screenorder", model)`), all stage-1 calls first. A problem's stage 2 is queued as soon as its stage 1 has returned. 64 calls are in flight per model, and the two models' screens run at the same time (timing does not matter in the screen).
- **Stop rules.**
  - No new call starts once a model's screen spend, plus one A49 solo call ($0.0024 Luna, $0.0049 Haiku) for each call in flight, reaches its ceiling: **$6.70 Luna, $12.60 Haiku.**
  - The watcher ends a screen at once if its own spend passes its **hard cap: $7.00 Luna, $13.00 Haiku, $20.00 in all**, the screen's cap. These are in proportion to the expected spend of about $5.50 and $11.00, scaled by 425/381 for the extra problems: $6.1 and $12.3.
  - More than 5% of finished calls failing after retry stops that model's screen.
  - A problem whose attempts were not all made is "unscreened" and cannot be selected.

## Step 2: the task selection (`scripts/a50/select_tasks.py`)

- **Per model:** the problems in band. **If more than 60, a seeded random sample of 60** (`stable_seed("a50sample", model)`); otherwise all of them.
- **If fewer than 30 are in band, that model stops after the screen** and is reported; it has no main run.
- **Reporting.** The two sources (ARC-AGI-1 evaluation, ARC-AGI-2 training) are reported separately, as descriptive. The primary is pooled within the model.
- **The addendum.** An addendum commit records the screen results, the band lists, the sample and the final pools per problem (`docs/a50_data/screen_results.json`, `docs/a50_data/tasks.json`, `scripts/a50/run_and_watch.py` `MAIN`) before any main-run call.

## Step 3: the main test (`scripts/a50/time_matched.py`): identical to A49

- **The design is A49's.** A49's pool runner, conversation and summary (`scripts/a49/time_matched.py`) are used unchanged. On each pool, launched at one instant t0:
  - **B, the board:** 5 proposers, then 5 `half_all_prc` deliberators launched the moment all 5 proposers have returned. T_B = the latest end among the deliberators' attempts, minus t0.
  - **C, the conversation:** launched with the proposers, with A48's prompts. It keeps reconsidering until its first round that ends after T_B, at most 16 rounds. A round that fails after its retry ends it.
- **What differs is only the input.** The problems come from `docs/a50_data/tasks.json`, the seed salt is "a50" ("a50smoke" for the smoke test), and the pool order is fixed and shuffled (`stable_seed("a50order", model)`), up to 4 pools per problem.
- **Pool concurrency 14,** one model at a time, as A49.
- **Pools per problem: 4.** The brief says to drop to 3 if the post-screen projection would break the budget; the rule is fixed here (below), and never goes below 3.

## Primary measure (fixed before any paid call)

Per model: **D = board accuracy − the accuracy of C's latest round finished at or before T_B.**
- A pool with no round of C finished by T_B is scored wrong.
- **Sensitivity:** D with those pools excluded.
- **Interval:** a 95% task-clustered bootstrap, **4,000 draws**, seed 20261026 (A40's `clustered`). Whole tasks are resampled with replacement, and all pools of a sampled task are kept together. **The unit is the ARC task (the 8-character id),** so problems from one multi-test task are resampled together. For single-test tasks this is A49's unit.
- **The recompute.** A49's separate script (`scripts/a49/recompute_d.py`) recomputes D, its sensitivity and R_CB from the raw launch, attempt and call records before the primary is trusted. It shares no code with the runner or the analysis. A point estimate of D does not depend on the bootstrap's unit.

## Readings, fixed in advance

- **D's interval above 0 on both models:** the board has the better answer when it finishes, on unseen tasks.
- **D's interval below 0 on a model:** the conversation is ahead at matched time on that model.
- **Otherwise:** not distinguished on that model, reported model by model.

## Registered secondary

- **The combined estimate:** D over A49's and A50's pools together, within each model (A49's rows from `docs/a49_data/<model>_rows.jsonl`), with a task-clustered bootstrap over the union of tasks. It is labelled as the combined estimate. A50's tasks appear nowhere in the repository, so the two task sets are disjoint by construction.
- **A49's other secondaries:**
  - C's accuracy after round k against its mean elapsed time, with the board's (accuracy, mean T_B) point;
  - C's final-round accuracy;
  - the first round at which C's accuracy reaches the board's, and the mean time to it;
  - output tokens up to T_B by each arm;
  - R_CB at the board's finish (Σ end of C's stopping round / Σ T_B), also on the pools that stopped on the straddling round alone, since A49 showed that the 16-round cap can end a conversation before T_B.
- **Also reported:** each source separately, and the screen's yields by model and source.

## Budget and stop rules (registered)

- **Screen:** hard caps $7.00 and $13.00 (total $20.00), ceilings $6.70 and $12.60, as above.
- **Smoke test:** the first 2 pools of each model's registered order, salt "a50smoke", after the screen and before the addendum's sizing. It is skipped for a model stopped after the screen.
- **Projected cost per pool:** the larger of the smoke pools' mean reported cost and A49's measured cost per pool (Luna $0.0345, Haiku $0.0752).
- **Pools per problem.** Start with P = 4 for each model run. If the projected main cost (P × problems × projected cost per pool, summed over the models run) plus the smoke spend exceeds **$28.00**:
  - first set P = 3 for the model with the larger projected main cost;
  - if it still exceeds, set P = 3 for both;
  - if it still exceeds at 3 and 3, no main run is launched, and this is reported.
- **Ceilings:** $28.00 minus the smoke spend, split between the models run in proportion to their projected main cost at the chosen P, rounded down to the cent. The runner launches no new pool once a model's spend, plus half a projected pool cost for each pool in flight, reaches its ceiling.
- **Hard caps:** each model's main ceiling plus half of ($50.00 − the screen spend − the smoke spend − the sum of the ceilings), rounded down to the cent. So the screen, the smoke and the main hard caps can never add up to more than $50.00. The watcher ends a run at once if its own spend passes its hard cap.
- **Failures:** a model's run (screen or main) stops launching calls or pools if more than 5% of its finished calls have failed after their retry (checked once at least 50 have finished).
- **Balance:** checked first. No launch unless the balance exceeds $60 plus the run's hard cap. During each run the watcher writes a STOP file under $62 and ends the run under $60. A30's functions are used, which never print the key.
- **Spend** is OpenRouter's reported cost per attempt, in each run's own ledger.

## Prediction (written before any paid call; not to be changed after the screen or the smoke test)

**D above 0 on both models: about +3 to +12 points on Luna, with an interval likely to include 0, and about +8 to +18 on Haiku, with an interval above 0. So the expected reading is model by model: the board ahead at T_B on Haiku, not distinguished on Luna. For the combined A49+A50 estimate: above 0 on both, with Haiku's interval above 0 and Luna's possibly reaching 0.**

The reasoning:
- **The tasks look like A49's.** A49's tasks had curve solve rates of 25% (Luna) and 30% (Haiku). The screen's band (1 to 3 of 6, so 17% to 50% in the screen) should give tasks of about the same difficulty, after the regression to the mean that any screen-selected sample shows.
- **So D should look like A49's:** about +7 on Luna (board 50%, conversation at T_B 43%) and +14 on Haiku (62.5% against 48.4%).
- **The intervals narrow.** With about 60 problems and 4 pools each, against A49's 20 and 16 tasks, they should narrow by about the square root of the ratio of tasks: to roughly ±8 points on each model. Luna's gap of about 7 then sits near the edge, and Haiku's of about 14 above it.

## Fake test (2026-10-30, offline, the full design)

Both models' screens were run at once on all 425 problems with A48's timed fake transport, every 43rd call made to fail.
- **The screens:** each problem got 3 or 6 attempts, as staged (Luna 40 stopped at 3 of 3; Haiku 46). The calls reconcile with the classes: 2,430 and 2,412. None failed after retry.
- **The rest of the pipeline:** the selection (282 in band on each model, samples of 60 problems from 59 tasks), the main runs on the selected problems (240 pools per model, every 37th call made to fail), the analysis with the combined estimate over A49's and these pools, and A49's separate recompute all ran end to end. The proposers' dispatch skew was at most 2.6 ms (Luna) and 10.6 ms (Haiku); the last deliberator went out at most 10.1 ms and 40.0 ms after the last proposer returned (the offline transport is CPU-bound, unlike real calls). The analysis and the recompute agreed on D, its sensitivity and R_CB to four decimals.
- **Two bugs were found and fixed in the screen's staging before this registration.** Stage 2 could be queued twice when two stage-1 calls of one problem finished together. And the screen could end early if its count of outstanding calls touched zero while stage 1 was still being queued.

**Unit tests** (`tests/test_a50_screened.py`) check:
- the screen classes;
- the staged screen (stops at 3 of 3, never queues stage 2 twice, salted seeds);
- the ceiling leaving problems unscreened;
- the selection rule (a sample of 60 above 60, all between 30 and 60, a stop below 30, the nested pools);
- the bootstrap's unit (the ARC task);
- the registered candidate list recomputed exactly (where the ARC data exist).

A46's to A49's tests pass unchanged.

## Addendum 1: the screen and the task selection (2026-10-30, appended after the screen, before any main-run or smoke call; nothing above is changed)

- **The screens:** both models at once, 00:12 to 00:47 Chile time. Balance before: $698.66.
  - **Luna:** 425 problems, 2,205 calls, none failed (29 needed a second HTTP attempt). $5.097 as reported ($0.0023 a call), 34.1 minutes.
  - **Haiku:** 425 problems, 2,151 calls. One attempt failed (an empty answer at the length limit) and its retry answered. None failed after retry; 32 needed a second HTTP attempt. $7.040 as reported ($0.0033 a call), 27.9 minutes.
  - **Spend:** the screen's total is **$12.137**, under its $20.00 cap. No stop rule fired, and no problem is unscreened.
  - **Transport:** every call reports OpenAI or Anthropic and service tier "default", at the tier's price (ratio 1.000 on every answered call).
- **Yields** (problems; `docs/a50_data/screen_results.json` has every problem's class and counts):

  | | Above band, 3 of 3 | Above band, 4 to 6 of 6 | **In band, 1 to 3 of 6** | Below band, 0 of 6 |
  | --- | --- | --- | --- | --- |
  | Luna, ARC-AGI-1 evaluation (151) | 59 | 21 | **43** | 28 |
  | Luna, ARC-AGI-2 training (274) | 56 | 30 | **112** | 76 |
  | Luna, all (425) | 115 | 51 | **155** | 104 |
  | Haiku, ARC-AGI-1 evaluation (151) | 72 | 24 | **38** | 17 |
  | Haiku, ARC-AGI-2 training (274) | 61 | 44 | **78** | 91 |
  | Haiku, all (425) | 133 | 68 | **116** | 108 |

- **Selection** (`docs/a50_data/tasks.json`, by the registered rule; both models have more than 60 in band, so both are seeded samples of 60):
  - **Luna:** 60 of 155 problems, from 59 tasks (`337b420f` contributes two test inputs): 15 ARC-AGI-1 and 45 ARC-AGI-2. Screen rates: 23 problems at 1 of 6, 23 at 2 of 6, 14 at 3 of 6 (mean 0.308).
  - **Haiku:** 60 of 116 problems, from 60 tasks: 17 ARC-AGI-1 and 43 ARC-AGI-2. 21 at 1 of 6, 20 at 2 of 6, 19 at 3 of 6 (mean 0.328).
  - 13 problems were chosen for both models.
  - The pool order (up to 4 pools per problem) is in the same file.
- **Pools per problem, provisional.** At A49's costs per pool (the registered floor: Luna $0.0345, Haiku $0.0752), 4 pools per problem project $8.28 + $18.05 = $26.33 for the main run, under $28.00 before the smoke spend. So **P = 4 on both models,** unless the smoke test's costs push the registered projection over $28.00. The final P, the ceilings and the hard caps follow the registered rule and are fixed in Addendum 2, after the smoke test and before the full run.
- **A note on sequencing.** The coordinator's process put this addendum before the smoke test. The registration's sizing rule uses the smoke test's cost, so the sizing is completed in a second addendum before any full-run call.

## Addendum 2: smoke test and final sizing (2026-10-30, appended before the full run; nothing above is changed)

- **Smoke test:** the first 2 pools of each model's registered order, salt "a50smoke", real API, the full protocol, both models at once, 00:48 to 00:50 Chile time (`runs/a50/smoke_*`; not part of the analysis).
  - **Luna:** 34 calls, none failed after retry. Two attempts failed and were retried: a 502 "empty response" from the provider after 2.6 s (a conversation round), and an empty answer with finish reason "error" after 27.2 s (a deliberator). T_B was 93.4 s and 133.2 s; both conversations ran 7 rounds, matched at round 6. $0.0674 as reported ($0.0337 a pool).
  - **Haiku:** 28 calls, none failed. T_B 57.8 s and 32.1 s; both conversations ran 4 rounds, matched at round 3. $0.0631 ($0.0316 a pool).
  - **Launch:** the proposers' dispatch skew was 0.2 to 1.5 ms, and C's offset 0.5 to 2.0 ms. The deliberators went out 0.5 to 3.2 ms after the last proposer returned.
  - **Reasoning** was returned on every round.
  - **Transport:** every answered call was at the tier's price.
- **Final sizing by the registered rule:**
  - **Projected cost per pool:** the larger of the smoke mean and A49's cost, so A49's on both models (Luna $0.0345, Haiku $0.0752).
  - **P = 4 pools per problem on both models** (240 pools each): $8.28 + $18.05 + $0.13 smoke = $26.46, under $28.00.
  - **Ceilings** ($28.00 − $0.13, in proportion): Luna $8.76, Haiku $19.10.
  - **Allowance:** half a projected pool cost per pool in flight (Luna $0.01725, Haiku $0.0376).
  - **Hard caps:** ceiling + ($50.00 − screen $12.137 − smoke $0.130 − $27.86) / 2, rounded down: **Luna $13.69, Haiku $24.03.** Screen + smoke + hard caps = $49.99 at most.
- **Order:** Haiku first, then Luna, one model at a time (`scripts/a50/run_and_watch.py --stage main`).

## Results (appended 2026-10-30, 02:00 Chile time, after both runs; analysis as registered; nothing above was changed)

### The runs

- **Haiku:** 240 pools (60 problems from 60 tasks, 4 each), 00:51 to 01:13 Chile time, 21.5 minutes. 4,356 calls; 2 attempts failed (deliberators) and were answered on their retry, so none failed after retry. $14.200 as reported ($0.059 a pool).
- **Luna, standard tier:** 240 pools (60 problems from 59 tasks), 01:13 to 01:50, 36.9 minutes. 3,870 calls; 1 attempt failed and was answered on its retry. $7.475 ($0.031 a pool).
- **Spend:**
  - screen $12.137 (Luna $5.097, Haiku $7.040);
  - smoke $0.130;
  - main $21.675;
  - **$33.943 in all**, under the $50.00 cap. By model: Luna $12.640, Haiku $21.304.
  - No stop rule fired, and no pool was skipped.
- **Transport:** every answered call reports OpenAI or Anthropic and service tier "default", at the tier's price.
- **Launch:**
  - The proposers' dispatch stamps were about 2 ms apart on average (at most 5.2 ms on Luna, 36.1 on Haiku), and C's first round went out about 2 ms after t0.
  - The deliberators went out 1.0 to 1.5 ms (first) and about 5 ms (last) after the last proposer returned, on average. The largest gap was 48.9 ms on Luna and 365.9 ms on Haiku (one pool). This is local scheduling, a small fraction of Haiku's mean T_B of 70 s.
- **The conversation:**
  - **Luna** ran 6.1 rounds on average (median 5). 224 stopped on the round that straddled T_B, and 16 hit the 16-round cap first. Its matched round was 5.2 on average.
  - **Haiku** ran 8.2 rounds (median 7). 205 straddled T_B, and 35 hit the cap. Its matched round was 7.3.
  - **Every pool had a round finished by T_B,** so the sensitivity equals the primary.
  - **Reasoning** was returned on every Luna round and on 91.1% of Haiku's (late rounds without reasoning, as in A48 and A49).
- **The separate recompute** (A49's `recompute_d.py`, from the raw launch, attempt and call records) gives the same D, sensitivity and R_CB to four decimals on both models (`docs/a50_data/recompute_d.json`).
- **Data:**
  - `docs/a50_data/analysis.json`, `screen_results.json` and `tasks.json`;
  - rows, launches, summaries, the timed attempt records (without response bodies), and the call records with each answer replaced by a short hash, in `docs/a50_data/{luna,haiku}_*`, plus the smoke summaries;
  - the full logs, screens included, in `runs/a50/`.

### Primary: the board against the conversation's answer at the board's finish, on unseen tasks

| | Pools (tasks) | Board | Conversation at T_B | **D**, board − conversation at T_B [95%] | Tasks + / − | Reading |
| --- | --- | --- | --- | --- | --- | --- |
| Luna | 240 (59) | 66.3% | 51.3% | **+15.0 [+6.7, +23.8]** | 29 / 12 | board ahead |
| Haiku | 240 (60) | 70.4% | 52.9% | **+17.5 [+8.8, +26.3]** | 32 / 6 | board ahead |

**By the registered reading ("D's interval above 0 on both models"): the board has the better answer when it finishes, on unseen tasks.** When the board's last deliberator returned, its answer was right 15 points more often than the continuing conversation's latest answer on Luna, and 17.5 points more often on Haiku. The board was ahead on about half the tasks (29 of 59 on Luna, 32 of 60 on Haiku) and behind on 12 and 6; the rest tied.

**Sensitivity** (pools without a round by T_B excluded): identical, since there were none.

**By source (descriptive):**

| | ARC-AGI-1 evaluation: pools (tasks), D [95%] | ARC-AGI-2 training: pools (tasks), D [95%] |
| --- | --- | --- |
| Luna | 60 (15): +21.7 [+8.3, +35.0] (board 68.3%, conversation at T_B 46.7%) | 180 (44): +12.8 [+2.8, +23.3] (65.6%, 52.8%) |
| Haiku | 68 (17): +8.8 [−2.9, +22.1] (63.2%, 54.4%) | 172 (43): +20.9 [+9.9, +31.4] (73.3%, 52.3%) |

### Registered secondary: the combined A49 + A50 estimate

| | Pools (tasks) | Board | Conversation at T_B | **Combined D** [95%] | A49 alone | A50 alone |
| --- | --- | --- | --- | --- | --- | --- |
| Luna | 340 (79) | 61.5% | 48.8% | **+12.6 [+5.5, +20.0]** | +7.0 [−6.0, +21.0] | +15.0 [+6.7, +23.8] |
| Haiku | 304 (76) | 68.8% | 52.0% | **+16.8 [+9.2, +24.7]** | +14.1 [−3.1, +29.7] | +17.5 [+8.8, +26.3] |

The task sets are disjoint (no shared task). Over both experiments' tasks (79 on Luna, 76 on Haiku), the board's answer at its finish is ahead by about 13 points on Luna and 17 on Haiku, with both intervals above 0.

### Other registered secondaries (descriptive)

**The conversation's accuracy after round k, against its mean elapsed time.** The first number is accuracy carried forward over all pools; the bracket gives the pools that reached round k and their mean end time for it.

| Round k | Luna | Haiku |
| --- | --- | --- |
| 1 | 33.3% (240, 45.4 s) | 35.0% (240, 28.2 s) |
| 2 | 45.8% (240, 74.3 s) | 52.9% (240, 42.1 s) |
| 3 | 49.2% (217, 87.2 s) | 55.8% (224, 49.7 s) |
| 4 | 51.2% (167, 90.2 s) | 55.8% (187, 56.0 s) |
| 5 | 51.7% (135, 98.0 s) | 56.7% (163, 61.8 s) |
| 6 | 50.8% (106, 101.4 s) | 56.2% (150, 65.6 s) |
| 8 | 52.1% (58, 107.1 s) | 56.2% (107, 75.6 s) |
| 10 | 52.5% (37, 115.8 s) | 56.2% (89, 83.3 s) |
| 12 | 52.5% (30, 125.3 s) | 56.2% (60, 94.5 s) |
| 16 | 52.9% (18, 140.7 s) | 56.2% (41, 109.1 s) |
| **The board** | **66.3% at a mean T_B of 111.6 s** (median 114.0; proposers done at 61.5) | **70.4% at a mean T_B of 69.8 s** (median 56.7; proposers done at 37.2) |

- **As in A49, the conversation gains most in its second round** (+12.5 and +17.9 points), and little after round 3. It never reached the board's accuracy in up to 16 rounds on either model, so there is no first round at which it does.
- **At its final round** it was right 52.9% (Luna) and 56.3% (Haiku) of the time, against the board's 66.3% and 70.4%.
- **Among the pools that reached many rounds,** Luna's accuracy rises (to 73% by round 7, among 78 pools). These are pools with slow boards, where the conversation has time; the carried-forward figure over all pools stays near 52%.

**Output tokens up to T_B, per pool:**
- Luna: the board 38,969; the conversation's rounds ended by T_B 9,700 (11,845 with the straddling round).
- Haiku: 62,858 and 14,502 (15,579).
- So the board does 4.0 and 4.3 times the work in the same time.

**R_CB at the board's finish:** Luna 1.075 [1.057, 1.091], Haiku 0.987 [0.944, 1.026]. On the pools that stopped on the straddling round alone it is 1.095 and 1.051; Haiku's 35 conversations that hit the 16-round cap before the board finished pull its overall figure below 1, as in A49.

**Checks:** Haiku's call durations are again close to linear in output tokens (R² 0.96 to 0.97, 3.7 to 3.9 s per 1,000 tokens). Luna's are less so tonight (R² 0.79 to 0.91, 9.9 to 10.4 s per 1,000), so its decode speed varied more between calls than in A47 to A49. Each comparison is within a pool launched at one instant, so this does not bias D.

### The prediction

The registered prediction:
- D above 0 on both models: about +3 to +12 on Luna, with an interval likely to include 0; about +8 to +18 on Haiku, with an interval above 0;
- so the reading "model by model, Haiku ahead, Luna not distinguished";
- for the combined estimate, above 0 on both, with Luna's interval possibly reaching 0.

**How it fared:**
- **Haiku came out as predicted** (+17.5 [+8.8, +26.3]).
- **Luna came out stronger:** +15.0, above the predicted range, with an interval above 0. So the reading that fired was the stronger "above 0 on both models".
- **The combined estimates** are above 0 on both, as predicted, and Luna's interval does not reach 0.
- **What the prediction underestimated was Luna's board.** It was right 66.3% of the time here, against 50.0% on A49's tasks, while its conversation at T_B rose less (51.3% against 43.0%).

### What this means

- **The refined speed thesis holds on unseen tasks.** On 59 (Luna) and 60 (Haiku) never-used ARC tasks, chosen by a fresh solve-rate screen of each model and with nothing selected on the board's payoff, the board's answer at the moment it finishes beats what one agent reasoning serially has reached by then: by 15 points on Luna and 17.5 on Haiku.
- **With A49's tasks included, the gaps are about 13 and 17 points, and both intervals exclude 0.** A49's own smaller samples could not show this.
- **The conversation keeps improving only briefly.** Its second round is worth 12 to 18 points; after that it levels off. At the board's finish it is 15 and 17.5 points behind, and still 13 to 14 points behind at its own final round.
- **The board spends about four times the conversation's tokens in that time.** That is the trade the speed thesis describes: more total work, a shorter wait for a better answer.

### Caveats

- **The screen selects on one model's noisy solve rate** (6 attempts). In the main run, single solves (the conversation's first round) were right 33% (Luna) and 35% (Haiku) of the time, close to the screen rates of the selected problems (31% and 33%).
- **Two sources of different difficulty.** The two sources differ (on Haiku, +8.8 on ARC-AGI-1 against +20.9 on ARC-AGI-2 training), each with a wide interval. The primary pools them, as registered. ARC-AGI-2's training tasks are public, like every ARC set used here.
- **Multi-test tasks.** One Luna task contributes two problems; the bootstrap resamples it as one unit.
- **The 16-round cap** ended 16 Luna and 35 Haiku conversations before the board finished; their matched answer is their round-16 answer. The carried-forward curve is flat from round 3, so more rounds would probably not change D much.
- **One night** (Friday, 00:12 to 01:50 Chile time), one model after the other in the main run, 14 pools in flight, on a key shared with other work.

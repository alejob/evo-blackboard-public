# A48: the evolved board, timed end to end from the raw task (registered 2026-10-29, before any paid call)

Exploratory. Kevin's go, 2026-10-29: "Go ahead with the end-to-end timed test, up to $25. Please pre-register." The $25.00 covers everything, smoke tests included. It changes no earlier result. It builds on A46 (one judge reconsidering in one conversation) and A47 (the same, timed in seconds).

## Why

The paper now defends two theses (decided by Kevin and Alejandro, 29 October 2026):
1. A division of roles evolves where it pays among parallel agents.
2. Parallel agents often beat serial reasoning on speed, even when they are not more token-efficient or more accurate.

A46 found that one judge reconsidering in one conversation is not distinguished in accuracy from five deep judges voting. A47 (`docs/exploratory_a47_timed_replay_2026-10-29.md`) found that the five judges answer sooner in wall-clock seconds: the conversation's wait over the group's was 1.68 [1.34, 2.05] on Luna and 1.33 [1.22, 1.46] on Haiku, at 2 to 3 times the total work.

But A47 timed only a judging stage, with the proposals already posted. The board that evolves (A11, A13, A15: 5 proposers post answers with reasons and confidence, then 5 deliberators read all of them and alone vote; the reward curves' `half_all_prc` arm) is itself two-stage: its deliberators must wait for its proposers. A48 asks two things:
- whether that evolved architecture, timed from the raw task, still answers faster than one agent reasoning serially;
- what the division of roles costs in speed against flat voting.

## Arms (`scripts/a48/end_to_end.py`)

Every arm solves the raw ARC task from scratch, with the same model, reasoning effort, output limit and prompts as the reward curves. On each pool, the solvers and C's first round are launched at the same instant, t0.

- **Solvers.** 10 independent solo calls in the proposer format (grid, reasons, confidence), exactly the curves' pool calls (`scripts/a12/curve_n.py` at `--agents 10`: `render_proposer_prompt`, `proposer_schema`).
- **V, voting among 10.** The plurality of the 10 solvers, ties to the earliest (A10's rule, `plurality_vote`).
  - T_V = the latest end among the 10 solvers' attempts (retries included), minus t0.
- **B, the board** (5 + 5, reasons and confidence, deliberators decide; the curves' `half_all_prc` at 10 agents).
  - The proposers are solvers 0 to 4, as in the curves ("the first 5 are posted to the board").
  - The 5 deliberator calls are launched the moment those 5 proposers have all returned, retries included. They do not wait for solvers 5 to 9.
  - The deliberators use exactly the curves' prompt (`render_deliberator_prompt`), schema, visibility rule (`select_visible`: each reads all 5 proposals in a shuffled order) and vote (`final_answer`: the deliberators' plurality, ties to the earliest).
  - T_B = the latest end among the 5 deliberators' attempts, minus t0.
- **C, one agent in one continuing conversation.**
  - Round 1 is a fresh solo call in the proposer format: the same prompt and schema as a solver.
  - Each later round carries every earlier round back as an assistant message, with the model's reasoning as the provider returns it (A46's way: encrypted for Luna, signed text for Haiku), followed by a fixed continuation message.
  - The continuation message is A46's "reconsider from scratch" message adapted from judging to solving, with the smallest change that fits. A46's sentence "Consider whether another posted answer, or an answer no one posted, fits the worked examples better" becomes "Consider whether another answer fits the worked examples better", since a solo solve has no posted answers. The full text: "Reconsider the task from scratch. Check the rule behind your answer against every worked example, cell by cell. Consider whether another answer fits the worked examples better. Then reply in the same JSON format as before, with your final answer for the test input." The task is not re-shown; it is in the conversation.
  - **Stop rule.** C stops when its cumulative output tokens reach B's output tokens on that pool (the 5 proposers and the 5 deliberators, answered calls; that is, it is offered the board's budget), at 8 rounds, or at a round that fails after its one retry. Its answer is its last counted round.
  - T_C = the end of its last counted round, minus t0.
  - **How the stop rule meets the timing.** B's output total is known only when its last call returns, and C runs at the same time. After each round, C goes on if its total is below what B has written so far (a lower bound on B's total). Once B has returned, it stops when its total reaches B's. When C's total has reached what B has written so far, but B is still running, C also goes on, so that it never waits for B. The stop rule is then applied afterwards with B's final total. A round launched after the first round that reached the target is discarded: its cost is in the ledger, but it is not in C's answer, tokens or time. Discarded rounds are counted and reported. From the curves' token sizes (below) C should almost never reach B's budget within 8 rounds, so this case should be rare.
- **S, a single solo call.** C's round 1 alone. T_S = the end of round 1, minus t0.

## Models, transport, setting

- **Luna** (`openai/gpt-6-luna`): OpenAI's standard tier through OpenRouter, not flex (A47's routing `{"order": ["openai"], "allow_fallbacks": false}` and its reason: flex's queueing would contaminate the timing). The request fields are the curves' (temperature 0.0, top_p 1.0, a seed).
- **Haiku** (`anthropic/claude-haiku-5.5`): synchronous through OpenRouter, pinned to Anthropic, no fallbacks, temperature 1.0, no top_p or seed (A29, A30, A46, A47).
- **Setting, every arm alike:** the curves' setting for both models, medium reasoning effort and 32,768 output tokens (`docs/PROTOCOL_AS_RUN.md`). So the comparison isolates the architecture.
- **Never batch.** One retry per failed call (`one_call`, with its seed change); the failed attempt's time counts. The HTTP client's own transport retry (up to 4 attempts on 429, 5xx and dropped connections) is unchanged; its time counts and its attempts are recorded.
- **Prices** (dollars per million input / output tokens; A47's, from OpenRouter's listing on 2026-10-29): Luna standard tier $0.10 / $0.50, Haiku list price $0.10 / $0.50.

## Tasks and pools

- **Where the board pays: the evolution cells.**
  - Luna: HILL-12 on ARC-AGI-1 (A10 and A11's cell, `scripts/a10/split_hill12.json`), 12 tasks.
  - Haiku: HILL-7 on ARC-AGI-2 (A30, `scripts/a30/split_arc2_hill7.json`), 7 tasks.
- **Pools.** Every (task, pool index) up to 10 per task, put in one fixed shuffled order per model (`stable_seed("a48order", model)`); the registered list is `docs/a48_data/pools.json` (in this commit). A run with P pools per task takes the pools with index below P, in that order, so a smaller sample is nested in a larger one. P is set by the sizing rule below, the same on every task of a model.
- **Seeds.** Every request seed is fresh, salted "a48": `stable_seed("a48", role, model, task, pool, slot or round)`, with roles "cal" (solvers), "del" (deliberators), "vis" (which order a deliberator reads the proposals in) and "seq" (C's rounds). `one_call`'s retry adds 50,021, as always. Luna's requests carry the seed; Haiku's carry none. The smoke test uses the salt "a48smoke", so the full run repeats none of its requests.

## Paired launch and timing records

- On each pool, the 10 solver threads and C's thread wait at one barrier and then on one event, released at one instant (t0). The 5 deliberator threads are started with them and wait on a second event, set the moment the fifth of solvers 0 to 4 has returned; the instant is recorded.
- Every attempt records `time.monotonic()` and `time.time()` at dispatch (just before the request is built and sent) and at its end. It also records its attempt number, whether it failed and how, input and output tokens (reasoning included), cached input tokens, OpenRouter's reported cost, the provider, the service tier, the HTTP attempt count and the finish reason. These are exactly A47's timing records.
- Per pool the runner records:
  - the solvers' dispatch skew;
  - C's offset from t0;
  - the time from the last proposer's end to the first and the last deliberator dispatch.
  All three should be milliseconds.
- **Pool concurrency: 8 pools in flight**, so 88 calls in flight at the start of a wave (10 solvers and C per pool), close to A47's 96. A pool holds its slot until all its arms are done. Pools are taken in the registered order, one model at a time.

## Sizing rule (registered)

- **The smoke test** is the first 2 pools of each model's registered order, with the salt "a48smoke", real API, the full protocol. It is not part of the analysis.
- **Projection.** Each model's full-run cost is projected as the smoke pools' mean reported cost per pool times the number of pools. **P, the number of pools per task, is the largest value up to 10, the same on both models, such that the projected full cost of both models plus the smoke spend is at most $23.50.** If P would be below 3, the full run is not launched, and this is reported.
- **Ceilings.** The two models' ceilings are $23.50 minus the smoke spend, split in proportion to the projections. The runner launches no new pool once a model's measured spend, plus one projected pool cost for each pool still in flight (A47's addendum allowance), reaches its ceiling. Pools in flight finish.
- **Hard caps.** The watcher ends a run at once if its own spend passes its hard cap. Each cap is the model's ceiling plus $0.74, so the hard caps plus the smoke spend add up to at most $24.98, and the total can never pass $25.00.
- The settings each run uses (P, ceiling, allowance, hard cap) are written into the watcher (`scripts/a48/run_and_watch.py`, `RUNS`) by an addendum commit before the full run.

**Expectation before the smoke test.** This uses the curves' token sizes on these very cells: Luna's 25-agent curve logs on HILL-12 (solo calls 5,274 output tokens on average, deliberators 4,157), and Haiku's A30 10-agent curve and confirmation logs on HILL-7 (solo 9,177, deliberators 9,060). A47 measured that later conversation rounds write much less than the first. On that basis:
- Luna: about $0.06 a pool, $7 for 120 pools;
- Haiku: about $0.10 a pool, $7 for 70 pools.

That is about $14 in all, so P = 10 should fit.

## Stop rules (registered)

- **Ceiling and hard caps:** as above.
- **Failures.** A run stops launching pools if more than 10% of finished calls have failed after their retry (checked once at least 50 calls have finished). Such a run is reported as not interpretable.
- **Balance.** The account balance is checked through OpenRouter's credits endpoint by the existing tooling (A30's functions, which never print the key):
  - before the smoke test and before each launch: no launch unless the balance exceeds $60 plus the run's hard cap;
  - every 2 minutes during a run: a STOP file (no new pools) under $62, and the run ends at once under $60.
- **Watchers.** `python scripts/a48/run_and_watch.py --run <model> --detach`, one model at a time, each under `caffeinate -i`, logging to `runs/a48/watch_<model>.log` and writing `runs/a48/watch_<model>.done` at the end.
- **Spend** is OpenRouter's reported cost per attempt (`usage.cost`), summed in the run's own ledger (`attempts.jsonl`). The key is shared, so spend is never inferred from the account balance. An attempt that comes back without a cost is priced at list price and flagged.

## Registered analysis (`scripts/a48/analyze_a48.py`; output `docs/a48_data/analysis.json`)

The bootstrap is task-clustered: 10,000 draws, seed 20261026, tasks resampled with replacement exactly as A40's `clustered`. Ratio statistics use A47's `clustered_stat`, which draws the same tasks, draw for draw, and computes the statistic on the pooled pools of each draw. Everything is per model.

- **Primary.**
  - R_CB = Σ T_C / Σ T_B (the conversation's wait over the board's), with its 95% interval.
  - The companion S_CB = the share of pools with T_C > T_B, with its interval.
- **Secondary (registered).**
  - R_BV = Σ T_B / Σ T_V: the speed cost of the division of roles against flat voting.
  - R_CV = Σ T_C / Σ T_V.
  - Mean and median T_V, T_B, T_C and T_S in seconds, and the proposer stage's end.
  - Total output tokens (work) per arm, and work over span (Σ work / Σ T) per arm.
  - Accuracy of V, B, C (final) and S (round 1), with B − V, B − C and C − S and their intervals. These are descriptive; the sample is small.
  - C's tokens against its budget, the rounds it used, how it stopped, and the discarded rounds.
- **Checks.**
  - The launch: the solvers' dispatch skew, C's offset, and the deliberators' start after the last proposer returned.
  - Retries and failures by arm.
  - Provider, service tier and the price ratio by arm (A47's `price_ratio`).
  - Call duration on input and output tokens by arm (A47's least squares).
- **A check by separate code** (`scripts/a48/recompute_r.py`): R_CB, R_BV and R_CV recomputed from the raw launch and attempt records only, with the budget rule applied independently, before the primary is trusted.

## Readings, fixed in advance

- **R_CB's interval above 1 on both models:** the evolved board, timed from the raw task, answers faster than one agent reasoning serially, so the speed thesis holds for the architecture evolution produces.
- **R_CB's interval below 1 on both models:** the board's two stages give the speed advantage back, so the speed thesis holds for flat parallel groups but not for the role-divided board.
- **Otherwise:** mixed or not distinguished, reported model by model.

## Prediction (written before any paid call; not to be changed after the smoke test)

**R_CB: on Luna near 1, with no confident direction (a point estimate between about 0.8 and 1.25, an interval that includes 1); on Haiku below 1 (the conversation faster), about 0.65 to 0.85. So the expected reading is "mixed or not distinguished". R_BV above 1 on both models, about 1.4 to 1.6. R_CV above 1 on Luna (about 1.4) and close to 1 on Haiku (about 1.0 to 1.2).**

The reasoning, from A47's numbers and the curves' token sizes on these cells:
- **Output tokens on the critical path drive the wait.** A47 found a call's duration almost exactly linear in its output tokens, at the same speed in every arm (about 92 tokens a second on Luna's standard tier, 250 on Haiku), plus a fixed overhead of a few seconds a call (about 0.4 to 2.8 s on Luna and 1.7 to 3.5 s on Haiku). Input length did not slow calls down. So each arm's wait is roughly its critical-path output.
- **The board's critical path is two maxima in a row.** It is the slowest of 5 solo calls, then the slowest of 5 deliberations. Voting's is one maximum, the slowest of 10. In units of the mean solo call (from the curves' logs on these tasks, pooled across tasks, so somewhat high):
  - Luna: the slowest of 5 solves ≈ 1.5 to 1.7, the slowest of 5 deliberations ≈ 1.1 to 1.3, so T_B ≈ 2.6 to 3.0; the slowest of 10 solves ≈ 1.8 to 2.0.
  - Haiku: the slowest of 5 solves ≈ 1.5 to 1.6 and the slowest of 5 deliberations about the same (its deliberators write as much as its solvers), so T_B ≈ 3.0; the slowest of 10 ≈ 1.8.
  - Hence R_BV ≈ 1.4 to 1.6 on both models.
- **The conversation's critical path is one solve plus seven shorter rounds.** In A47, the rounds after the first added about 1.65 times the first round's output on Luna (4,711, 2,800, 2,188, ... down to 1,450 tokens) and about 0.65 times on Haiku (3,297, then 1,240, then about 900 a round).
  - If the same proportions hold for solving at medium effort: T_C ≈ 2.65 mean solves on Luna and ≈ 1.65 to 2.0 on Haiku, plus 8 fixed overheads against B's 2.
  - Luna: 2.65 against 2.6 to 3.0, so R_CB ≈ 0.9 to 1.05.
  - Haiku: about 1.8 mean solves (37 s each at 250 tokens a second) plus 8 × 1.7 s, against 3.0 mean solves plus 2 × 3.5 s. That is about 80 s against 120 s, so R_CB ≈ 0.65 to 0.85.
- **What could move Luna above 1.** Later rounds may not shrink in proportion when the first round is shorter (medium-effort solving, not xhigh judging); if they keep A47's absolute sizes, R_CB on Luna would be about 1.4. Heavy tails in the solo calls push the other way, since B takes two maxima of five.
- **What could move Haiku.** Haiku's per-round overhead weighs against C; its short later rounds weigh for it.

## Fake test (2026-10-29, offline, the full design)

`--mode fake` was run on every registered pool of both models (120 Luna pools, 70 Haiku pools, 10 per task), through the same code, with a timed fake transport (each call sleeps 0.01 s plus a small time per token) that also made every 37th call fail:
- **The paired launch held.** The solvers' dispatch skew was at most 12.0 ms on Luna and 3.6 ms on Haiku. C's offset from t0 was at most 4.6 ms and 3.7 ms. The last deliberator went out at most 5.6 ms and 7.5 ms after the last proposer returned, with 88 threads starting together.
- **The rest of the pipeline ran.** The retries ran (one call failed after its retry on Luna, two on Haiku). Every conversation ran its rounds in sequence. The analysis and the separate recompute ran end to end and agreed on R_CB, R_BV and R_CV to four decimals.

**Unit tests:** `tests/test_a48_end_to_end.py`. They check:
- the paired launch and the timing fields;
- that the deliberators start when the 5 proposers return and not when all 10 do, and that they wait for a proposer's retry;
- the reused prompts, the salted seeds and the carried reasoning;
- the continuation message against A46's;
- C's stop at B's output, a round launched while B was running and discarded afterwards, and a failed round;
- the critical-path arithmetic;
- the ratio statistics and their bootstrap, which draws exactly A40's tasks;
- the nested pool order;
- the analysis against the separate recompute, and the recompute's own budget rule;
- the registered pool list redrawn exactly, and the ceiling stopping new pools. These last two run only where the local ARC data exist.

A46's and A47's tests pass unchanged.

## Smoke test and sizing (2026-10-29, appended before the full run; nothing above is changed except as stated here)

- **Smoke test:** the first 2 pools of each model's registered order, salt "a48smoke", real API, the full protocol, both models at once, 19:52 to 19:55 Chile time (`runs/a48/smoke_luna`, `runs/a48/smoke_haiku`; not part of the analysis). Balance before: $721.81.
  - **Luna, standard tier:** 46 calls (20 solvers, 10 deliberators, 16 rounds), none failed, none retried, no HTTP resend. Pool 67636eac_00 #6 (the cell's easiest task, about 500 output tokens a call): T_V 9.1 s, T_B 18.4 s, T_C 29.8 s, T_S 5.7 s. Pool 103eff5b_00 #9: T_V 67.3 s, T_B 82.8 s, T_C 181.9 s, T_S 64.9 s. $0.0647 as reported (a mean of $0.0324 a pool: $0.0084 and $0.0563).
  - **Haiku:** 46 calls, none failed, none retried. Pool 71e489b6_00 #4: T_V 66.0 s, T_B 85.3 s, T_C 94.6 s. Pool 247ef758_00 #1: T_V 75.0 s, T_B 119.0 s, T_C 82.6 s. $0.2156 as reported ($0.1078 a pool).
  - **Launch:** the solvers' dispatch skew was 0.8 to 1.1 ms; C's first round went out 0.1 to 2.3 ms after t0. The deliberators went out 0.5 to 5.7 ms after the last proposer returned, and on all 4 pools before the last of solvers 5 to 9 had ended, so the board did not wait for voting's stragglers.
  - **The conversation:** all 4 ran 8 rounds; none came near B's budget. Reasoning was returned on every round (Luna encrypted, with a summary on most rounds; Haiku signed text) and carried on every later round. Luna's later rounds stayed long in absolute terms (on 103eff5b, 7,499 tokens in round 1, then 4,010, 2,513, 1,879, ... 1,500); Haiku's fell to about 650 to 760 tokens from round 3.
  - **Provider and tier:** every call reports OpenAI (Luna) or Anthropic (Haiku) and service tier "default", and every call's reported cost equals its tokens at the tier's prices (ratio 1.000 on all 92; Luna's cache reads at $0.01 per million), so Luna was served on the standard tier.
  - **The prompt cache, as in A47:** on Luna, the 10 solvers and C's round 1 send the same prompt at the same instant, and OpenAI's cache served almost all of C's first-round input (1,942 of 1,945 tokens on one pool, 3,408 of 3,411 on the other); later rounds read their history mostly from the cache. Haiku's calls report no cached tokens. Prompts are 2,000 to 5,000 tokens here, a small part of a call's work (A47 found input length did not slow calls), so nothing is changed.
- **Sizing rule:** Luna $0.0324 a pool × 120 = $3.88; Haiku $0.1078 × 70 = $7.55; with the smoke's $0.28 already spent, $11.71, under $23.50 at the largest allowed value. **P = 10 pools per task on both models: Luna 120 pools (12 tasks), Haiku 70 pools (7 tasks).**
- **Ceilings** ($23.50 − $0.28 = $23.22, in proportion to the projections, rounded down to the cent): Luna $7.88, Haiku $15.33. **Allowance** per pool in flight: one smoke-projected pool cost (Luna $0.032, Haiku $0.108). **Hard caps** (ceiling + $0.74): Luna $8.62, Haiku $16.07; with the smoke spend, at most $24.97.
- **A caveat on Luna's projection, recorded now:** Luna's smoke mean is pulled down by the cell's easiest task; the other smoke pool cost $0.056, close to the expectation above ($0.06). At $0.056 a pool Luna's 120 pools would cost about $6.7, inside its ceiling. If Luna's pools cost more than about $0.064 on average, the registered ceiling would stop the last few pools. The run would then have unequal pools per task; that would be reported, and the analysis would use the pools run, since the bootstrap resamples whole tasks. The total still cannot pass $25.00.
- **Order:** Haiku first, then Luna, one model at a time (`scripts/a48/run_and_watch.py`, settings in its `RUNS`).

## Results (appended 2026-10-29, 21:10 Chile time, after both runs; analysis as registered; nothing above was changed)

### The runs

- **Haiku:** 70 pools (7 tasks, 10 each), 19:56 to 20:13 Chile time (UTC−3), 17.2 minutes. 1,610 calls (700 solvers, 350 deliberators, 560 conversation rounds). None failed, none was retried, and the HTTP client never needed a second attempt. Every call reports Anthropic and service tier "default", and its reported cost equals its tokens at list price. $7.416 as reported ($0.106 a pool).
- **Luna, standard tier:** 120 pools (12 tasks, 10 each), 20:13 to 21:00 Chile time, 46.7 minutes. 2,760 calls (1,200 solvers, 600 deliberators, 960 rounds). None failed or was retried. Every call reports OpenAI and "default", and its reported cost equals its tokens at the standard tier's prices (ratio 1.000 on all 2,760), so no call went to flex. $6.900 as reported ($0.058 a pool).
- **Spend:** smoke $0.280, Haiku $7.416, Luna $6.900: **$14.597 in all**, under Kevin's $25.00. No stop rule fired, and no pool was skipped. Luna's projection from the smoke ($0.032 a pool) was low, as the addendum warned, but its spend stayed under its ceiling ($6.90 against $7.88).
- **Launch:** the solvers' dispatch stamps were 5.4 ms apart on average on Luna (at most 45.7) and 5.7 ms on Haiku (at most 27.2). C's first round went out 5.1 and 5.0 ms after t0 on average. The deliberators went out 1.9 ms (first) and 5.4 ms (last) after the last proposer returned on Luna, and 1.7 and 5.5 ms on Haiku, at most 10.9 ms. So the board waited for its own proposers only. On about half the pools (48% Luna, 53% Haiku) its deliberators were already running while some of solvers 5 to 9 were still working; on the rest, the slowest of the ten was one of the five proposers.
- **The conversation:** every conversation on both models ran all 8 rounds. None came near the board's budget: over 8 rounds C wrote 43% of B's output tokens on Luna and 24% on Haiku, so the 8-round cap, not the budget, ended every conversation. No round was discarded.
  - Luna returned its reasoning on every round, and it was carried on every round of all 120 conversations.
  - Haiku answered 31 of its 560 rounds (all in rounds 4 to 8) with no reasoning at all (zero reasoning tokens), so there was nothing to carry on those. Every reasoning it returned was carried, and 74% of its conversations carried reasoning on every round.
- **The separate recompute** from the raw launch and attempt records gives the same R_CB, R_BV and R_CV to four decimals on both models (`docs/a48_data/recompute_r.json`).
- **Data:**
  - `docs/a48_data/analysis.json`;
  - rows, launches, summaries and the timed attempt records (one per attempt, without response bodies) in `docs/a48_data/{luna,haiku}_*`, and the smoke summaries;
  - the full logs in `runs/a48/luna` and `runs/a48/haiku`.

### Primary: the wait from the raw task, in seconds

| | Pools (tasks) | T_V mean / median (s) | T_B mean / median (s) | T_C mean / median (s) | **R_CB**, conversation / board [95%] | **S_CB**, conversation longer [95%] |
| --- | --- | --- | --- | --- | --- | --- |
| Luna, HILL-12 | 120 (12) | 66.4 / 54.7 | 112.9 / 93.5 | 180.2 / 148.9 | **1.60 [1.43, 1.78]** | 90.8% [82.5, 97.5] |
| Haiku, HILL-7 | 70 (7) | 55.9 / 58.0 | 100.7 / 102.4 | 89.6 / 89.2 | **0.89 [0.79, 1.02]** | 41.4% [17.1, 67.1] |

**By the registered reading, this is the "otherwise" case: mixed, reported model by model.**
- **On Luna, R_CB's interval is above 1.** The evolved board, timed from the raw task, answers faster than one agent reasoning serially: the conversation kept the user waiting 1.60 times as long, and longer on nine pools in ten.
- **On Haiku, the two are not distinguished.** The point estimate favours the conversation (0.89), but the interval reaches 1.02, and the conversation took longer on four pools in ten.

So the speed thesis holds for the architecture evolution produces on Luna, and on Haiku the board's two stages cost about what serial reasoning costs.

### Secondary (registered)

| | R_BV, board / voting [95%] | R_CV, conversation / voting [95%] | T_S, one solo call, mean / median (s) | Proposer stage ends, mean (s) |
| --- | --- | --- | --- | --- |
| Luna | **1.70 [1.64, 1.77]** | 2.71 [2.40, 3.08] | 48.9 / 41.0 | 61.8 |
| Haiku | **1.80 [1.74, 1.86]** | 1.60 [1.43, 1.86] | 36.4 / 32.6 | 51.9 |

- **The division of roles costs time against flat voting.** The board took 1.70 times voting's wait on Luna and 1.80 times on Haiku. Its wait is two stages in a row: the proposers' stage (62 s and 52 s on average) and then the deliberators' (51 s and 49 s). Voting needs only one stage, the slowest of ten solo calls (66 s and 56 s).
- **Voting is the fastest arm on both models,** and the conversation is slower than voting on both (2.71 and 1.60).

**Work (output tokens, reasoning included) and work over span:**

| | Work per pool: V / B / C / S (tokens) | B / V [95%] | C / B [95%] | Work over span: V / B / C (tokens per second of wait) |
| --- | --- | --- | --- | --- |
| Luna | 52,687 / 48,381 / 20,876 / 5,446 | 0.92 [0.89, 0.95] | 0.43 [0.39, 0.47] | 794 / 429 / 116 |
| Haiku | 91,021 / 89,900 / 21,915 / 8,875 | 0.99 [0.93, 1.07] | 0.24 [0.20, 0.31] | 1,629 / 893 / 245 |

The board does as much work as voting (slightly less on Luna) and two to four times the conversation's, but it does it in parallel. Per second of the user's wait, the board gets through 3.7 times as many tokens as the conversation (3.65 on Haiku), and voting 6.9 and 6.7 times.

**Cost as billed, per pool:**
- Luna: voting $0.027, the board $0.030, the conversation $0.014.
- Haiku: voting $0.051, the board $0.053, the conversation $0.027.

**Accuracy on this sample (descriptive; the sample is small):**

| | V, voting | B, the board | C, conversation (final) | S, round 1 | B − V [95%] | B − C [95%] | C − S [95%] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Luna (120) | 40.0% | 71.7% | 55.0% | 22.5% | +31.7 [+15.8, +48.3] | +16.7 [+0.8, +30.8] | +32.5 [+19.2, +46.7] |
| Haiku (70) | 31.4% | 61.4% | 37.1% | 24.3% | +30.0 [+15.7, +42.9] | +24.3 [+2.9, +44.3] | +12.9 [+1.4, +27.1] |

- **On these cells the board is the most accurate arm by a wide margin,** as the reward map and the evolution runs found: it is 30 points above voting on both models. That lies between the cells' shrunk and raw premiums on the reward map: Luna +27 and +38 points, Haiku +26 and +33.
- **The board is also ahead of the conversation,** unlike A46 and A47, where the arms judged posted proposals and were not distinguished. Here every arm solves from the raw task, and the conversation does improve on its own first answer (C − S above zero on both models), but by less than the board.
- The solvers were right 21.2% of the time (Luna) and 21.0% (Haiku), and the deliberators 55.5% and 49.1%.

**C's budget and rounds:**
- Every conversation used all 8 rounds; none reached its budget.
- Output per round fell, but much less than its first round would suggest.
  - Luna, mean tokens: 5,446 in round 1, then 3,876, 2,495, 2,219, 1,847, 1,863, 1,579 and 1,550. Rounds 2 to 8 together wrote 2.83 times round 1, against 1.65 in A47's judging.
  - Haiku: 8,875, then 4,781, 2,120, 1,624, 1,283, 1,131, 1,071 and 1,031. Rounds 2 to 8 wrote 1.47 times round 1, against 0.64 in A47.

**Checks:**
- **Duration is linear in output tokens, at the same speed in every arm** (least squares over answered calls, R² 0.97 to 0.99):
  - Luna: 9.2 to 9.5 s per 1,000 output tokens, with a fixed overhead under half a second (113 to 118 tokens a second);
  - Haiku: 3.9 to 4.0 s per 1,000, with an overhead of 1.6 to 3.1 s (about 240 tokens a second).
  - Input length again got small negative coefficients.
- **Transport:** each model ran on one provider and one tier in all three roles, at the tier's price on every call. The same-provider question does not arise.

### The prediction

The registered prediction was:
- R_CB near 1 on Luna (0.8 to 1.25, interval including 1);
- R_CB below 1 on Haiku (0.65 to 0.85);
- the reading "mixed or not distinguished";
- R_BV above 1 on both (1.4 to 1.6);
- R_CV about 1.4 on Luna and 1.0 to 1.2 on Haiku.

**How it fared:**
- **The reading came out as predicted, "mixed", but the wrong way round.** Luna, predicted not distinguished, came out with the board faster (1.60). Haiku, predicted to favour the conversation, came out not distinguished, with its point estimate in the predicted direction (0.89) but above the predicted range.
- **R_BV was above 1 on both, as predicted,** but larger than predicted (1.70 and 1.80). **R_CV was larger than predicted on both** (2.71 and 1.60).
- **What the prediction got wrong was the conversation's later rounds.** It took A47's proportions, later rounds adding 1.65 times the first round on Luna and 0.64 on Haiku. In fact they added 2.83 and 1.47 times. The later rounds did not shrink in proportion to the shorter, medium-effort first round. On Luna they stayed close to A47's absolute sizes (15,400 tokens over rounds 2 to 8, against 16,400 in A47), which is the case the registration flagged as moving Luna to about 1.4.

### What this means

- **For the speed thesis, the result is mixed.** Timed from the raw task, the role-divided board answered faster than one agent reasoning serially on Luna (1.60 [1.43, 1.78]), and about as fast on Haiku (0.89 [0.79, 1.02]). Both models' boards were also far more accurate than the conversation on these cells (by 17 and 24 points). So on neither model does the board buy its accuracy with a longer wait than serial reasoning. On Luna it is both faster and more accurate.
- **The division of roles has a clear speed cost against flat voting:** 1.70 to 1.80 times voting's wait, because the deliberators cannot start until the proposers are done. Against that, the board was 30 points more accurate than voting on both models, at about the same work and price.
- **Why the models differ:**
  - The board's wait is about the same in both: two stages of 49 to 62 s each on average.
  - The conversation's wait is its first solve plus seven rounds of reconsidering. Luna's later rounds stayed long (about 1,550 to 3,900 tokens each, at 113 to 118 tokens a second), adding 131 s on average after round 1. Haiku's fell to about 1,000 to 1,600 tokens from round 4, and it decodes about twice as fast, so they added only 53 s.
  - So whether the board beats serial reasoning on speed depends on how much a model keeps writing when it reconsiders, not on the board itself.

### Caveats

- **One evening sample** (Thursday, 19:56 to 21:00 Chile time), one model after the other, on a key shared with other work. Each comparison is within a pool launched at one instant, so load that hits all arms alike cancels; load that changed between the Haiku and the Luna runs does not affect either model's ratios.
- **Pool concurrency 8** throughout (88 calls in flight at the start of each pool's wave). A pool run alone could show different overheads.
- **C's budget never bound.** Every conversation stopped at 8 rounds, having written 24% to 43% of the board's output. A conversation allowed more rounds would be slower still; one with fewer rounds would be faster and, judging by its gain over round 1, less accurate. A48 measures the registered 8-round conversation, not the best length.
- **Haiku sometimes answered a late round with no reasoning** (31 of 560 rounds), so those rounds had nothing to carry back.
- **The prompt cache:** on Luna the 10 solvers and C's round 1 send the same prompt at once, and the cache served most of C's later input. Input length did not slow calls (the duration fits), so this should not matter for the times.
- **Small samples for accuracy** (7 and 12 tasks; the bootstrap resamples tasks). These are the cells chosen because the board pays there, so the accuracy gaps are not representative of ARC in general.
- **Two models, one task family.** Haiku's interval for R_CB barely includes 1. A larger Haiku sample could separate it from 1; its point estimate is below 1.

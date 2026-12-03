# A30: the Luna results on a second frontier model, Claude Haiku 5.5 (registered 2026-10-09 at 13:45 EDT, before any call of the reward curve)

Exploratory replication. Kevin's go: 2026-10-09 ("go ahead and run the first two stages"). Alejandro's sign-off on the plan: 2026-10-09 ("Good idea, please go ahead."). It changes no earlier result.

## Why

- Every main result so far uses GPT-6 Luna. The USS team's Gemma 4 31B replication on Cerberos is the open model.
- A29 showed that Claude Haiku 5.5 is usable: no failed calls, solo rate .519 on the 40 screen tasks, 16 of 40 tasks solved only some of the time.
- A second frontier model from a different lab tells us whether the results are Luna's or more general. The paper would then compare three models: Luna, Haiku and Gemma.

## Scope, fixed now

- **A comparison, not a mix.** No group mixes models.
- **Model-relative, by the recipe written for Gemma** (`docs/a16_local_server.md`): Haiku's own reward curve on the same 158 tasks, its own cells by A10's rule, then evolution with A11's settings.
- **Sizes: 10 and 25 agents only.**
  - On Luna the 50-agent runs changed none of the paper's conclusions, and they cost more than the two smaller sizes combined ($1,799 against $1,004).
  - This scope is fixed here, before any Haiku group has run.
  - We make no claim about 50 agents on Haiku.
- **Authorized now:** stage 1 (reward curve at 10 agents, cell confirmation, cells) and stage 2 (evolution at 10 agents).
- **Not yet authorized:** the 25-agent curve and evolution, and the three-role evolution (A28's design). Each needs Kevin's go and its own amendment here before launch.

## Model, request and transport

- **Model:** `anthropic/claude-haiku-5.5` through OpenRouter, on Anthropic's own endpoint.
- **Request, as in the A29 screen:** temperature 1.0, reasoning effort medium, `max_tokens` 32,768. Haiku 5.5 accepts neither `top_p` nor `seed`, so both fields are removed (`--extra-body-json '{"top_p":null,"seed":null}'`).
- **Transport: OpenRouter's Batch API** (`--batch-json`, new in this branch).
  - Each call is sent in a batch pinned to the provider `anthropic` and answered within 24 hours, at about half the token price ($0.05 and $0.25 per million input and output tokens).
  - The request bodies are the ones the synchronous client sends, minus `model` and `provider`, which sit at the batch level. A test checks this.
  - There is no fallback to the synchronous endpoint. A request whose batch fails is a failed call, and the scripts' ordinary single retry applies.
  - Code: `evo_blackboard/agents/batch_client.py`; the send step of the synchronous client is now one method (`_post_payload`) and is otherwise unchanged.
- **Seeds:** the model takes no seed. The seed still fixes which two proposals a deliberator reads in the read-two arm.

## Stage 1: the reward curve at 10 agents, and the cells

1. **Reward curve.** `scripts/a12/curve_n.py --agents 10 --reps 3 --seed 130301` on A10's three task lists (48 + 51 + 59 = 158 tasks), every arm, three pools per task: 19,908 calls.
   - Arms: voting among 10; the 5 + 5 board (read all; read two; verify first; reasons and confidence); the 8 + 2 board; five deliberators with no proposals; five blind solvers.
2. **Cell confirmation.** Every curve task whose in-run Haiku solo rate is in [.05, .50] gets 10 more pools of voting, the 5 + 5 board and the 5 + 5 reasons-and-confidence board (`--reps 10 --arms half_all half_all_prc --skip-blind-grid --seed 130302`): 200 calls per task.
3. **Atlas and cells, by A10's rule** (`scripts/a30/cells.py`), ARC-AGI-1 only:
   - the premium of the reasons-and-confidence board over voting, per task, shrunk toward the mean (tasks with at least 5 pools);
   - HILL-12: the 12 tasks with the largest shrunk premium;
   - NO-REWARD-12: from the tasks with a shrunk premium of at most 0.11, the 12 nearest matches on solo rate.
   - `tests/test_a30_cells.py` applies these functions to Luna's committed A10 rows and gets back Luna's confirmation lists, atlas and cells exactly.

**Endpoints** (`scripts/a30/analyze_stage1.py`; task-clustered bootstrap, 10,000 draws, seed 20261009; ARC-AGI-1 and ARC-AGI-2 never pooled):

- **Primary:** on the ARC-AGI-1 confirmation pools, the 5 + 5 reasons-and-confidence board (deliberators decide) minus voting among 10 is above 0, with the 95% interval's lower end above 0. Luna's value on its independent pools was +13.2 points.
- **Descriptive:**
  - the curve by in-run solo band (0 to 5%, 5 to 50%, over 50%), every arm;
  - the same premium on the ARC-AGI-2 confirmation pools;
  - the task atlas and the two cells, with Luna's for comparison;
  - rank agreement between Haiku's and Luna's solo rates and premiums on the tasks both have;
  - tokens, cost and batch turnaround.
- **Predictions, recorded but not tested:** the primary is met; the board has no premium over voting on the tasks Haiku solves more than half the time.
- **What could go wrong:** the 158 tasks were chosen on Luna's difficulty, and Haiku is the stronger solver. It may have too few middle-range tasks for the cell rule, which needs 24 ARC-AGI-1 tasks with a shrunk premium, 12 of them flat.

## The gate between stage 1 and stage 2

Stage 2 is launched only if both hold:

- the cell rule can be applied to Haiku's atlas;
- an amendment to this file, committed before launch, fixes the eight-seed thresholds from A11's simulation run on Haiku's own cells, and the simulated power of the adoption test at Haiku's measured HILL premium is at least .50.

Otherwise stage 2 is not launched and the decision goes back to Kevin.

## Stage 2: evolution at 10 agents (outline; thresholds are fixed in the amendment)

- `scripts/group_structure_evolution.py` with A11's settings: `--initial voters --ranking current_generation`, population 12, 8 generations, 12 tasks per generation, one pool per task, ten calls per group, `max_tokens` 32,768.
- Seeds 105001 to 105008 on both cells (16 runs), selection and random-parent control in lockstep on shared pools.
- Endpoints, A11's: adoption D (primary) and accuracy C, read with the eight-seed rule. D must reach the 95th percentile of the eight-seed mean under the simulated null and be positive in at least 5 of 8 seeds. Luna's threshold was 0.16.
- Analysis: `scripts/a11/analyze_a11.py`, unchanged.

## Differences from the Luna protocol, stated now

1. The transport is the Batch API. Luna's calls were synchronous.
2. The 10-agent curve is run with `scripts/a12/curve_n.py`, as specified for Gemma, and not with A10's original script. The arms are the same; the row names differ.
3. There is no solo calibration step. The 158 tasks are Luna's by design, and difficulty is measured in-run.
4. Temperature 1.0 is sent explicitly. Luna ignores the setting.

## Cost and stop rules

| Step | Calls | Projected (batch prices) | Ceiling |
| --- | --- | --- | --- |
| Smoke test (2 tasks, 1 pool) | 84 | $0.15 | $1 |
| Reward curve | 19,908 | $42 | $60 |
| Cell confirmation | 200 per task | $28 if 64 tasks, as for Luna | $40 |
| Evolution, 16 runs | about 69,000 | $143 | $190 |

- **Ceilings are on this replication's own spending.** The key is shared with another experiment, so spending is read from the batch ledger each run writes (the cost every finished batch reports, plus $0.003 for each request still in a batch), not from the key's usage.
- **Balance floor:** the runs stop if the account balance falls below $60.
- **A stop ends the runs.** Batches already submitted still finish and are billed; the allowance covers them.
- **Failed calls:** counted and reported per list. A list with more than 10% failed calls after retry is not analyzed.
- **Watcher:** `scripts/a30/run_and_watch.py <step> --detach` runs in its own session, logs every minute and writes `runs/a30/watch_<step>.done`.

## Checks before launch

- Offline tests: 24 new (the batch client against a stand-in for the batch endpoint; the rules against Luna's rows; the analysis on fake runs). The full suite passes.
- A live smoke test through the batch path, reported below before the curve launches.

## Launch commands (from the worktree root)

```
python scripts/a30/run_and_watch.py smoke --detach
python scripts/a30/run_and_watch.py curve --detach
python scripts/a30/cells.py confirm
python scripts/a30/run_and_watch.py confirm --detach
python scripts/a30/cells.py atlas && python scripts/a30/cells.py cells
python scripts/a30/analyze_stage1.py --out docs/a30_data/analysis_stage1.json
```

## Amendment 1 (2026-10-09, 14:26 EDT; before any call of the reward curve, while the smoke test's first batch was still in progress)

The smoke test's first batch (20 proposals, submitted 13:42) was still in progress at OpenRouter after 45 minutes. Wednesday's probe of 4 requests took 6.5 minutes. A reward-curve list needs three batch waves in a row and an evolution run sixteen, so a run may have to stay alive for many hours. Two changes follow. Neither changes a request, an arm or an analysis.

- **Answer cache and recovery** (`cache` in `--batch-json`; `evo_blackboard/agents/batch_client.py`).
  - Every answer is written to disk under a key made of the model, the call's seed and the request body. The scripts give every call its own seed, so each call has its own key even though Haiku's request bodies carry no seed.
  - Each submitted batch leaves a file mapping its request ids to those keys.
  - If a run is stopped, `run_and_watch.py <step> --detach --resume` first collects the batches the stopped run had submitted (OpenRouter keeps results for 30 days), then runs the same commands again. Answers already paid for are reused and only the missing calls are sent.
  - The stored answer keeps what the scripts read (the message content, the finish reasons and the usage) and drops the model's reasoning text, which no run has ever stored.
  - Four more offline tests cover this (28 new tests in all).
- **Concurrency 5,000 per list**, so each phase of a list goes out as one wave of batches and not two. Batches stay at 1,000 requests at most.

The smoke run itself started before this amendment and runs the client without the cache. Its result is reported below before the curve launches, as registered.

## Amendment 2 (2026-10-09, 14:58 EDT; before any call of the reward curve)

**The curve is launched before the smoke test has finished.** This departs from the order registered above.

- **Why.** The smoke test's first batch (20 proposals) was still in progress after 75 minutes, with none completed. Neither Anthropic's nor OpenRouter's status page reports an incident. The account's own batch history shows such waits are ordinary for the service:

  | Date | Model | Requests | Time to finish |
  | --- | --- | --- | --- |
  | 2026-09-08 | GPT-5.6 Luna | 20 | 16 minutes |
  | 2026-09-08 | GPT-5.6 Luna | 300 | 5.9 hours |
  | 2026-10-07 | Claude Haiku 5.5 | 4 | 6.5 minutes |
  | 2026-10-09 | Claude Haiku 5.5 | 20 | over 75 minutes, still running |

  A smoke test of three waves in a row could take most of a day.
- **Why the check is still covered.**
  - The same request shape ran live through the same endpoint on 2026-10-07 (A29's addendum): 4 answers, all parsed and scored.
  - The smoke test's batch was accepted through this client, and the client reads its status correctly.
  - With the answer cache and recovery of Amendment 1, a fault on our side cannot lose answers that have been paid for.
  - **A circuit breaker, added here.** Once at least 200 requests have come back, if more than 20% of them carried no answer (an error, a missing result or empty content), nothing more is sent. A fault that the proposal wave shows therefore cannot be paid for again in the deliberation wave. Two more offline tests cover it (30 new tests in all).
- **The smoke run continues**, and its result is reported below when it ends.
- **Time.** Stage 1 may take a day or more. An evolution run has sixteen waves in a row. Whether the evolution stays on the batch service or is run at full price for speed is Kevin's decision and is not made here.

## Amendment 3 (2026-10-09, 16:52 EDT; the curve's first wave was still in progress and no answer had been read)

- **Status.** Two hours after submission none of the curve's six batches had finished. The smoke test's batch of 20 had been in progress for over three hours. No request has failed.
- **Change: the blind-grid calls are sent now.** `curve_n.py` asks for its blind-grid answers last, after the deliberation wave, although they depend on nothing. `scripts/a30/prewarm_blind_grid.py` makes exactly those calls now (the same prompt, schema, seed rule and settings), through the same batch client, into each list's answer cache. When `curve_n.py` reaches that phase it finds the answers and sends nothing.
- **What does not change:** no call is added, removed or altered, and the cost is the same. A list now needs two waves in a row and not three.
- **The same idea for the evolution, noted now for stage 2:** a run's proposal pools for all eight generations depend only on the tasks and the seed, so they can be sent in one wave before the run starts. An evolution run would then need eight waves in a row and not sixteen. This will be fixed in the stage-2 amendment.

## Amendment 4 (2026-10-09, 17:56 EDT; before any 25-agent call): the reward curve at 25 agents

Kevin's go for this step: 2026-10-09 ("You can."). No batch of the 10-agent curve had finished and no Haiku answer had been read. The 25-agent curve depends on nothing in flight, so it is submitted now to use the wait.

- **Design, as Luna's A12:** `scripts/a12/curve_n.py --agents 25 --reps 3 --seed 130311` on the same three task lists (158 tasks), every arm, three pools per task: 48,348 calls.
  - Arms at 25: voting among 25; 13 propose and 12 deliberate (read all; read two; verify first; reasons and confidence); 20 propose and 5 deliberate; 12 deliberators with no proposals; 12 blind solvers.
- **Endpoints** (`scripts/a30/analyze_stage1.py --sizes`; task-clustered bootstrap with tasks resampled jointly for the two sizes, 10,000 draws, seed 20261009; sources never pooled). All descriptive, as Luna's size comparison was:
  - each arm's premium over voting at 25 agents, by the task's in-run solo band on the 10-agent curve;
  - the change in premium from 10 to 25 agents on the same tasks. Luna's change for the best board on ARC-AGI-1 was +4.7 points [−1.0, +10.4].
- **Sending each phase as one wave** (`--defer-waves`, new and opt-in). A phase here has up to 11,505 calls, more than one process can hold a thread for. With the flag, `curve_n.py` first queues every call of a phase from a single thread, waits for the batches, and then runs its usual pool, which finds every answer in the cache. The calls and the records are the same (test). The blind-grid calls are sent at launch by `prewarm_blind_grid.py`, as in Amendment 3.
- **Cost and stop rules:** projected $109 at batch prices; ceiling $150 on this step's own batch ledgers; balance floor $60.
- **The 25-agent evolution is not authorized by this amendment.**

## Correction (2026-10-09, 18:54 EDT): the time in the title

The title gives the registration time as 13:45 EDT. That was an estimate and it is wrong. The registration commit is `7e0730c` at 13:41:47, 22 seconds before the smoke test's launch (13:42:09) and 77 minutes before the first call of the reward curve (14:58:45). The title is left as written.

## Smoke test, first wave (2026-10-10, 03:42 EDT; no batch of either reward curve had finished)

The smoke test's first batch finished at 03:40 on 2026-10-10, **838 minutes (14 hours) after it was submitted**.

- **Delivery:** 20 of 20 requests answered, none failed, none missing. Each answer reached the call that had asked for it, and the run went on to submit its second wave (54 deliberations) 17 seconds later.
- **Answers:** all 20 parsed, each with a grid, reasons and a confidence level. 18 of 20 are correct (10 of 10 on the easy task, 8 of 10 on the other). No length-outs; the longest answer used 12,949 output tokens of the 32,768 allowed.
- **Cost:** $0.0255 for the batch (56,400 input and 90,767 output tokens), which is the batch price exactly: $0.0013 a call.
- **What it shows:** the batch path works end to end with this client. The wait is the service's queue.
- The smoke run started before Amendment 1 and has two more waves to go. Its remaining waves are reported when they end. These answers are not part of the curve.

## Amendment 5 (2026-10-10, 03:44 EDT; no batch of either reward curve had finished)

**The confirmation pools are submitted as soon as the 10-agent curve's proposals are back,** without waiting for the curve's deliberation wave. A batch wave is taking about 14 hours (the smoke test's first wave), so this saves most of a day.

- **Why the rule allows it.** The confirmation list is every curve task whose in-run solo rate is in [.05, .50]. The solo rate is read from the proposals alone. No board result enters the rule, and none will have been seen when the list is fixed.
- **How.** `python scripts/a30/cells.py confirm --from-calls` counts each pool's correct proposals from the curve's call records, exactly as `curve_n.py` counts them for its rows, and refuses if any proposal is missing. A test checks that the lists are the same as from the finished rows.
- **Also:** the confirmation step now sends each of its two phases as one wave (`--defer-waves`, as in Amendment 4).
- **Nothing else changes:** the same tasks rule, pools, arms, seed and analysis.

## Amendment 6 (2026-10-10, 04:41 EDT; the 10-agent curve's proposals were arriving and no board answer had been read)

**What happened.** The first curve batches came back after about 800 minutes. Of 3,770 proposals returned, 6 had reached the token cap while reasoning and were empty. The scripts retry such a call once with a new seed, as in every Luna run. Here each retry went out as its own small batch, at the back of a queue that is 13 hours long, and its list could not start its second wave until that batch returned. A handful of retries would have cost each list another day at every wave.

**Two changes to the transport.** Neither changes a request, a retry rule, an arm or an analysis.

- **Stragglers are sent synchronously.** When everything waiting to be sent amounts to at most 200 requests, those requests go through the ordinary synchronous endpoint, pinned to the same provider, with the same request bodies, at full price. A wave of more than 200 goes out as batches, as before. This replaces the statement above that there is no fallback to the synchronous endpoint: there is now one, for stragglers only. At about half a cent a call the cost is cents per wave.
- **A restarted run adopts the batches already in the queue.** The lists are restarted to pick up the first change. A restarted list reads which batches the earlier run submitted and has not collected, waits for them, and sends none of their calls again. Batches of 200 requests or fewer are not waited for; their calls are sent as stragglers.

Five more offline tests cover both (the full suite passes). The 10-agent lists now also send each phase as one wave from one thread, as the 25-agent lists do.

## Results, part 1: the reward curve at 10 agents (added 2026-10-10 at 05:32 EDT; nothing above was changed)

The registered primary is read on the confirmation pools, which are not back yet. This part is the curve itself, which is descriptive.

- **Run:** the three lists finished at 05:31 on 2026-10-10, about fourteen and a half hours after submission. 19,908 calls on 158 tasks, three pools each.
- **Failed calls:** 13 after retry (3 on the hard ARC-AGI-1 list, none on the middle list, 10 on ARC-AGI-2), all of them answers that reached the token cap. That is 0.07% of calls. 79 calls reached the cap on their first attempt; 66 of them succeeded on the retry and 13 did not.
- **Cost:** $43.78 by the batch ledgers, against $42 projected. The stop rules never fired.
- **Outputs:** `docs/a30_data/` holds each list's rows, summary and batch ledger, and `analysis_stage1.json`.

**The board against voting among 10** (5 + 5 reasons-and-confidence board, deliberators decide; percentage points; task-clustered 95% intervals; bands by each model's own in-run solo rate). Luna's column is recomputed here from its committed A10 rows by the same script.

| Tasks | Haiku: tasks | Haiku: voting | Haiku: board minus voting | Luna: tasks | Luna: voting | Luna: board minus voting |
| --- | --- | --- | --- | --- | --- | --- |
| ARC-AGI-1, all | 99 | 64.0 | +1.7 [−1.4, +5.1] | 99 | 58.9 | +6.1 [+2.0, +10.4] |
| ARC-AGI-1, solo 5 to 50% | 24 | 41.7 | +8.3 [−2.8, +20.8] | 37 | 46.9 | +15.3 [+5.4, +26.1] |
| ARC-AGI-1, solo over 50% | 54 | 98.8 | −0.6 [−3.1, +1.8] | 41 | 99.2 | 0.0 [−2.4, +2.4] |
| ARC-AGI-2, all | 59 | 28.8 | +3.4 [−0.6, +8.5] | 59 | 24.9 | +8.5 [+1.7, +15.8] |
| ARC-AGI-2, solo 5 to 50% | 15 | 60.0 | +4.4 [−6.7, +20.0] | 27 | 39.5 | +17.3 [+2.5, +30.9] |

- **Solo rate:** Haiku solves 50.8% of single attempts on the ARC-AGI-1 tasks and 18.4% on ARC-AGI-2.
- **Same shape as Luna, about half the size, and not established on the curve alone.** The board's premium sits in the middle band and is absent where Haiku already solves a task more than half the time. In no band does the interval exclude zero.
- **Fewer middle tasks.** Haiku has 24 ARC-AGI-1 tasks in the 5 to 50% band where Luna had 37, and 15 on ARC-AGI-2 where Luna had 27. The tasks were chosen on Luna's difficulty.
- **Other arms, ARC-AGI-1 middle band:** the plain 5 + 5 board +4.2 [−9.7, +18.1]; verify first +4.2; read two +1.4; 8 + 2 0.0; five deliberators with no proposals 0.0; five blind solvers −2.8.
- **On the easy tasks** the 8 + 2 board, the no-proposal deliberators and the blind solvers are below voting (−4.3, −4.9 and −5.6, each interval below zero). Luna showed no such loss there.
- **Recorded prediction 2** (no premium on tasks solved more than half the time): held. Prediction 1 (the primary) waits for the confirmation pools.
- These curve values come from the same pools that placed each task in its band, which flatters the middle band, as A10 noted for Luna. The confirmation pools are the independent estimate.

## Results, part 2: the reward curve at 25 agents (added 2026-10-10 at 06:41 EDT; nothing above was changed)

- **Run:** the three lists finished at 06:40 on 2026-10-10, about twelve and three quarter hours after submission. 48,348 calls on the same 158 tasks, three pools each.
- **Failed calls:** 39 after retry (0.08%), all answers that reached the token cap: 7 on the hard ARC-AGI-1 list, none on the middle list, 32 on ARC-AGI-2.
- **Cost:** $109.69 by the batch ledgers, against $109 projected. The stop rules never fired.
- **Outputs:** `docs/a30_data/curve25_*` (rows, summaries, ledgers) and `analysis_sizes.json`.

**The board against voting, 25 agents and 10** (13 + 12 and 5 + 5 reasons-and-confidence boards, deliberators decide; percentage points; task-clustered 95% intervals; bands by Haiku's in-run solo rate on the 10-agent curve; tasks resampled jointly for the change).

| Tasks | Voting among 25 | Board minus voting, 25 agents | Board minus voting, 10 agents | Change from 10 to 25 |
| --- | --- | --- | --- | --- |
| ARC-AGI-1, all (99) | 64.6 | +3.0 [−0.7, +6.4] | +1.7 | +1.4 [−3.4, +5.7] |
| ARC-AGI-1, solo 5 to 50% (24) | 44.4 | +5.6 [−9.7, +18.1] | +8.3 | −2.8 [−19.4, +12.5] |
| ARC-AGI-1, solo over 50% (54) | 98.8 | +1.2 [0.0, +3.1] | −0.6 | +1.8 [−1.2, +5.6] |
| ARC-AGI-1, solo 0 to 5% (21) | 0.0 | +4.8 [0.0, +9.5] | 0.0 | +4.8 [0.0, +9.5] |
| ARC-AGI-2, all (59) | 31.1 | +4.0 [−1.1, +9.6] | +3.4 | +0.6 [−5.7, +6.8] |
| ARC-AGI-2, solo 5 to 50% (15) | 62.2 | +11.1 [−4.4, +26.7] | +4.4 | +6.7 [−13.3, +24.4] |

- **No detectable change with size.** No change from 10 to 25 agents has an interval that excludes zero for this board. Luna's change on ARC-AGI-1 was +4.7 [−1.0, +10.4], also not established.
- **The board's premium at 25 agents is again positive in every row and established in none.**
- **One arm stands out, post hoc:** the read-two board on ARC-AGI-2 gained from 10 to 25 agents (+4.0 [+0.6, +7.9] over all tasks; +15.6 [+6.7, +26.7] in the middle band). With seven arms and several bands, one such interval is expected by chance.
- **The hard tail on ARC-AGI-1:** at 25 agents the board solved 4.8% of pools on the 21 tasks Haiku almost never solves alone, and voting none.

## Results, part 3: the confirmation pools, the registered test, the cells and the gate (added 2026-10-10 at 06:52 EDT; nothing above was changed)

- **Run:** the confirmation step finished at 06:48 on 2026-10-10, two hours after submission. 39 tasks, 10 pools each, 7,800 calls. No failed calls after retry (3 capped answers, all recovered).
- **Cost:** $19.78 by the batch ledgers, against $16 projected for 39 tasks.
- **Stage 1 in all:** $63.56 for the 10-agent curve and confirmation, plus $0.10 for the smoke test. The 25-agent curve cost $109.69.
- **Outputs:** `docs/a30_data/` (confirmation rows and summaries, `task_atlas.json`, `analysis_stage1.json`, `sim_stage2.json`); the cells in `scripts/a30/split_hill12.json` and `split_noreward12.json`.

### The registered test

**Primary: not met.** On the ARC-AGI-1 confirmation pools (24 tasks, 240 pools), the 5 + 5 reasons-and-confidence board beats voting among 10 by **+1.7 points [−6.7, +9.6]**. Luna's value on its confirmation pools was +13.2 [+5.9, +20.8].

| Confirmation pools | Tasks | Solo | Voting among 10 | Board | Board minus voting | Luna: board minus voting |
| --- | --- | --- | --- | --- | --- | --- |
| ARC-AGI-1 | 24 | 25.1 | 44.6 | 46.2 | +1.7 [−6.7, +9.6] | +13.2 [+5.9, +20.8] (37 tasks) |
| ARC-AGI-2 | 15 | 30.1 | 50.7 | 68.0 | **+17.3 [+3.3, +30.0]** | +8.5 [−1.8, +18.5] (27 tasks) |

- **The board's premium for Haiku is on ARC-AGI-2, not on ARC-AGI-1.** On its ARC-AGI-2 middle tasks the board beats voting by 17 points, with the interval above zero. The plain 5 + 5 board is +12.7 [+3.3, +24.0] there. This is the reverse of Luna, whose established premium was on ARC-AGI-1.
- **Recorded prediction 1** (the primary is met): **did not hold.** Prediction 2 held (part 1).
- **Rank agreement with Luna:** per-task solo rates agree (Spearman .73 on both benchmarks). Per-task premiums do not (.07 on the 14 ARC-AGI-1 tasks and .06 on the 10 ARC-AGI-2 tasks with at least 5 pools in both atlases).

### The atlas and the cells (A10's rule, ARC-AGI-1)

- **Atlas:** 24 ARC-AGI-1 tasks have a shrunk premium. Their mean premium is +3.2 points and the between-task spread is small (SD .062), so the shrunk premiums run only from −.03 to +.08.
- **The rule could be applied.** HILL-12: mean solo .19, voting .29, board .44, mean shrunk premium **+.051**. NO-REWARD-12: solo .31, voting .59, board .50, mean shrunk premium +.013.
- Luna's HILL-12 had a mean shrunk premium of +.271. Haiku's hill on ARC-AGI-1 is a fifth of that.

### The gate: stage 2 is not launched

- A11's simulation on Haiku's own cells (`scripts/a30/sim_stage2.py`, 4,000 simulated seeds): the eight-seed threshold for the adoption measure D would be 0.173, and **the power of the test at Haiku's measured HILL premium is .17** (.10 at half).
- The registered gate needs .50. **Stage 2 on these cells is not launched, and the decision goes back to Kevin.**
- The same script on Luna's cells gives a threshold of .146 and power .89 and .56, against A11's published .16, .88 and .58.

### Not registered: where an evolution test on Haiku would have power

- Applying A10's cell rule to the 15 ARC-AGI-2 tasks with cells of 7: HILL-7 has a mean shrunk premium of +.257 (voting .30, board .63), close to Luna's HILL-12; NO-REWARD-7 has +.029 (voting .71, board .67).
- A11's simulation on those cells, with two pools per task in each generation (14 pools a generation, against A11's 12): threshold 0.155, power .90 at the measured premium and .62 at half.
- This would be a different stage 2 from the one registered: ARC-AGI-2 cells of 7, chosen after the stage 1 results were read. It needs Kevin's decision and its own amendment before any call.

## Amendment 7 (2026-10-10, 09:42 EDT; before any evolution call): stage 2 on Haiku's ARC-AGI-2 cells

Kevin's decisions, 2026-10-10: "I recommend ARC-AGI-2." and, after a corrected price, "Let's do the two pools per task on batch."

**What this replaces.** Stage 2 as registered (evolution on ARC-AGI-1 cells) is not run: its gate failed (part 3). This amendment registers a different stage 2. **It was chosen after the stage 1 results were read,** because they showed that Haiku's board premium is on ARC-AGI-2. It is a test of whether evolution finds the board where Haiku's own reward map says it pays; it is not the test first registered.

### Design

- **Cells, by A10's rule with cells of 7, on Haiku's ARC-AGI-2 atlas** (15 tasks with a shrunk premium, from the curve and confirmation pools; `python scripts/a30/cells.py cells --source arc2 --size 7`):
  - **HILL-7** (`scripts/a30/split_arc2_hill7.json`): the 7 tasks with the largest shrunk premium. Mean solo .20, voting .30, board .63, mean shrunk premium +.257.
  - **NO-REWARD-7** (`split_arc2_noreward7.json`): from the tasks with a shrunk premium of at most 0.11, the 7 nearest matches on solo rate. Mean solo .38, voting .71, board .67, mean shrunk premium +.029.
- **Evolution, A11's settings:** `scripts/group_structure_evolution.py --initial voters --ranking current_generation`, population 12, 8 generations, ten calls per group, `max_tokens` 32,768, selection and random-parent control in lockstep on shared pools. Seeds 105001 to 105008 on both cells: 16 runs.
- **Two pools per task in each generation** (`--reps-per-task 2`), so a generation has 14 pools. A11 had 12 tasks and one pool each.
- **Fresh pools.** Every pool is drawn anew by the evolution runs. No answer from the curve or the confirmation pools is reused.
- **Model, request and transport** as above (Amendments 1 to 6). A run's proposal pools for all eight generations are queued at the start as one wave, and each generation's deliberations as one wave, so a run needs nine waits in a row.

### Endpoints (A11's, read with `scripts/a11/analyze_a11.py`, unchanged)

- **Primary, adoption D:** per seed, the selection arm's share of groups with a board minus the control's, averaged over generations 1 to 7, on HILL-7 minus the same on NO-REWARD-7. **Met if the mean over the eight seeds is at least 0.1652 and D is positive in at least 5 of 8 seeds.**
- **Secondary, accuracy C:** the same contrast for accuracy. Met if the mean is at least 0.0102 and C is positive in at least 5 of 8 seeds.
- **Descriptive:** the final board share by cell, the count of seeds that withhold the board on NO-REWARD-7 (A11's definition), and the same-generation board minus voting accuracy by cell.
- **Where the thresholds come from:** A11's simulation on these cells (`scripts/a30/sim_stage2.py --source arc2 --size 7 --reps 2`, 4,000 simulated seeds; `docs/a30_data/sim_stage2_arc2_cells7_reps2.json`). Each threshold is the 95th percentile of the eight-seed mean with HILL flattened. Simulated false-positive rate of the D rule: .044. Power: .89 at the measured premium, .60 at half of it.
- **Command:** `python scripts/a11/analyze_a11.py --runs-root runs/a30/evo10_r2 --seeds 105001 105002 105003 105004 105005 105006 105007 105008 --d-threshold 0.1652 --c-threshold 0.0102 --min-positive 5`. The whole pipeline was run offline on 16 fake runs before launch.

### What to keep in mind when reading the result

- **The benchmark and the cells were chosen from the data that showed the premium.** HILL-7 is the top 7 of 15 tasks, so its true premium is probably below the measured one. The shrunk estimates and the power at half the premium are the guard against that. The evolution's pools are new.
- **The comparison with Luna is no longer like for like:** Luna's cells are on ARC-AGI-1, with 12 tasks each. What is compared is whether each model's evolution adopts the board on that model's own hill and not on its own flat cell.
- **Predictions, recorded before the run:** the primary is met; on NO-REWARD-7 the selection arm's board share is not above the control's.

### Cost and stop rules

- **Projected:** about $218 at batch prices (about 80,800 calls at the $0.0027 a call that Haiku's ARC-AGI-2 answers have cost). An earlier figure of $167 given to Kevin was scaled from Luna's bill and was too low; he chose this design with the corrected price.
- **Ceiling:** $270 of this step's own spending, read from the batch ledgers. **Balance floor:** $60.
- **Launch:** `python scripts/a30/run_and_watch.py evo_r2 --detach`.

## Amendment 8 (2026-10-10, 11:47 EDT; stage 2 in progress, 115 of 128 generations done): the stage 2 ceiling is raised to $300

- **Why.** Stage 2 has cost more per answer than projected ($0.0031 against $0.0027): boards spread through the populations, which means more deliberation calls, and retried calls go through the synchronous endpoint at full price. With $222.36 spent and about 11,700 calls in flight, the total was heading for $265 to $275, around the $270 ceiling, with ten runs one or two generations from the end.
- **Kevin's decision, 2026-10-10:** "You may go up to $300."
- **How.** The runs are untouched. The watcher that held the $270 ceiling is replaced by one that reads the same ledgers and applies $300 (`run_and_watch.py evo_r2 --attach --ceiling 300`). The balance floor stays at $60.
- **An interim look.** While checking progress at 11:44 I printed the number of groups with a board in each generation of each run. No endpoint was computed, and nothing in the design, the analysis or the thresholds was changed after it.

## Results, part 4: the evolution on Haiku's ARC-AGI-2 cells (added 2026-10-10 at 13:39 EDT; nothing above was changed)

- **Run:** 16 runs (8 seeds on each cell), 8 generations each, launched 09:42:41 and finished 13:37:54 on 2026-10-10: 3 hours 55 minutes. 87,066 calls. No failed calls after retry (18 retried), and every generation reconciled.
- **Cost:** $271.89 by the batch ledgers, against $218 projected. The ceiling was raised from $270 to $300 during the run (Amendment 8); under the first ceiling the last three runs would have been stopped one generation short.
- **Outputs:** `docs/a30_data/evo10_r2/` holds each run's generation records, manifest, summary and batch ledger, and `analysis_stage2.json` (the registered command's output).

### Registered endpoints

**Primary, adoption D: met.** The mean over the eight seeds is **+0.289** against a threshold of 0.165, and D is positive in **7 of 8** seeds.

**Secondary, accuracy C: met.** Mean **+0.101** against a threshold of 0.010, positive in 7 of 8 seeds.

| Seed | D | C | Boards of 12 by generation, selection, HILL-7 | Boards of 12 by generation, selection, NO-REWARD-7 | Control (the same on both cells) | Withholds |
| --- | --- | --- | --- | --- | --- | --- |
| 105001 | +.202 | +.103 | 0, 2, 4, 12, 10, 12, 12, 12 | 0, 2, 1, 2, 6, 12, 12, 12 | 0, 0, 0, 2, 5, 2, 1, 5 | no |
| 105002 | +.595 | +.200 | 0, 2, 7, 11, 12, 11, 12, 11 | 0, 2, 5, 2, 4, 1, 0, 2 | 0, 0, 0, 1, 4, 0, 1, 0 | yes |
| 105003 | +.321 | −.008 | 0, 0, 2, 6, 12, 12, 12, 12 | 0, 0, 2, 3, 1, 3, 8, 12 | 0, 1, 2, 5, 6, 11, 10, 11 | yes |
| 105004 | +.274 | +.089 | 0, 0, 1, 4, 12, 12, 12, 12 | 0, 0, 1, 4, 3, 9, 3, 10 | 0, 1, 1, 0, 0, 0, 2, 2 | no |
| 105005 | +.286 | +.103 | 0, 0, 1, 1, 3, 9, 12, 12 | 0, 0, 1, 1, 1, 2, 6, 3 | 0, 0, 1, 2, 3, 2, 2, 1 | yes |
| 105006 | −.083 | +.126 | 0, 1, 2, 7, 12, 12, 12, 12 | 0, 1, 4, 12, 12, 12, 12, 12 | 0, 1, 1, 1, 1, 1, 1, 1 | no |
| 105007 | +.536 | +.046 | 0, 1, 3, 8, 12, 12, 12, 12 | 0, 1, 3, 1, 0, 1, 6, 3 | 0, 0, 2, 3, 5, 11, 11, 11 | yes |
| 105008 | +.179 | +.147 | 0, 0, 2, 7, 12, 11, 12, 12 | 0, 0, 2, 2, 4, 11, 10, 12 | 0, 0, 0, 3, 0, 2, 3, 5 | no |

### By cell (descriptive; seed bootstrap, 10,000 draws)

| | HILL-7 | NO-REWARD-7 |
| --- | --- | --- |
| Selection minus control, share of groups with a board, generations 1 to 7 | **+.45 [+.31, +.58]**, positive in 8 of 8 seeds | +.16 [−.05, +.38], positive in 6 of 8 |
| Selection minus control, accuracy, generations 1 to 7 | +11.3 points [+6.3, +15.7] | +1.2 points [−0.3, +3.0] |
| Final share of boards under selection, mean of seeds | .99 | .69 |
| Board minus voting accuracy in the same generation, mean of seeds | +24 points | +4 points |
| Mean accuracy, generations 1 to 7: selection / control | .47 / .35 | .67 / .66 |

- **Where the board pays, selection took every population to boards.** On HILL-7 the selection arm reached 12 of 12 boards in all eight seeds, by generation 3 to 6, and stayed there. The control drifted to an average of 4.5.
- **Where it does not pay, selection is not distinguishable from drift.** On NO-REWARD-7 the selection arm's board share is above the control's by .16, with an interval that includes zero. By the last generation boards held 10 or more of the 12 places in five seeds and 3 or fewer in three.
- **Withholding** (A11's definition): 4 of 8 seeds.
- **Luna's A11, for comparison** (eight seeds, its own ARC-AGI-1 cells): D +.205 (6 of 8), C +.062 (6 of 8), 3 of 8 seeds withholding; by cell, +.35 on its HILL and +.14 on its NO-REWARD.

### The recorded predictions

1. **The primary is met: held.**
2. **On NO-REWARD-7 the selection arm's board share is not above the control's: held, but not cleanly.** The interval includes zero; the estimate (+.16) and 6 of 8 seeds lean positive. Boards were slightly better than voting there in the same generation (+4 points), so the cell was not quite flat.

### Reading, with the limits stated in Amendment 7

- On Haiku's own reward map, evolution adopts the board where it pays and does not clearly adopt it where it does not. That is the paper's central result, on a second model from a different lab.
- The test was moved to ARC-AGI-2 after stage 1 showed where Haiku's premium is, and the cells were cut from the data that showed it. The evolution's pools were new, and on them boards beat voting by 24 points in the same generation on HILL-7. The curve and confirmation pools had given +33 raw and +26 after shrinkage, so the hill held up on fresh pools.
- The two models' cells are on different benchmarks, with 7 and 12 tasks. What agrees is the pattern relative to each model's own hill and flat cell.

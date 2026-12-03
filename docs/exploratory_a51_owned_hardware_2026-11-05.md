# A51: does the board's speed hold on GPUs we own? Gemma 4 31B on Cerberos (registered 2026-11-05, before any call)

Exploratory. Kevin's go, 2026-11-05: "Yes, build it", for the package Alejandro asked for on 2026-11-05 ("Please send me the scripts, registration and offline tests when they are ready; we can use the first measurement to size the main run"). There is no API spend: everything runs on Cerberos, and only when Alejandro launches it. It changes no earlier result.

## Why

Every timed result so far (A47 to A50, and the post hoc stopping rules in `docs/exploratory_timing_stop_rules_posthoc_2026-11-02.md`) comes from commercial APIs. There, five calls sent at once run on the provider's spare hardware, so running them in parallel costs nothing in speed. On our own GPUs the board's calls share one GPU. Two questions follow:

1. **Does the board's lead at its finish (A50) hold when its calls share a GPU?**
2. **What does the board cost when the GPU is busy?** The board writes about four times the conversation's tokens in the same time (A50: 39,000 against 9,700 on Luna, 63,000 against 14,500 on Haiku). When tasks queue, total work rather than the slowest call should set the pace.

If both answers come out as expected, the paper's speed claim gets its boundary: parallel agents turn idle hardware into speed, and the advantage turns into a cost in throughput as hardware gets scarce.

## Step 1: how much one GPU slows each answer (about 1.5 GPU-hours)

- **Engine:** October's durable benchmark, unchanged (`scripts/cerberos/durable_bench.py`, `run_durable_bench.py`; `docs/cerberos_single_gpu_benchmark_2026-10-19.md`). Every request and response is checkpointed. There is no transport timeout and no retry, and in-flight calls drain at the end.
- **Condition:** October's exactly. `scripts/a51/prepare.py` builds a fresh root from October's root, so it has:
  - the same weights (`google/gemma-4-31b-it`, BF16, revision `842da379`), vLLM build and server flags (max-num-seqs 64, context 86,016, prefix caching, the gemma4 reasoning parser, xgrammar outside the reasoning);
  - the same 40-task ARC-AGI-1 screen pool and proposer prompts, thinking on, temperature and top_p 1, and 32,768 output tokens.
- **Levels:** 1, 5 and 10 requests in flight, rising, with 120 s of warmup and 600 s of measurement each. October started at 8, so it cannot say what one request alone gets. Seed 151001 (October used 136001, so no request repeats).
- **Measures** (`scripts/a51/slowdown.py`):
  - the server's own generated tokens a second (throughput);
  - its mean count of running requests;
  - the speed per stream (throughput / running);
  - **the slowdown s(n) = speed per stream at 1 / speed per stream at n,** at n = 5 and 10.
  - October's levels (8 to 64) are shown beside them for comparison: another day, another seed, descriptive only.
  - As a check, the median rate of the calls that started and ended inside one level.
- **Data:** `docs/a51_data/slowdown.json` and the per-call rows without text (`slowdown_calls.jsonl`).

## Step 2: A50's race, with each arm on its own GPU

- **The race is A50's, unchanged** (A49's `run_pool`, `scripts/a49/time_matched.py`). On each pool, launched at one instant:
  - **the board:** 5 proposers, then 5 `half_all_prc` deliberators sent the moment all 5 proposers have returned; T_B = the last deliberator's end;
  - **the conversation:** one agent reconsidering with A48's prompts until its first round that ends after T_B, at most 16 rounds.
  - Each failed call gets one retry with seed + 50,021.
- **What changes is the hardware.** Every board call goes to one GPU's server and every conversation round to another's (`scripts/a51/race.py`). Neither arm slows the other, as on the APIs, while the board's own five calls share their GPU. Both servers run October's condition (above).
- **Load** = pools in flight at once on a pair of GPUs. A new pool starts when one has finished on both GPUs. **Loads 1, 3 and 6:**
  - **1:** one task at a time, so the board's GPU holds 5 requests. This is idle hardware.
  - **3:** up to 15 requests, about what October found one GPU can hold before requests wait in line (14 running).
  - **6:** up to 30 requests: a full queue on the board's GPU.
- **Then the conversation alone, at a full queue:** 16 conversations in flight on one GPU (October's recommended limit). Each runs exactly the rounds it had answered by T_B in the race at load 1 (at least 1), with the same requests. This measures how many tasks the conversation finishes per GPU-hour when the GPU is never idle.
- **Problems:**
  - Every problem A50 selected for Luna or Haiku: 107 problems from 105 tasks (30 ARC-AGI-1 evaluation, 77 ARC-AGI-2 training).
  - The order is shuffled by `stable_seed("a51order")` and recorded in `docs/a51_data/tasks.json`. A run takes the first N; N comes from the sizing rule below.
  - They were never used before A50 and were screened on Luna and Haiku, not on Gemma.
  - One pool per problem at each load. **The same N problems at every load.**
- **Requests:** the curves' Gemma request (`scripts/a16_cerberos/curve.py`, `Call.payload`): temperature and top_p 1, the call's seed, 32,768 output tokens, the curves' response format, native thinking on, not streamed.
  - A later conversation round sends each earlier round's answer back. vLLM returns the thinking separately, and it is not sent back; on Luna and Haiku, A50 sent the reasoning back.
  - A call fails on an HTTP error, an empty answer or the length limit.
  - There is no transport timeout or transport retry.
- **Seeds:** `stable_seed("a51", role, "gemma", problem, 0, slot or round)`, the same at every load. So every load sends the same requests, and differences between loads come from timing, not from new samples. Whether the server repeats a request's output exactly across loads is checked: the share of calls whose output length matches load 1's.
- **Smoke test:** the first 2 problems at load 1, salt "a51smoke", after the sizing addendum. It checks the request format end to end and is not analysed.
- **Running it** (`scripts/a51/run_lanes.py` inside an owned Slurm allocation, from a clean checkout of the registered commit):
  - It starts one vLLM server per GPU, runs the stage and stops the servers.
  - Load 1 may be split over any number of GPU pairs (`--part i/k`, one pool in flight on each pair).
  - Loads 3 and 6 each run on one pair.
  - Stages may run at the same time on different GPUs, never sharing one.
  - The conversation stage runs after load 1 is complete.
  - A stopped stage is continued by resubmitting it, and problems already finished are left out. A pool cut off mid-run is run again from the start.
- **Stop rules:** a STOP file (written on Slurm's warning signal: no new pool starts, and pools in flight finish), or more than 5% of finished calls failing after their retry, once 50 have finished.
- **Logs:** as A49's, plus each server's counters (generated tokens, running, waiting, KV cache) and the client's calls in flight every 15 s (`metrics.jsonl`).

## Primary measures (fixed before any call)

- **Step 1: s(5) and s(10).** Descriptive: one sweep, no interval, as in October.
- **Step 2, primary 1: D at load 1** = board accuracy − the accuracy of the conversation's latest round finished by T_B (A50's primary). A pool with no such round is scored wrong; the sensitivity analysis excludes those pools. The interval is A50's: a 95% bootstrap resampling whole ARC tasks (4,000 draws, A40's `clustered`).
- **Step 2, primary 2: the hardware price** = the conversation alone's tasks per GPU-hour ÷ the board's at load 6.
  - Tasks per GPU-hour use one steady-window rule for both arms, so the start and the end of a run don't count: (N − L) pools over the time from the L-th launch to the last, per GPU pair. L is the number in flight (6, or 16 for the conversation).
  - Right answers per GPU-hour (tasks per GPU-hour × accuracy) are reported beside it.
  - Descriptive: one run each, compared with the predictions below.

## Readings, fixed in advance

- **D at load 1:**
  - interval above 0: on owned hardware, with its five calls sharing one GPU, the board's answer at its finish beats the conversation's;
  - interval below 0: the conversation is ahead at matched time;
  - otherwise: not distinguished.
- **The hardware price:**
  - above 1: at a full queue the conversation finishes more tasks per GPU-hour than the board;
  - with D at load 1 above 0 as well: the board's speed comes from idle hardware and costs throughput when there is none.

## Registered secondaries

- D at loads 3 and 6, with intervals, and the sensitivity at each load.
- **Timing:** mean and median T_B; T_P; T_B(3) / T_B(1) and T_B(6) / T_B(1); the conversation's matched round and its mean time to rounds 1, 2 and 3; and its accuracy after round k carried forward.
- **Stop at three agreeing** (registered here after the post hoc note; it cannot change the answer):
  - the moment three finished deliberators agree;
  - the share of T_B it saves;
  - D at that moment.
  - It is replayed from the timings and not run live. A live stop would also free the GPU's capacity, which this does not measure.
- **Work:** each GPU's tokens a second over the steady window; the board's and the conversation's output tokens per pool.
- **Checks:**
  - the repeat check above;
  - the conversation alone's correctness against its race-at-load-1 answers;
  - the length-outs;
  - the routing (every board call served by the board's GPU and every round by the conversation's).
- **Recount:** before anything is trusted, `scripts/a51/analyze.py` recounts every board's vote and finish time, and the conversation's answer at T_B, from the raw call and attempt records.

## Prediction (written before any call; the directions and thresholds below are not changed later)

- **Step 1:**
  - **s(5) between 1.05 and 1.35, and s(10) between 1.2 and 1.7:** one GPU writes five answers at once at three-quarters or more of the speed of one.
  - Reason: October's 145 tokens a second with 8 running is 18.1 per stream. A 31-billion-parameter model in BF16 reads about 62 GB of weights for each token step, so a single stream on this card should write roughly 22 to 28 tokens a second.
- **Step 2:**
  1. **D at load 1 is above 0, from about +3 to +15 points, and its interval may include 0.** Smaller than A50's, for two reasons:
     - **Long waits.** Each of the board's two steps waits for the slowest of five long Gemma answers, while the conversation's later rounds are short. So the conversation should be near round 10 or later when the board finishes; A50 saw rounds 5 to 7.
     - **Unscreened problems.** The problems were not screened on Gemma, so some will be ties at 0% or 100%.
  2. **The board's time barely grows from load 1 to 3 and clearly by 6: T_B(3) / T_B(1) below 1.35, and T_B(6) / T_B(1) above 1.4.**
     - At load 1 the board's GPU is mostly idle: five requests, then fewer as the fast ones finish.
     - At load 6 it is full.
  3. **The hardware price is between 2 and 4:** at a full queue the conversation alone finishes two to four times as many tasks per GPU-hour as the board at load 6. It also gives more right answers per GPU-hour.
  4. **D at load 6 is no higher than D at load 1 plus 5 points, and the conversation's matched round rises with load.** The conversation's accuracy levels off after a few rounds (A50), so D falls only a little.
- **Illustrative numbers** (`scripts/a51/predict.py --illustrative`, from October's curve, not from step 1):
  - T_B about 24, 28 and 39 minutes at loads 1, 3 and 6, with the conversation near round 13, 13 and 15 by then;
  - the board's GPU at 58, 144 and 205 tokens a second;
  - 8.4 pools per board-GPU hour at load 6, against 21 for the conversation alone: a price of 2.5 (`docs/a51_data/prediction_illustrative.json`, 40 problems, 100 repetitions).
- **Model predictions from step 1.** The sizing addendum records the same model's numbers computed from step 1's measurements (`docs/a51_data/prediction.json`), for comparison with the results. They do not replace the thresholds above.

## Sizing (rule fixed now; applied in an addendum after step 1, before any step-2 call)

- **Budget:** Alejandro states G, the GPU-hours Cerberos can give step 2, in the addendum, before anything is computed from step 1.
- **N** = the largest multiple of 5, at most 107, whose predicted step-2 GPU-hours fit in G (`scripts/a51/predict.py --budget G`). The prediction counts:
  - two GPUs for each race load for its whole run;
  - one GPU for the conversation alone;
  - the 2-problem smoke test.
- **Under 30 problems, there is no step 2,** and that is reported.
- On October's curve the rule gives about 46 GPU-hours for 30 problems and 59 for 40. Load 1, one pool at a time, is about half of it.

## Caveats

- One model (Gemma 4 31B), one kind of GPU, one serving condition; vLLM batches requests, and other servers may not.
- The problems were screened on other models.
- Gemma's conversation does not see its earlier thinking, unlike Luna's and Haiku's in A50.
- "Load" is a fixed number of tasks in flight, not an open queue with arrivals. The steady-window rate is how fast tasks get through when the GPU is kept busy.
- The prediction's model leaves out prompt processing (prefill), which prefix caching mostly removes for later rounds.
- Step 1 and October were measured on different days. The step-1 points are used up to 10 in flight, and October's 16-in-flight point beyond that.

## Fake test (2026-11-05, offline)

- **The whole of step 2 ran on stand-in servers** (`scripts/a51/fake_vllm.py`): two of them sharing a simulated GPU among their requests, as a batching server does (October's curve, up to 14 running, the rest in line).
  - The race at loads 1 (split in two parts), 3 and 6 on 12 to 20 problems; the conversation alone; the export; and the analysis.
  - The analysis's recount reproduced every board's vote, finish time and the conversation's answer at T_B.
  - The conversation alone reproduced the race-at-load-1 answers and output tokens exactly (same requests).
- **The simulated GPU's timing matched its own formula** within 10% (1, 5, 14 and 20 requests).
- **Unit tests** (`tests/test_a51_owned_hardware.py`) check:
  - the registered problem order;
  - that the request equals the curves' `Call.payload`;
  - the failure and retry rules (length limit, empty answer, HTTP error);
  - that the conversation sends back the answer and not the thinking;
  - the routing of every call to its arm's GPU;
  - the stop rules;
  - the split and continued runs;
  - the conversation alone running exactly its rounds;
  - the step-1 preparation and analysis on a synthetic root;
  - the predictor against hand-computed cases;
  - the launcher with stand-in servers;
  - the analysis end to end.

  A49's, A50's and the October benchmark's tests pass. A50's candidate rescan (`scripts/a50/candidates.py`) now also leaves out A51's files, which name A50's selected problems, as it already left out A50's own; A50's registered candidate list still recomputes exactly. The whole suite: 1,043 passed, 12 skipped.

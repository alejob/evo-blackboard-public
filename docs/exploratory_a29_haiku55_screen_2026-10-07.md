# A29: screen of Claude Haiku 5.5 as a second paid model (registered 2026-10-07 15:40 EDT, before any full screen call)

Exploratory. Condition `a29_screen_v1`. Kevin's go: 2026-10-07 ("I want a screen"). Claude Haiku 5.5 was released on 2026-10-07 at GPT-6 Luna's list price. This screen asks whether it could carry a replication of the Luna results through the API. It tests no claim of the paper.

## Why

- Every main result so far uses GPT-6 Luna. The USS team's Gemma 4 31B replication on Cerberos is slow (about 4,000 calls a day).
- Haiku 5.5 costs what Luna costs per token: $0.10 per million input tokens and $0.50 per million output, for prompts under 100,000 tokens (Anthropic's pricing page, checked 2026-10-07). Our prompts are far under that.
- If it is usable, a replication on it would cost about what the Luna program cost, scaled by its tokens per call, and run at API speed.

## Design (A16's and A20's, unless stated)

- **Model and pinned provider** (OpenRouter, `allow_fallbacks` false): `anthropic/claude-haiku-5.5` on Anthropic's own endpoint (`{"order":["anthropic"],"allow_fallbacks":false}`), $0.10 / $0.50 per million tokens.
- **Request changes for this model:** Haiku 5.5 accepts neither `top_p` nor `seed`, so both fields are removed from the request (`--extra-body-json '{"top_p":null,"seed":null}'`). Temperature 1.0, the model's default. Reasoning effort medium, the model's default and the effort of every Luna run.
- **Tasks:** A16's 40 ARC-AGI-1 tasks (`scripts/a16/screen_pool.json`), the same tasks as the Gemma, Qwen, Kimi and Gemini screens.
- **Calls:** 4 solo attempts per task in the proposer format (grid, reasons, confidence); `max_tokens` 32,768; seed label 130201 (used for record keys only, since the model takes no seed); `scripts/a10/solo_calibrate.py --skip-arc2 --rate-limit-retries 4`; 160 calls at concurrency 16.
- **Smoke test** (2 tasks, 2 attempts, 15:36 to 15:37 EDT; $0.01 at list price; `scripts/a29/smoke_pool.json`, seed label 130299):
  - All 4 calls answered in the answer format: no failures, length-outs or rate-limit refusals.
  - Completion tokens 637 to 6,081 per call; 7 to 34 seconds per call.
  - The easy task (cd3c21df) was solved twice; the HILL task (103eff5b) was missed twice.
  - The smoke answers are not part of the screen.

## What is measured and the choice rule (A16's, fixed)

- **Analysis:** `scripts/a16/analyze_screen.py`. A29 adds only Haiku 5.5's list price to its projection table. It was fake-tested on a fake run of 160 calls before any full screen call.
- **Measures:** failed calls after retry, length-outs, rate-limit events; tokens, seconds and cost per call; solo rate overall and by cell; in-between tasks (solved in 1 to 3 of 4 attempts); answer diversity; rank agreement with Luna 6's solo rate on the same tasks.
- **Usable:** failed-after-retry plus length-outs at most 10% of calls, and at least 8 of the 40 tasks in-between.
- **Descriptive, for comparison:** the same numbers for Luna, Gemma, Qwen and Kimi from A16 and A20.
- **Any replication on Haiku 5.5** is model-relative: it re-maps its own reward curve and picks its own cells by the A10 rule. It needs its own registration, price and Kevin's go.

## Cost and stop rules

- **Expected from the smoke test:** about $0.40 at list price. At most about $5 if every answer reached the cap and were retried.
- **Time:** about 10 minutes.
- **Stop rules:** the run stops if this key's spend since launch passes $10, or the account balance falls below $60 (balance before the smoke test: $123.19). The watcher `scripts/a29/run_and_watch.py` launches the run, polls the key's usage every minute and logs to `runs/a29/watch_full.log`.

## Launch commands (from the worktree root)

```
../evo-blackboard/.venv/bin/python -u scripts/a29/run_and_watch.py          # full screen (detached)
../evo-blackboard/.venv/bin/python scripts/a16/analyze_screen.py --runs haiku=runs/a29/screen_haiku --out docs/a29_data/analysis.json
```

## Results (2026-10-07, 15:38 to 15:44 EDT)

- **Run:** finished (exit 0) in 6 minutes; the stop rules never fired. $0.55 by this key's usage ($0.58 at list price). Balance after: $122.64.
- **Outputs:** `docs/a29_data/` holds the summary, per-task results and `analysis.json` (registered analysis). Call logs stay local under `runs/a29/`.

| | Claude Haiku 5.5 | Qwen 3.5 397B (A20) | Gemma 4 31B (A16) | GPT-6 Luna |
|---|---|---|---|---|
| answer slots unanswered after retry | 0 of 160 | 0 of 160 | 0 of 160 | |
| calls that hit the 32,768 cap | 0 | 0 | 0 | |
| solo rate, 40 tasks | .519 | .487 | .369 | .317 |
| HILL-12 / NO-REWARD-12 / spread-16 | .292 / .396 / .781 | .354 / .438 / .625 | .250 / .312 / .500 | .167 / .236 / .490 |
| in-between tasks (of which HILL / NO-REWARD) | 16 (6 / 8) | 15 (7 / 6) | 12 (5 / 5) | |
| never solved / always solved | 11 / 13 | 13 / 12 | 20 / 8 | |
| distinct answers per task (of 4) | 2.25 (13 tasks all identical) | 2.58 | 2.42 | |
| rank agreement with Luna's solo rate | .650 | .752 | .682 | |
| completion tokens per call (mean; max) | 6,421; 26,403 | 16,800 | 9,173 | 4,488 (proposer calls on these tasks) |
| median seconds per call | 27.5 | 350 | 238 | 46 (mean) |
| cost per call at list price | $0.0036 | $0.052 | $0.004 | |

**Verdict under the registered rule: usable.** No call failed, none hit the cap, no rate-limit refusals, and 16 of 40 tasks are in-between against 8 required.

- **Ability:** the highest solo rate of any model screened (.519), but the lowest rank agreement with Luna's difficulty (.650), so its hard tasks are less often Luna's.
- **Diversity:** its four answers agree more often than the other models' (13 of 40 tasks all identical; 2.25 distinct answers of 4). A board has a little less to aggregate.
- **Room under the cap:** ample. A tenth of answers used more than 13,042 tokens; the longest 26,403.
- **Cost.** The registered rough projection for the 10- and 25-agent package is $985, but it scales from Luna's output per call on the A10 hard pool (6,602), as in A20. On these same tasks Haiku writes 1.43 times Luna's output and reads 1.09 times its input, which puts a like-for-like projection near $1,300 at list price, against Luna's $1,004. OpenRouter also lists a batch variant (`anthropic/claude-haiku-5.5:batch`) at half price; the same is listed for Luna.
- **Speed:** median 27.5 seconds per call, faster than Luna's 46.

## Addendum (2026-10-07, after the screen): batch probe and replication estimate

**Batch probe** (Kevin: "If we can get half price and see if you can do that"). `scripts/a29/batch_probe.py` sent the smoke test's 4 solo calls through OpenRouter's Batch API (`api/v1/batches`, pinned to Anthropic with `provider.only`), with request bodies captured from the synchronous client, so the requests are byte-for-byte the screen's.
- All 4 answered in the answer format and scored normally (3 of 4 exact). The batch completed in 6.5 minutes.
- Billed $0.00703 for 11,280 input and 25,857 output tokens: exactly half of list ($0.01406).
- Caveat: OpenRouter promises results within 24 hours, not minutes. Its stated median is 7 minutes, with 90% within an hour. An evolution run waits on each round of a generation, so a slow batch stalls the run.

**Replication estimate** (`docs/a29_data/replication_estimate.json`). Luna 6's measured tokens per stage (A16's record), scaled by Haiku's ratios to Luna on the 40 screen tasks (input 1.088, output 1.431); the pin-factory experiments from their reported Luna costs, scaled by the same overall cost ratio (1.33).

| Stage | Luna at list | Haiku at list | Haiku batch |
|---|---|---|---|
| 10 and 25 agents (calibration, curves, confirmation, A11, A12, A13) | $1,004 | $1,353 | $676 |
| 50 agents (A14 map, A15 evolution) | $1,799 | $2,374 | $1,187 |
| Pin factory, A17 to A28 | $1,147 | $1,525 | $763 |
| of which the advocate line (A17, A22, A24, A25, A27, A28) | $820 | $1,090 | $545 |
| **Everything** | **$3,950** | **$5,252** | **$2,626** |

Not counted: prompt caching (the agents on a board share the task text), retries and smoke tests (a few percent), and any change in tokens on longer deliberator prompts.

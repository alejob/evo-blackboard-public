# A20: screen of two large open models for a third layer (registered 2026-10-03, before any full screen call)

Exploratory. Condition `a20_screen_v1`. Kevin's go: 2026-10-03 ("Go and run it with the Kimi and Qwen screen"). This screen chooses which large open model, if either, could carry a third layer of the replication. It tests no claim of the paper.

## Why

- **First layer:** every main result so far uses GPT-6 Luna.
- **Second layer:** the USS team is replicating it with Gemma 4 31B on its own GPUs (A16 chose Gemma). Their cluster, Cerberos, runs one GPU per job (96 GB), so it can host only mid-sized models.
- **Third layer (Kevin, 2026-10-03):** an open model too large for USS's cluster, run on rented GPUs. The intended source is Prime Intellect, if Cosmos allocates compute; the Luna work stays on the grant.
- **The candidates Kevin chose** are Alibaba's Qwen 3.5 397B and Moonshot's Kimi K2.6, the newest general model in the K2 line. Both are far larger than one 96 GB GPU: about 400 GB of weights for Qwen at 8-bit, and about a trillion parameters for Kimi.

## Design (A16's, unless stated)

- **Models and pinned providers** (OpenRouter, `allow_fallbacks` false; list prices checked 2026-10-03):
  - `qwen/qwen3.5-397b-a17b` on DeepInfra fp8 (`{"order":["deepinfra/fp8"],"allow_fallbacks":false}`), $0.45 / $3.00 per million tokens in / out. Alibaba's own endpoint does not support structured outputs, which our answer format uses.
  - `moonshotai/kimi-k2.6` on Crusoe bf16 (`{"order":["crusoe/bf16"],"allow_fallbacks":false}`), $0.70 / $3.50. Moonshot's own endpoint serves its int4 version at $0.95 / $4.00.
- **Tasks:** A16's 40 ARC-AGI-1 tasks (`scripts/a16/screen_pool.json`): the 12 HILL and 12 NO-REWARD tasks of the Luna 6 evolution cells, plus 16 spread over Luna 6's solo rate. Same tasks as Gemma's, Qwen 3.8 Flash's and the Gemini screens.
- **Calls:**
  - 4 solo attempts per task in the proposer format (grid, reasons, confidence);
  - medium reasoning effort, `max_tokens` 32,768, temperature 1.0, top_p 1.0;
  - seeds 130101 (Qwen) and 130102 (Kimi);
  - `scripts/a10/solo_calibrate.py --skip-arc2 --rate-limit-retries 4`;
  - 160 calls per model, at concurrency 16 each.
- **Smoke test** (2 tasks, 2 attempts per model, 11:10 to 11:19; $0.44 by this key's usage):
  - Both pinned providers answered every call in the answer format: no failures, length-outs or rate-limit refusals.
  - Qwen: 13,175 to 24,427 completion tokens per call (mean about 16,900), 281 to 485 seconds per call; 2 of 4 attempts exact.
  - Kimi: 18,274 to 27,351 completion tokens (mean about 21,100), 204 to 290 seconds; 3 of 4 exact.
  - That is 3.7 to 4.7 times GPT-6 Luna's completion tokens per answer on these tasks (about 4,500), and about twice Gemma's.
  - The smoke answers are not part of the screen; the full runs use their own seeds.

## What is measured and the choice rule (A16's, fixed now)

- **Analysis:** `scripts/a16/analyze_screen.py`. A20 adds only the two models' list prices to its projection table, used for the tie-break. It was fake-tested on fake runs of both models (160 calls each) before any full screen call.
- **Measures per model:**
  - failed calls after retry, length-outs, rate-limit events;
  - tokens, seconds and cost per call;
  - solo rate overall and by cell, and in-between tasks (solved in 1 to 3 of 4 attempts);
  - answer diversity (distinct answers per task);
  - rank correlation with Luna 6's solo rate on the same tasks.
- **Usable:** failed-after-retry plus length-outs at most 10% of calls, and at least 8 of the 40 tasks in-between.
- **Choice:** among usable models, the one with more in-between tasks. If the two are within 2 tasks of each other, the cheaper rough projection decides. If neither is usable, the next step is Kevin's.
- **Descriptive, for comparison:** the same numbers for GPT-6 Luna and Gemma 4 31B on these tasks (from A16), and a rough GPU-hour estimate for a 10- and 25-agent replication from the measured tokens.
- **Any replication on the chosen model** is model-relative: it re-maps its own reward curve on the 158 tasks and picks its own cells by the A10 rule. It needs its own registration, compute, price and Kevin's go.

## Cost and stop rules

- **Expected from the smoke test:** about $8 for Qwen and $12 for Kimi at list price, about $21 in all. Harder tasks may run past the 32,768-token cap; the usability rule counts those against the model, and their retries add cost. At most about $55 if every answer reached the cap and were retried.
- **Time:** about an hour at 16 calls in flight per model.
- **Stop rules:** both runs stop if this key's spend since the full screen's launch passes $60, or the account balance falls below $60. The watcher `scripts/a20/run_and_watch.py` launches both runs, polls the key's usage every minute and logs to `runs/a20/watch.log`.

## Launch commands (from the worktree root; never through shell variables)

```
nohup ../evo-blackboard/.venv/bin/python -u scripts/a10/solo_calibrate.py --mode live --model qwen/qwen3.5-397b-a17b --provider-json '{"order":["deepinfra/fp8"],"allow_fallbacks":false}' --effort medium --max-tokens 32768 --attempts 4 --pool scripts/a16/screen_pool.json --skip-arc2 --concurrency 16 --seed 130101 --price-in 0.45 --price-out 3.00 --temperature 1.0 --top-p 1.0 --rate-limit-retries 4 --out runs/a20/screen_qwen > runs/a20/screen_qwen.log 2>&1 &
nohup ../evo-blackboard/.venv/bin/python -u scripts/a10/solo_calibrate.py --mode live --model moonshotai/kimi-k2.6 --provider-json '{"order":["crusoe/bf16"],"allow_fallbacks":false}' --effort medium --max-tokens 32768 --attempts 4 --pool scripts/a16/screen_pool.json --skip-arc2 --concurrency 16 --seed 130102 --price-in 0.70 --price-out 3.50 --temperature 1.0 --top-p 1.0 --rate-limit-retries 4 --out runs/a20/screen_kimi > runs/a20/screen_kimi.log 2>&1 &
../evo-blackboard/.venv/bin/python scripts/a16/analyze_screen.py --runs qwen=runs/a20/screen_qwen kimi=runs/a20/screen_kimi --out docs/a20_data/analysis.json
```

## Results (2026-10-03, 11:21 to 13:26)

- **Runs:** both finished (exit 0); the stop rules never fired. Qwen took 62 minutes. Kimi took 2 hours 5 minutes, half of it spent retrying answers that ran out of room.
- **Spend:** $30.02 by this key's usage since launch, against about $21 expected and the $60 stop. At list price, Qwen cost $8.35 and Kimi $21.47. Of Kimi's cost, $15.14 went to 132 calls that hit the token cap and returned nothing, which are billed at the cap.
- **Outputs:** `docs/a20_data/` holds the summaries, per-task results, `analysis.json` (registered analysis) and `projection.json` (replication projection). Call logs stay local under `runs/a20/`.

| | Qwen 3.5 397B | Kimi K2.6 | Gemma 4 31B (A16) | GPT-6 Luna |
|---|---|---|---|---|
| answer slots unanswered after retry | 0 of 160 | 61 of 160 | 0 of 160 | |
| calls that hit the 32,768 cap (retries included) | 0 | 132 | 0 | |
| solo rate, 40 tasks | .487 | .512 (unanswered slots count as misses) | .369 | .317 |
| HILL-12 / NO-REWARD-12 / spread-16 | .354 / .438 / .625 | .542 / .438 / .547 | .250 / .312 / .500 | .167 / .236 / .490 |
| in-between tasks (of which HILL / NO-REWARD) | 15 (7 / 6) | 17 (7 / 6) | 12 (5 / 5) | |
| never solved / always solved | 13 / 12 | 12 / 11 | 20 / 8 | |
| distinct answers per task (of 4) | 2.58 | 1.05 | 2.42 | |
| rank agreement with Luna's solo rate | .752 | .684 | .682 | |
| completion tokens per call (mean) | 16,800 | 17,723 (answered calls) | 9,173 | 4,488 (proposer calls on these tasks) |
| median seconds per call | 350 | 567 | 238 | 46 (mean) |
| cost per call at list price | $0.052 | $0.134 | $0.004 | |

**Verdict under the registered rule: Qwen 3.5 397B.**
- **Qwen is usable.** No call failed after retry, none hit the cap, and 15 of the 40 tasks are in-between, against 8 required. One call got a malformed reply from the endpoint and succeeded on retry. Four answers did not parse and count as misses.
- **Kimi is not usable.** 71 first tries ran past the 32,768-token cap with no answer. 61 of their retries did so again, leaving 61 of 160 answer slots (38%) empty, where the rule allows 10%. This is the failure that ruled out Qwen 3.8 Flash in A16.
  - When Kimi answered, it was right 82 times out of 99.
  - 6 of its 17 in-between tasks are in-between only because of empty slots.
  - A screen at a higher cap would be a new registration. It would also raise Kimi's token use, and at about a trillion parameters the model needs more GPU memory than Qwen. It is not pursued without Kevin's word.
- **Qwen tracks Luna's difficulty most closely** of every model screened so far (rank agreement .752; Gemma .682).
  - It solves more of these tasks than Gemma (.487 against .369).
  - Luna's .317 comes from the runs that selected these tasks, so it understates Luna's rate on a fresh draw: the regression to the mean seen in A12. The comparison with Luna's level is therefore not like for like; the rank agreement is less affected.
  - Its answers vary as much as Gemma's (2.58 distinct answers of 4).
- **Qwen's room under the cap is thin.** None of its answers hit the cap, but the longest used 29,996 tokens and a tenth used more than 27,791. Deliberator prompts are longer than solo prompts. A replication on rented GPUs should raise the cap, set in that replication's own registration.

**Projection for a replication on Qwen** (`scripts/a16/project_replication.py`, run from the A19 worktree, which holds Luna's call logs; output `docs/a20_data/projection.json`):
- **Basis.** Luna's proposer calls on the same 40 tasks average a 4,010-token prompt, 4,488 output tokens and 46 seconds. Qwen's ratios to Luna are 0.99 on input, 3.74 on output and 7.84 on time.
- **At DeepInfra's list price**, the 10-agent package would cost $5,916 and the 10- and 25-agent package $18,175, against Luna's $316 and $1,004. A third layer through the API is out of reach of the grant.
- **The registered tie-break figure ($12,312) understates.** It scaled from Luna's output per call on the A10 hard pool (6,602), not on these tasks. It played no role, since only one model was usable.

**GPU estimate for a third layer on rented GPUs.**
- **Assumptions, not measured:**
  - fp8 weights of about 400 GB, served on one 8-GPU H100 node;
  - 2,000 to 5,000 output tokens per second at full batch;
  - prefill at 25,000 tokens per second.
- **10 agents** (calibration, reward curve, cell confirmation and 16 evolution runs; about 103,000 calls at Luna's design): about 0.65 billion input and 1.9 billion output tokens. That is 110 to 270 node-hours (about 900 to 2,100 GPU-hours), or 5 to 11 days on one node.
- **10 and 25 agents:** about 2.4 billion input and 5.7 billion output tokens. That is 340 to 820 node-hours (about 2,700 to 6,500 GPU-hours).
- **A pilot hour on the rented node** would replace the throughput assumption with a measurement.
- **A replication on Qwen is model-relative.** It re-maps its own reward curve and picks its own cells by the A10 rule, and needs its own registration, compute, price and Kevin's go.

# A14: the reward map at 50 agents (registered before launch, 2026-09-27)

Exploratory series, Kevin's worktree. Condition `a14_map50_v1`. Never pooled with any other condition; ARC-AGI-1 and ARC-AGI-2 are never pooled. Written, and its analysis fake-tested, before any 50-agent call was made.

## 1. Purpose

1. Measure the reward curve at 50 agents per group on the same 158 tasks and the same arms as A12 (25 agents) and A10 (10 agents), on fresh pools, so the premium can be compared across three group sizes.
2. Answer Alejandro's compute question where the token gap is largest. At 50 agents the designated board should use about 1.9 times the tokens of 50 voters, so the map adds voting groups of up to 100 agents and reads off the one matched to the board's tokens.
3. Check that the two evolution cells used at 10 and 25 agents (HILL-12 and NO-REWARD-12, A11 and A13) still have the landscape the evolution test needs at 50: the board pays on HILL-12 and does not on NO-REWARD-12. No 50-agent evolution is registered or run unless this check passes (section 3).

## 2. Design

- **Model and settings:** `openai/gpt-6-luna`, medium effort, `max_tokens` 32,768, default OpenRouter routing, as in A10 to A13.
- **Script:** `scripts/a12/curve_n.py --agents 50 --extra-voters 50 --reps 3`. The `--extra-voters` option is added in this commit. Its default of 0 leaves the script unchanged: a fake run of the old and new code with the same arguments gave identical `rows.jsonl` and `summary.json` and the same call records (sorted, timing field dropped). Test suite: 538 passed, 1 skipped.
- **Arms at 50** (`arms_for(50)`): voting (50 blind proposals, plurality); `half_all` (25 propose, 25 deliberate, read every proposal, grid shown); `half_two` (each deliberator reads two); `half_all_verify`; `half_all_prc` (proposals shown with reasons and confidence; **the designated board**, as in A12, A13 and the token audit); `eighty_all` (40 propose, 10 deliberate); `no_peer` (25 deliberators, no proposals); `blind_grid` (25); `|everyone` re-aggregations of `half_all`, `half_all_prc` and `eighty_all`.
- **Matched voting:** 50 more blind proposals per pool (slots 50 to 99, same prompt and seed rule), used only by the columns `voting@k` for k = 50, 55, ..., 100 (plurality over the first k proposals). Every other arm uses the first 50.
- **Calls per pool:** 260 (100 proposals, 135 deliberators, 25 blind grid).
- **Tasks:** the A12 task lists, unchanged.
  - Batch 1: `scripts/a10/confirm_arc1.json` (25), `confirm_arc2.json` (27, ARC-AGI-2), `confirm_arc1_mid.json` (12). These 64 tasks contain all 24 tasks of HILL-12 and NO-REWARD-12 (8 in `confirm_arc1` and 4 in `confirm_arc1_mid` for each cell).
  - Batch 2: `scripts/a12/rest_arc1.json` (23), `rest_arc2.json` (32, ARC-AGI-2), `rest_arc1_mid.json` (39).
- **Seeds:** 114001 (`confirm_arc1`), 114002 (`confirm_arc2`), 114003 (`confirm_arc1_mid`), 114004 (`rest_arc1`), 114005 (`rest_arc2`), 114006 (`rest_arc1_mid`). The seed rule includes the group size, so every pool is fresh.
- **Outputs:** `runs/a14/map50_{confirm,rest}_{arc1,arc2,arc1_mid}/` with logs beside them.
- **Concurrency:** 128 calls in flight for the two larger batch-1 runs and 64 for `confirm_arc1_mid` (320 in all; A13 ran 384 with no failures).

## 3. Analysis, check and predictions (fixed now)

Analysis script: `scripts/a14/compare_sizes.py`, committed with this document. It was fake-tested on fake 50-agent runs of all six task lists. Its 25-agent side reproduces the published A12 comparison exactly: ARC-AGI-1, all 99 tasks, premium +0.108 [+0.05, +0.17]; hard tail +0.097 [0.00, +0.21]; ARC-AGI-2, all 59 tasks, +0.062 [−0.01, +0.14]; HILL-12 at 25 agents +0.528, NO-REWARD-12 −0.028.

Premium = paired per-pool difference, arm minus voting of the same size. Growth from 25 to 50 = per-task mean premium at 50 minus per-task mean premium at 25 (independent pools), averaged over tasks. Intervals are task-clustered bootstraps, 10,000 draws, fixed seed. Bands use the A10 atlas solo rate, as in A12. 10-agent values are reference only, because for the middle group they come from the pools that selected the tasks.

**Check before any 50-agent evolution (after batch 1):**
- **G1.** HILL-12: `half_all_prc` premium at 50 of at least +0.15, with the interval's lower end above zero.
- **G2.** NO-REWARD-12: `half_all_prc` premium at 50 of at most +0.05.
- If both hold, the 50-agent evolution (the A13 design at 50 agents, seeds 105001 to 105008, paired with A13) is registered in its own document before launch. If either fails, no evolution runs on these cells; new cells are chosen from the 50-agent map and registered first.

**Prediction P1 (compute), full map:** on ARC-AGI-1, all 99 tasks, the designated board beats the token-matched voting group: `half_all_prc` minus `voting@k*` above zero, with the interval's lower end above zero. k* is the `voting@k` column nearest 50 × R, where R is the board's tokens over 50 voters' tokens per pool on that benchmark (ties to the larger k). If R exceeds 2.0, the 100-voter column is used and the comparison is reported as favouring voting less than an exact match would.

**Reported without a threshold:** voting and every arm at 10, 25 and 50 by band and benchmark; premium at 25 and 50; growth from 25 to 50; R and the matched comparison on ARC-AGI-2; the hard tail (solo below .05) at 50 against 25 (A12, ARC-AGI-1: board .167, voting .069). A growth claim needs the growth interval to exclude zero.

## 4. Stop rules

- Stop every run if the OpenRouter account balance falls below $60.
- Stop batch 1 if this project key's spend since launch passes $260 (estimate about $200). Spend is measured by the key's own all-time usage, because another key on the same account is spending about $1 an hour.
- A run with more than 10 percent failed calls after retry is reported as not interpretable.
- Batch 2 launches only after Kevin loads more money and says go.

## 5. Cost and time

Estimates from the A12 call logs scaled to 260 calls per pool, with deliberators reading 25 proposals: about $1.0 per pool.
- Batch 1: 192 pools, 49,920 calls, about $200; about 3.5 to 4 hours.
- Batch 2: 282 pools, 73,320 calls, about $250 to $270.
- Full map: about $450 to $470.

## 6. Launch commands (batch 1)

```
cd ~/Desktop/evo-blackboard-a2
P=../evo-blackboard/.venv/bin/python
nohup caffeinate -is $P scripts/a12/curve_n.py --mode live --agents 50 --extra-voters 50 --reps 3 --seed 114001 --concurrency 128 --split scripts/a10/confirm_arc1.json --out runs/a14/map50_confirm_arc1 > runs/a14/map50_confirm_arc1.log 2>&1 &
nohup caffeinate -is $P scripts/a12/curve_n.py --mode live --agents 50 --extra-voters 50 --reps 3 --seed 114002 --concurrency 128 --data-root data/arc_agi_2 --split scripts/a10/confirm_arc2.json --out runs/a14/map50_confirm_arc2 > runs/a14/map50_confirm_arc2.log 2>&1 &
nohup caffeinate -is $P scripts/a12/curve_n.py --mode live --agents 50 --extra-voters 50 --reps 3 --seed 114003 --concurrency 64 --split scripts/a10/confirm_arc1_mid.json --out runs/a14/map50_confirm_arc1_mid > runs/a14/map50_confirm_arc1_mid.log 2>&1 &
```

Check after batch 1: `$P scripts/a14/compare_sizes.py --runs50 runs/a14/map50_confirm_arc1 runs/a14/map50_confirm_arc2 runs/a14/map50_confirm_arc1_mid --out runs/a14/compare_batch1.json`.

## 7. Deviations

Any deviation from this document will be stated with the results.

## Amendment 1 (2026-09-27, 23:34, before batch 2 and before any result was read)

Kevin loaded $500 (balance $844.68) and wrote "We're topped up for the night". Batch 2 was launched at 23:34:55, while batch 1 was still running, with the seeds and task lists in section 2.
- **Concurrency for batch 2:** 64 (`rest_arc1`), 96 (`rest_arc2`), 96 (`rest_arc1_mid`). With batch 1 still going, that is 576 calls in flight until batch 1 ends, then 256.
- **Stop rules from now, for all six runs:** stop every map run if the account balance falls below $60, or if this key's spend since the 23:25 baseline (all-time usage 3203.4606) passes $590. That is batch 1's $260 plus $330 for batch 2, whose estimate is $250 to $270. The batch-1 watcher is replaced by two watchers with these rules, one per batch.
- The 50-agent evolution is not affected: it still needs the check in section 3, its own registration and Kevin's go. At about $1,100 to $1,200, it does not fit in the balance after the map.

## Results, part 1: the check after batch 1 (added 2026-09-28 01:55; nothing above was changed)

Batch 1 finished at 01:51: 192 pools, 49,920 calls, no failed calls after retry (9 retried, 2 length-outs), $187.94 at list price (`map50_confirm_arc1` $76.16, `map50_confirm_arc2` $90.06, `map50_confirm_arc1_mid` $21.72). Output: `runs/a14/compare_batch1.json`.

| Cell (12 tasks, 36 pools at 50) | Voting, 50 | Board (`half_all_prc`), 50 | Premium at 50 | Premium at 25 (A12) | Rule | Result |
| --- | --- | --- | --- | --- | --- | --- |
| HILL-12 | .472 | .917 | +0.444 [+0.14, +0.72] | +0.528 [+0.31, +0.75] | at least +0.15, lower end above 0 | passes |
| NO-REWARD-12 | .583 | .639 | +0.056 [−0.11, +0.22] | −0.028 [−0.28, +0.19] | at most +0.05 | **fails** |

**The check fails, so A15 is not run on these cells** (section 3). The miss is narrow: +0.056 is a net 2 of 36 pools in the board's favour, where the rule allowed at most 1 (+0.028). The interval contains zero and the 25-agent value. The rule was a cut on the point estimate with no allowance for noise at 36 pools. It stands as written. Any further step on these cells needs its own rule, fixed before new data, and will be reported together with this result.

Descriptive, batch-1 tasks only (the full map comes after batch 2):
- **Token ratio at 50:** the designated board uses 1.84 times the tokens of 50 voters on ARC-AGI-1 and 1.86 times on ARC-AGI-2, close to the projected 1.9. The matched voting groups are 90 and 95 voters.
- **ARC-AGI-1, 37 tasks:** voting .514 at 50, against .450 at 25. Board premium +0.270 [+0.14, +0.41] at 50, against +0.216 at 25. Growth +0.054 [−0.07, +0.18]. Against the 90-voter matched group, +0.252 [+0.12, +0.39].
- **ARC-AGI-2, 27 tasks:** board premium +0.136 [+0.03, +0.26] at 50; against the 95-voter group, +0.123 [0.00, +0.26].
- **HILL-12:** against the 90-voter matched group, the board is still ahead by +0.417 [+0.11, +0.69].

## Amendment 2: a second look at the two cells (registered 2026-09-28, before any second-look call)

Kevin chose this option after the check failed (results part 1). The first result stands and will be reported with the second.

**Why a second look, and why a different rule.** The first rule was a cut on the point estimate at 36 pools. There, one pool moves the premium by 0.028, and the tasks differ from one another: estimated from the first look and A12, the task-to-task spread of the premium is about 0.16 to 0.24. At that precision, a cell with no true premium fails a +0.05 point cut about a third of the time. With 12 tasks, the task-to-task spread also sets a floor on precision: even many more pools per task give a 95% interval of about ±0.12. The new rule is chosen for that precision, by simulation, before the second look:

- **Design:** 10 fresh pools per task on each cell (120 per cell); voting (50 blind proposals) against the designated board (`half_all_prc`, 25 propose, 25 deliberate) only, with no blind-grid calls. 75 calls per pool, 18,000 in all. The script options `--arms` and `--skip-blind-grid` are added in this commit; with their defaults the script is unchanged (a fake run gave identical rows, summary and call records to the original script). Seeds 114011 (HILL-12) and 114012 (NO-REWARD-12). Outputs `runs/a14/second50_{hill,noreward}/`.
- **Rules, judged on the second look alone** (fresh pools; task-clustered bootstrap, 10,000 draws, seed 20260928), in `scripts/a14/second_look.py`:
  - **H:** HILL-12 premium of at least +0.15, with the interval's lower end above zero.
  - **N:** NO-REWARD-12 premium of at most +0.075, with the interval's upper end at most +0.25.
- **What the rule does, by simulation** (12 tasks, 10 pools, task spread 0.15 to 0.20): N passes a cell with no true premium 86 to 91 percent of the time, one with +0.05 about 66 to 71 percent, one with +0.10 about 37 to 42 percent, and one with +0.15 only 15 to 20 percent.
- **Verdicts, fixed now:**
  - H and N both pass: A15 may run on these cells, after its power amendment, Kevin's go and the money.
  - N fails with the interval's lower end above zero: the board pays on NO-REWARD at 50 agents. That is a scaling finding, and A15 does not run on these cells.
  - N fails otherwise: inconclusive. A15 does not run on these cells, and the next step is Kevin's call.
  - H fails: A15 does not run on these cells.
- The first and second looks combined (156 pools per cell) are reported descriptively and decide nothing.
- **Cost and stop rules:** about $65 to $70. Stop the second-look runs if the balance falls below $60 or this key's spend since their launch passes $100.
- **Correction to amendment 2's stop rule** (02:03, before any second-look result was read): two map runs were still going on the same key, so "this key's spend since their launch" would count map spending too. The second-look spend is measured instead from its own call logs at list price (the method that reproduced the map's recorded costs). The $100 ceiling and the $60 floor are unchanged.

## Results, part 2: the second look (added 2026-09-28 03:20; nothing above was changed)

Both runs finished at 03:17: 240 pools, 18,000 calls, no failed calls after retry (2 retried), $61.98 at list price ($32.37 HILL-12, $29.61 NO-REWARD-12). Output `runs/a14/second_look.json`.

| Cell | Pools | Voting | Board (`half_all_prc`) | Premium, second look | Rule | Result | First look (36 pools) | Combined (156 pools, descriptive) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HILL-12 | 120 | .467 | .925 | +0.458 [+0.22, +0.70] | at least +0.15, lower end above 0 | passes | +0.444 [+0.14, +0.72] | +0.455 [+0.21, +0.70] |
| NO-REWARD-12 | 120 | .583 | .575 | −0.008 [−0.14, +0.09] | at most +0.075, upper end at most +0.25 | passes | +0.056 [−0.11, +0.22] | +0.006 [−0.14, +0.12] |

**Verdict: ELIGIBLE.** At 50 agents the board still pays on HILL-12, by about the same margin as at 25 (+0.53), and still does not pay on NO-REWARD-12 (25 agents: −0.03). The first look's +0.056 on NO-REWARD-12 was within noise. A15 may run on these cells after its power amendment, Kevin's go and the money. Descriptive: with the proposers' votes added (`|everyone`), the premium is +0.367 on HILL-12 and +0.050 on NO-REWARD-12.

## Results, part 3: the full map (added 2026-09-28 04:35; nothing above was changed)

Batch 2 finished at about 04:25. Full map: 474 pools on 158 tasks, 122,760 calls, no failed calls after retry (20 retried, 3 length-outs), **$438.05** at list price. Output `runs/a14/compare_full.json`. (The script also reprints the first-look check from batch 1. That verdict is superseded by the second look in results part 2.)

**Token matching.** The designated board uses 1.89 times the tokens of 50 voters on ARC-AGI-1 and 1.85 times on ARC-AGI-2, so the matched voting groups are 95 and 90 voters.

**Prediction P1: met.** On ARC-AGI-1, all 99 tasks, the board beats the 95-voter matched group by +0.118 [+0.06, +0.18].

| All tasks | Voting 10 / 25 / 50 | Board 10 / 25 / 50 | Premium at 25 | Premium at 50 | Growth 25 to 50 | Premium over matched voting |
| --- | --- | --- | --- | --- | --- | --- |
| ARC-AGI-1 (99) | .589 / .593 / .623 | .650 / .700 / .741 | +0.108 [+0.05, +0.17] | +0.118 [+0.06, +0.18] | +0.010 [−0.05, +0.07] | +0.118 [+0.06, +0.18] (95 voters) |
| ARC-AGI-2 (59) | .249 / .333 / .384 | .333 / .395 / .446 | +0.062 [−0.01, +0.13] | +0.062 [+0.01, +0.12] | 0.000 [−0.06, +0.05] | +0.045 [−0.02, +0.11] (90 voters) |

**Voting stops improving at 50 voters.** The voting@k columns hold 50 to 100 voters on the same pools.
- ARC-AGI-1: from .623 at 50 voters to between .609 and .633 anywhere up to 100.
- ARC-AGI-2: from .384 to between .379 and .401.
- So on ARC-AGI-1, giving voting the board's compute buys nothing, and the board's lead over the matched group equals its lead over 50 voters. On ARC-AGI-2, the matched group closes about 1.7 points and the interval includes zero. The compute question there is still not settled.

**Hard tail** (atlas solo below .05):
- ARC-AGI-1, 24 tasks: voting .069 and board .167 at both 25 and 50. Premium +0.097 at both sizes, growth 0.000 [−0.12, +0.12]. Over the matched group, +0.111 [+0.01, +0.22].
- ARC-AGI-2, 32 tasks: voting .031 then .073, board .083 then .104. Premium +0.052 then +0.031. Over the matched group, 0.000 [−0.04, +0.04].

**Other arms at 50** (ARC-AGI-1 premium; 25 in brackets):
- grid board +0.061 (+0.081);
- reasons board with everyone voting +0.104 (+0.084);
- verify-first +0.064 (+0.064);
- read two +0.037 (+0.037);
- 40 propose and 10 deliberate +0.010 (+0.064);
- no peers +0.037 (−0.003);
- blind grid −0.007 (−0.030).

**Reading.**
- At 50 agents the board's premium over voting is the same size as at 25: about 11 to 12 points on ARC-AGI-1 and 6 on ARC-AGI-2. The data show no growth with group size.
- On ARC-AGI-1 the premium is not a compute effect: voting has stopped improving by 50 voters, and 95 voters do no better.
- On the hardest ARC-AGI-1 tasks, the 25- and 50-agent numbers are identical (board 16.7 percent, voting 6.9 percent).

## Pre-push check and corrections (2026-09-28, before the push to Alejandro)

**Independent recomputation.** Every number in results parts 1 to 3 was recomputed from the raw call logs with separate code. That code does not import this repository's analysis scripts or its `plurality_vote`; it has its own voting rule, token accounting and bootstrap.
- Across all 714 pools (six map runs and two second-look runs), its voting, board and every `voting@k` outcome matches `rows.jsonl`, with zero mismatches.
- Every point estimate is identical. Intervals agree within bootstrap noise, about ±0.01.
- Costs agree to the cent, apart from the small billed length-out allowance in the summaries.
- The token ratios R (1.894 and 1.850) are reproduced from the committed per-pool token table, `docs/a14_data/tokens_per_pool.jsonl`.

**Corrections.** The text above is left as written.
1. **Call count.** Results part 3 says 122,760 calls for the full map; the correct total is **123,240** (474 pools times 260 calls; the six summaries agree).
2. **Simulated pass rates for rule N** (amendment 2, and the docstring of `scripts/a14/second_look.py`). The exact values are:
   - .90 and .86 with no true premium (task spread 0.15 and 0.20), not "86 to 91";
   - .66 and .70 at +0.05, not "66 to 71";
   - .37 and .41 at +0.10, not "37 to 42";
   - .15 and .20 at +0.15, as stated.
   The rule itself is unchanged.
3. **Timing.** Batch 1's last run finished at 01:48:47; the watcher reported it at 01:51. Batch 2's last run finished at 04:25:21, and the second look's at 03:17:19.
4. **Launch mechanics.** The commands in section 6 were run inside a small wrapper that starts each run in its own session (`setsid`), so that nothing stopping in the terminal could stop the runs. The run arguments are exactly as written.
5. **Confirmed.** Amendment 2 says the first rule fails a cell with no true premium about a third of the time. A simulation run for this check (12 tasks, 3 pools, task spread 0.15 to 0.20) gives 0.35 to 0.36.

**Data committed for review.** The raw call logs, about 190 MB, stay on the machine that ran them. Committed in `docs/a14_data/`:
- `rows.jsonl` and `summary.json` for all eight runs;
- `compare_batch1.json`, `compare_full.json` and `second_look.json`;
- `tokens_per_pool.jsonl`, built by `scripts/a14/token_table.py`.

The A15 power output is `docs/a15_data/a15_power.json`.

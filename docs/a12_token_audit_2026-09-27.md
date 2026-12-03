# Token use of voting and the board, with a selection check (A10/A12 logs, 2026-09-27)

Post hoc and descriptive, written after the results were known. No model calls. This answers Alejandro's question of 2026-09-27: voting and the board make the same number of model calls, but do they use the same number of tokens, and could extra tokens explain the board's advantage? It also reports a selection problem found while checking. That problem corrects some 10-agent numbers in the A12 write-up (section 4).

## 1. What was run

- **Alejandro's auditor** (`evo_blackboard/analysis/a12_token_audit.py`, version `a12_token_audit_v1.0.0`) ran on the six original A12 call logs, on the machine that ran them (host `Mac-399`), with seed 2026092701.
  - Outputs are unmodified in `docs/a12_token_audit/audit_<run>.json`.
  - All reconciliation checks passed: slots, replicates, retry chains, and counts against the original rows and summaries.
  - The audited rows files are byte-identical to the committed `docs/a12_data/*_rows.jsonl`; each audit records their SHA-256.
- **`scripts/a12/token_by_arm.py`** applies the same attribution to the 10-agent curve and confirmation logs and adds accuracy contrasts. Its output is `docs/a12_token_audit/token_by_arm.json`.
- **`scripts/a12/clustering_vs_gain.py --confirm-only`** reruns the task-level clustering test with the 10-agent side taken from independent pools only. Its output is `docs/a12_token_audit/clustering_vs_gain_confirm_only.json`. The option is new; the default run is unchanged and reproduces the committed file byte for byte.

**Attribution** follows the auditor:
- Voting is all N proposal calls.
- The board is the first N/2 proposal calls (rounded up) plus the deliberators. This is the best board: reasons and confidence posted, everyone reads everything, deliberators decide.
- Shared proposals count in both arms, so the two arms must never be added together.

**Token counts** are the logged counters (prompt plus completion; completion includes the hidden reasoning). As the auditor states, they are recorded counters, not verified billing:
- The historical wrapper kept no token-count provenance or internal retry counts.
- Two failed proposer attempts logged zero tokens, one at each group size; both were retried.

## 2. Token use per group

Mean tokens per group (thousands; input + output = total) over all tasks, three pools per task:

| Benchmark, size | Voting | Board | Board / voting: total | input | output | list price |
| --- | --- | --- | --- | --- | --- | --- |
| ARC-AGI-1, 10 agents (99 tasks) | 37.0 + 42.4 = 79.4 | 52.5 + 38.3 = 90.8 | 1.14 | 1.42 | 0.90 | 0.98 |
| ARC-AGI-1, 25 agents | 92.6 + 107.5 = 200.1 | 188.0 + 96.5 = 284.5 | 1.42 | 2.03 | 0.90 | 1.06 |
| ARC-AGI-2, 10 agents (59 tasks) | 47.8 + 63.6 = 111.4 | 68.4 + 59.7 = 128.1 | 1.15 | 1.43 | 0.94 | 1.00 |
| ARC-AGI-2, 25 agents | 119.4 + 161.6 = 281.1 | 244.5 + 149.6 = 394.2 | 1.40 | 2.05 | 0.93 | 1.07 |

At 25 agents, the auditor's per-pool ratio has a median of 1.37 on ARC-AGI-1 (297 pools) and 1.35 on ARC-AGI-2 (177 pools), and ranges from 0.67 to 2.44. By task group at 25 agents, the ratio is:
- middle-difficulty tasks: 1.40 (ARC-AGI-1) and 1.41 (ARC-AGI-2);
- hard tail: 1.44 and 1.43;
- HILL-12: 1.43;
- NO-REWARD-12: 1.52.

**Reading**
- The board uses about 1.4 times voting's tokens at 25 agents and about 1.15 times at 10. That is not double.
- All of the extra is input: deliberators read the posted proposals, which at 25 agents means 13 proposals with reasons and confidence.
- The board's calls generate 6 to 10% fewer output tokens than the voters' calls.
- At GPT-6 Luna list prices ($0.10 input, $0.50 output per million tokens), the board costs about the same as voting at 10 agents and 6 to 7% more at 25. Equal list price is not equal FLOPs.

## 3. Does the extra compute explain the board's advantage?

Accuracy differences, in points, with task-clustered 95% intervals. Tasks are resampled; the intervals are stable across three bootstrap seeds (see the JSON). The token ratio is for the first arm over the second, over all tasks; on the middle group each ratio is within 0.03 of the value shown.

**ARC-AGI-1**

| Comparison | Tokens | All 99 tasks | Middle 37 (independent 10-agent pools) |
| --- | --- | --- | --- |
| 25 voters against 10 voters | 2.52 | +0.3 [−4.0, +4.7] | +1.5 [−7.6, +10.4] |
| 10-agent board against 10 voters | 1.14 | +6.1 [+2.0, +10.8] | +13.2 [+5.7, +20.8] |
| 10-agent board against 25 voters | 0.45 | +5.7 [+0.3, +11.4] | +11.7 [+0.9, +22.7] |
| 25-agent board against 25 voters | 1.42 | +10.8 [+4.7, +16.8] | +21.6 [+8.1, +35.1] |

**ARC-AGI-2**

| Comparison | Tokens | All 59 tasks | Middle 27 (independent 10-agent pools) |
| --- | --- | --- | --- |
| 25 voters against 10 voters | 2.52 | +8.5 [+2.8, +14.7] | +5.8 [−1.6, +13.6] |
| 10-agent board against 10 voters | 1.15 | +8.5 [+1.1, +15.8] | +8.5 [−1.9, +18.5] |
| 10-agent board against 25 voters | 0.46 | 0.0 [−6.2, +6.2] | +2.7 [−9.0, +14.9] |
| 25-agent board against 25 voters | 1.40 | +6.2 [−0.6, +13.6] | +9.9 [−4.9, +24.7] |

**Within the 25-agent pools**

| Task group | Tokens | Board against voting |
| --- | --- | --- |
| HILL-12 (ARC-AGI-1) | 1.43 | 83.3% against 30.6%: +52.8 [+30.6, +75.0] |
| NO-REWARD-12 (ARC-AGI-1) | 1.52 | 50.0% against 52.8%: −2.8 [−27.8, +19.4] |
| Hard tail, ARC-AGI-1 (24 tasks) | 1.44 | 16.7% against 6.9%: +9.7 [0.0, +20.8] |
| Hard tail, ARC-AGI-2 (32 tasks) | 1.43 | 8.3% against 3.1%: +5.2 [+1.0, +10.4] |

**Reading**

1. **On ARC-AGI-1, the extra tokens do not explain the board's advantage.**
   - 2.5 times the voting tokens buys essentially nothing (+0.3 [−4.0, +4.7]).
   - The 10-agent board uses 0.45 times the tokens of 25 voters and beats them: +5.7 over all tasks and +11.7 on the middle group.
   - Given that, the 25-agent board's +10.8 at 1.42 times the tokens is not plausibly a compute effect.
2. **The same token premium comes with opposite outcomes** on HILL-12 (+52.8) and NO-REWARD-12 (−2.8). The tokens do not produce the premium; the task does.
   - This bears on A11 and A13. At 25 agents, selection withheld the board on NO-REWARD in 8 of 8 seeds, even though boards spend more tokens there.
3. **On ARC-AGI-2, more voters do help** (+8.5 for 2.5 times the tokens).
   - The 10-agent board matches 25 voters (0.0) at 0.46 times their tokens, so it is the more token-efficient way to get that gain.
   - At 25 agents, however, the board's +6.2 (interval includes zero) cannot be separated from its 1.40 times the tokens with these data.
   - A token-matched test is the way to settle this: the prospective protocol in `docs/token_confirmation.md`, or a voting arm sized to the board's tokens.
4. **All of this is post hoc and across separate runs.** The 10- and 25-agent pools are different samples on the same tasks. It describes A10 and A12; it does not turn them into token-matched studies.

## 4. Selection check: corrections to the A12 write-up

**The problem**
- The 64 middle-difficulty tasks were chosen by the 10-agent curve's in-run solo rate (.05 to .50).
- The hard tail was defined by the atlas solo rate, which comes from the same pools: the three curve pools, plus the confirmation pools for 7 of the 56 tasks.
- So on those two groups, 10-agent accuracy from those pools is not an independent estimate: regression to the mean.
- The A12 comparison uses those pools for its 10-agent side: every block of `docs/a12_data/compare_10_25.json` (the 64 candidates), the band and hard-tail blocks of `compare_10_25_full.json`, and Figures 4, 6(c) and 11 of the outline. The "all candidates" block of `compare_10_25_full.json` covers all 158 tasks and is unaffected.
- Unaffected: all-task comparisons, every 25-agent value, and the evolution results.

**Middle group:** independent 10-agent confirmation pools (10 per task) against the selecting pools (3 per task):

| | Voting at 10 | Board at 10 | Premium at 10 | Premium at 25 | Change, 10 to 25 |
| --- | --- | --- | --- | --- | --- |
| ARC-AGI-1 (37), independent | 43.5% | 56.8% | +13.2 | +21.6 | +8.4 [−3.2, +20.1] |
| ARC-AGI-1, selecting (as reported) | 46.8% | 62.2% | +15.3 | +21.6 | +6.3 |
| ARC-AGI-2 (27), independent | 48.5% | 57.0% | +8.5 | +9.9 | +1.4 [−6.3, +9.0] |
| ARC-AGI-2, selecting (as reported) | 39.5% | 56.8% | +17.3 | +9.9 | −7.4 |

On independent pools, the ARC-AGI-2 premium on these tasks does not fall from 10 to 25 agents; it is flat (+8.5 to +9.9). The A12 statement that it falls (+17 to +10), and that voting rises from .40 to .54, came from the selecting pools. On independent pools, voting goes from .485 to .543. Over all tasks, where there is no selection, the A12 numbers stand: ARC-AGI-1 +6.1 to +10.8, ARC-AGI-2 +8.5 to +6.2.

**Hard tail**
- Every A10 10-agent pool on these 56 tasks fed the solve rate that put them in the hard tail. Seven of them also have confirmation pools, but those pools are part of that rate. So the A10 pools give no independent 10-agent estimate for this group. Fresh 10-agent pools, registered and run afterwards, now give one (section 6).
- The A10 10-agent values here are therefore not independent estimates. These are the board at 4.2% and premium 0.0 on ARC-AGI-1, and the board at 3.1% on ARC-AGI-2. The fresh pools give the board 6.9% and premium +4.2 [−1.4, +11.1] on ARC-AGI-1, and the board 7.3% and premium +4.2 [0.0, +9.4] on ARC-AGI-2.
- The within-25 comparison is unaffected: 16.7% against 6.9% on ARC-AGI-1.
- On the fresh 25-agent pools, a single agent solves 2.5% of the ARC-AGI-1 hard-tail tasks, against 1.5% in the pools that classified them. On ARC-AGI-2 the figures are 1.3% and 1.4%.
- With the fresh 10-agent pools (section 6), the premium grows from 10 to 25 agents by +5.6 [−5.6, +18.1] points on ARC-AGI-1 and +1.0 [0.0, +3.1] on ARC-AGI-2. Neither interval excludes zero.

**Solve-rate bins at 10 agents** (Figures 2, 6a and 6b, 11) come from pools that also fed the solve-rate axis and the candidate selection. Bin-level 10-agent values therefore carry some regression to the mean; the all-task values do not.

**The clustering test (claim 6) holds.** It used 13 pools per middle task at 10 agents: 3 selecting and 10 independent. With the independent pools only, the partial rank correlation is +0.355 with permutation p = .013, against the committed +0.303 and p = .031.

## 5. Files

- `docs/a12_token_audit/audit_{curve25_arc1, curve25_arc1_mid, curve25_arc2, rest25_arc1, rest25_arc1_mid, rest25_arc2}.json`: auditor outputs, unmodified.
- `docs/a12_token_audit/token_by_arm.json`: token and accuracy tables above, from `scripts/a12/token_by_arm.py`.
- `docs/a12_token_audit/clustering_vs_gain_confirm_only.json`: from `scripts/a12/clustering_vs_gain.py --confirm-only`.
- `docs/a12_token_audit/fresh10_hardtail_{arc1,arc2}_rows.jsonl` and `_summary.json`: curated copies of the section 6 runs' rows and summaries. `scripts/paper/make_figures.py` reads them for Figure 6(c).
- The original run directories (`runs/a12/*25_*`, `runs/probes/a10_curve_*`, `runs/probes/a10_confirm_*`) stay on the machine that ran them.

## 6. Registered follow-up: fresh 10-agent pools on the hard tail (registered 2026-09-27, before launch)

**Why.** Section 4 found that every 10-agent pool on the 56 hard-tail tasks fed the solve rate that classified them as hard. So the 10-agent values there (on ARC-AGI-1 the board at 4.2% and premium 0.0; on ARC-AGI-2 the board at 3.1%) are not independent estimates, and the 10-against-25 comparison on the hard tail has no independent 10-agent side. This follow-up draws fresh 10-agent pools on exactly those tasks. The 25-agent side (A12) is already independent and is not rerun. Kevin authorized the two runs on 2026-09-27.

**Tasks**
- `scripts/a12/fresh10_hardtail_arc1.json`: 24 ARC-AGI-1 tasks.
- `scripts/a12/fresh10_hardtail_arc2.json`: 32 ARC-AGI-2 tasks.
- The rule is the one in `scripts/a12/token_by_arm.py`: tasks present in both the A12 25-agent runs and the A10 10-agent curve runs, with atlas solo rate below .05. The two benchmarks are never pooled.

**Runs.** `scripts/a8/calibrate_a8.py`, unchanged, with the flags of the A10 confirmation runs except three pools per task (as in A12), concurrency 48 (as in A12), and new seeds, split files and output paths.
- Seeds 121001 (ARC-AGI-1) and 121002 (ARC-AGI-2). Neither appears anywhere under `runs/`, `scripts/` or `docs/`.
- Arms:
  - voting among the 10 proposals;
  - the grid board (`5+5_all`: 5 propose, 5 deliberate, every deliberator reads every proposal, deliberators decide);
  - the best board (`5+5_all_prc`: the same, with reasons and confidence posted);
  - both boards are also re-scored with everyone voting. There is no grid-only control.
- Calls: 20 per pool (10 proposals shared by all arms, 5 deliberators per board). That is 24 × 3 × 20 = 1,440 on ARC-AGI-1 and 32 × 3 × 20 = 1,920 on ARC-AGI-2. Expected wall time is about 1 to 1.5 hours.
- Commands, run together from the repository root:

```
nohup caffeinate -is ../evo-blackboard/.venv/bin/python -u scripts/a8/calibrate_a8.py --mode live --model openai/gpt-6-luna --max-tokens 32768 --reps 3 --seed 121001 --concurrency 48 --price-in 0.10 --price-out 0.50 --skip-blind-grid --split scripts/a12/fresh10_hardtail_arc1.json --out runs/a12/fresh10_hardtail_arc1 --arms 5+5_all 5+5_all_prc > runs/a12/fresh10_hardtail_arc1.log 2>&1 < /dev/null & disown
nohup caffeinate -is ../evo-blackboard/.venv/bin/python -u scripts/a8/calibrate_a8.py --mode live --model openai/gpt-6-luna --max-tokens 32768 --reps 3 --seed 121002 --concurrency 48 --price-in 0.10 --price-out 0.50 --skip-blind-grid --data-root data/arc_agi_2 --split scripts/a12/fresh10_hardtail_arc2.json --out runs/a12/fresh10_hardtail_arc2 --arms 5+5_all 5+5_all_prc > runs/a12/fresh10_hardtail_arc2.log 2>&1 < /dev/null & disown
```

**Fake test (done before this registration)**
- The same commands with `--mode fake` (a fake model, the real tasks) wrote `runs/a12/FAKE_fresh10_hardtail_{arc1,arc2}`. All 56 ids loaded: 72 pools and 1,440 calls, and 96 pools and 1,920 calls.
- The analysis script ran end to end on them. Its cross-check reproduced the committed hard-tail values of `token_by_arm.json` from the selecting and 25-agent pools.
- It stops rather than report a bad run: it stopped on a run marked `DO_NOT_CITE.md` and on a row whose k10 did not recompute from the logged proposals.
- The ARC-AGI-2 data root is proven by the ids. 31 of the 32 ARC-AGI-2 ids exist only in ARC-AGI-2, so a wrong root stops the run at the first of them. The 32nd, `da515329_00`, and one ARC-AGI-1 id, `aa4ec2a5_00`, have name twins in the other benchmark, which differ only in the order of their training pairs.

**Cost and stop rules**
- Expected cost about $15 to $20 by the account balance; hard ceiling $30.
  - The selecting pools' logged tokens for these tasks and arms come to $14.05 at list prices.
  - The balance has run above logged tokens before (A10: $222.91 by balance against $185.82 by tokens).
- The balance is read about every 10 minutes and appended to `runs/a12/fresh10_balance.log`.
- Both runs are killed (`pkill -f "runs/a12/fresh10_hardtail"`), and the work stops and is reported, if any of these happens:
  - the balance falls below $60;
  - spend since launch exceeds $30;
  - a Traceback appears in either log;
  - a ticker line shows failed calls above 10% of call records, once there are at least 200 records.
- Nothing is relaunched or extended: no whole-run retries, no extra arms, no other model calls.
- After the runs:
  - pools and calls must be 72 and 1,440 (ARC-AGI-1), and 96 and 1,920 (ARC-AGI-2);
  - a run whose failed-after-retry calls exceed 10% of its calls gets `DO_NOT_CITE.md`, and its numbers are not reported as results;
  - spend is the balance before minus the balance after, since the script's own cost line can undercount.

**Analysis** (`scripts/a12/hardtail_fresh10.py`, written and fake-tested before launch). It writes `docs/a12_token_audit/hardtail_fresh10.json` and prints a table. Per benchmark:
- Task-mean accuracy (mean over pools within a task, then over tasks):
  - fresh 10-agent pools: voting (`pure_sampling_10`), grid board (`5+5_all`), best board (`5+5_all_prc`), both boards with everyone voting, and the solo rate (k10/10);
  - the same fields from the selecting pools (the A10 curve runs, three per task);
  - A12 25-agent pools: voting, grid board (`half_all`), best board (`half_all_prc`), and the solo rate (k_all/25).
- Contrasts: per-task differences, with the task-clustered bootstrap of `token_by_arm.py`. `boot()` is imported unchanged: B = 10,000, seeds 20260927, 1 and 2, and the estimate and all three 95% intervals are reported.
  - best board 25 minus best board 10 (fresh);
  - voting 25 minus voting 10 (fresh);
  - premium growth, (b25 − v25) − (b10 − v10), fresh;
  - b10 − v10 (fresh), b10 − v25, and b25 − v25;
  - fresh minus selecting, for each 10-agent field and for the premium. This is the size of the regression to the mean.
- Tokens per group in the fresh runs, with the attribution of `token_by_arm.py`: voting = the 10 proposal calls; best board = proposal slots 0 to 4 plus the 5 deliberators of `5+5_all_prc`. Input, output and total, and the board/voting ratios.
- The results are descriptive, with no thresholds and no success criterion.
  - The fresh pools replace the non-independent 10-agent hard-tail values as the 10-agent side of the 10-against-25 comparison.
  - The selecting-pool values are kept only to measure the regression.

**Texts updated afterwards.** The results are appended to this section. Then only the caveats saying that no independent 10-agent hard-tail estimate exists are replaced, with the fresh values and a pointer here:
- the hard-tail bullets of section 4 above;
- the "Selection check (added 2026-09-27)" paragraph of `docs/exploratory_a12_reward_curve_25_agents_2026-09-25.md`;
- in the paper outline (internal draft, not included in the public release): claim 5's status cell, and the caveat lines of Figure 6(c) and Figure 11;
- the same two figure caveat lines in the figure gallery (internal, not included in the public release), which has no claims ledger. They are edited by hand. The gallery script is not rerun, since it would overwrite the hand-edited Figure 1 note.

No other claim text is changed. If the fresh numbers call for other wording changes, including to claim 5 itself, they are recommended, not made.

### Results (added 2026-09-27, after both runs finished)

**Runs.** Both runs finished without a stop rule firing, and nothing was relaunched.
- ARC-AGI-1: launched 14:01, finished 14:30. 72 pools and 1,440 calls; 0 calls failed after retry, 0 retried, 0 length-outs, 0 transport retries. There were 18 parse errors (unreadable answers, which abstain, as in A10).
- ARC-AGI-2: finished 14:39. 96 pools and 1,920 calls, with the same zeros and 58 parse errors. Calls on ids that exist only in ARC-AGI-2 succeeded, so the data root took effect.
- Spend: $13.82 by this key's usage counter. This deviates from the registered measure (the balance before minus the balance after), for the following reason:
  - The account balance fell $14.21 from launch to four minutes after the runs ended ($377.60 to $363.39).
  - But another key on the same account was spending at the same time. After the runs ended, the balance kept falling by about $0.02 a minute while this key's usage stayed flat, so the balance difference is only an upper bound.
  - This key's usage for the UTC day (from 20:00 EDT the evening before) is $13.82. Neither local evo-blackboard checkout has any other run in that window. The readings are in `runs/a12/fresh10_balance.log` and `runs/a12/fresh10_key_usage.log`, on the machine that ran the runs.
  - The runs' own cost lines, at list price, add up to $14.21 ($6.24 and $7.97).
- All of the analysis script's checks passed:
  - task sets, and three pools per task in each source;
  - 20 calls per pool;
  - each pool's k10 recomputed from the logged proposals against its own benchmark's answers;
  - the cross-check against `token_by_arm.json`.
- Output: `docs/a12_token_audit/hardtail_fresh10.json`.

**Accuracy** (task means: percent of pools right, three pools per task in every row; in parentheses, the count of right pools, or of right answers for the solo rate):

| ARC-AGI-1, 24 tasks | Voting | Grid board | Best board | Solo rate |
| --- | --- | --- | --- | --- |
| 10 agents, fresh pools | 2.8% (2 of 72) | 2.8% (2) | 6.9% (5) | 1.7% (12 of 720 answers) |
| 10 agents, selecting pools (A10 curve) | 4.2% (3) | 6.9% (5) | 4.2% (3) | 1.5% (11 of 720) |
| 25 agents (A12) | 6.9% (5) | 11.1% (8) | 16.7% (12) | 2.5% (45 of 1,800) |

| ARC-AGI-2, 32 tasks | Voting | Grid board | Best board | Solo rate |
| --- | --- | --- | --- | --- |
| 10 agents, fresh pools | 3.1% (3 of 96) | 6.2% (6) | 7.3% (7) | 1.1% (11 of 960 answers) |
| 10 agents, selecting pools (A10 curve) | 1.0% (1) | 5.2% (5) | 3.1% (3) | 1.4% (13 of 960) |
| 25 agents (A12) | 3.1% (3) | 8.3% (8) | 8.3% (8) | 1.3% (32 of 2,400) |

- With everyone voting, the fresh 10-agent boards score:
  - on ARC-AGI-1, the same as when deliberators decide (grid 2.8%, best 6.9%);
  - on ARC-AGI-2, slightly lower (grid 5.2%, best 6.2%).
- The atlas solo rate that classified these tasks averages 1.2% on ARC-AGI-1 and 0.8% on ARC-AGI-2.

**Contrasts** (points; every 10-agent value from the fresh pools; task-clustered 95% intervals, seed 20260927):

| Comparison | ARC-AGI-1 (24 tasks) | ARC-AGI-2 (32 tasks) |
| --- | --- | --- |
| Best board, 25 minus 10 | +9.7 [0.0, +20.8] | +1.0 [−2.1, +4.2] |
| Voting, 25 minus 10 | +4.2 [−2.8, +11.1] | 0.0 [−4.2, +4.2] |
| Premium growth, (b25 − v25) − (b10 − v10) | +5.6 [−5.6, +18.1] | +1.0 [0.0, +3.1] |
| Premium at 10 agents, b10 − v10 | +4.2 [−1.4, +11.1] | +4.2 [0.0, +9.4] |
| 10-agent board against 25 voters, b10 − v25 | 0.0 [−8.3, +8.3] | +4.2 [−1.0, +10.4] |
| Premium at 25 agents, b25 − v25 | +9.7 [0.0, +20.8] | +5.2 [+1.0, +10.4] |

**Fresh minus selecting 10-agent pools** (points): how far the pools that classified the tasks were from fresh pools.

| 10-agent value | ARC-AGI-1 | ARC-AGI-2 |
| --- | --- | --- |
| Voting | −1.4 [−6.9, +2.8] | +2.1 [−2.1, +6.2] |
| Grid board | −4.2 [−8.3, 0.0] | +1.0 [−4.2, +7.3] |
| Best board | +2.8 [−5.6, +12.5] | +4.2 [−1.0, +10.4] |
| Grid board, everyone votes | −1.4 [−6.9, +4.2] | +1.0 [−6.2, +8.3] |
| Best board, everyone votes | +2.8 [−5.6, +12.5] | +3.1 [−1.0, +7.3] |
| Solo rate | +0.1 [−1.0, +1.4] | −0.2 [−1.5, +0.9] |
| Premium (best board minus voting) | +4.2 [−2.8, +12.5] | +2.1 [0.0, +5.2] |

Seeds 1 and 2 give the same intervals as seed 20260927, except for five that move by one pool:
- ARC-AGI-1, premium at 10 agents: [−2.8, +11.1] and [−1.4, +12.5];
- ARC-AGI-1, 10-agent board against 25 voters: [−8.3, +9.7] for both;
- ARC-AGI-1, voting, fresh minus selecting: [−5.6, +2.8] for both;
- ARC-AGI-1, grid board, fresh minus selecting: [−8.3, 0.0] and [−9.7, 0.0];
- ARC-AGI-2, best board with everyone voting, fresh minus selecting: [−1.0, +8.3] and [−1.0, +7.3].

**Tokens per group in the fresh runs** (thousands; input + output = total, each rounded separately; attribution as in section 2):

| Hard tail, 10 agents | Voting | Board | Board / voting: total | input | output | list price |
| --- | --- | --- | --- | --- | --- | --- |
| ARC-AGI-1 (72 pools) | 54.2 + 75.0 = 129.1 | 78.7 + 70.3 = 149.0 | 1.15 | 1.45 | 0.94 | 1.00 |
| ARC-AGI-2 (96 pools) | 49.0 + 71.9 = 120.8 | 71.9 + 67.4 = 139.3 | 1.15 | 1.47 | 0.94 | 1.00 |

These are close to the all-task ratios at 10 agents in section 2 (1.14 and 1.15).

**Reading.** This is descriptive. No arm is right in more than 12 pools of a benchmark, so one pool moves a value by 1.4 points on ARC-AGI-1 and 1.0 on ARC-AGI-2.
1. **The regression to the mean was small.**
   - Every fresh 10-agent value is within 4.2 points of the selecting-pool value, and every fresh-minus-selecting interval includes zero or touches it.
   - The single-agent rate barely moved: 1.5% to 1.7% on ARC-AGI-1, and 1.4% to 1.1% on ARC-AGI-2.
   - The 10-agent premium moved most. On ARC-AGI-1 it went from 0.0 to +4.2: the best board rose from 4.2% to 6.9%, and voting fell from 4.2% to 2.8%. On ARC-AGI-2 it went from +2.1 to +4.2.
2. **On ARC-AGI-1, the fresh pools do not separate the board's premium at the two group sizes.**
   - The 25-agent board still solves more of these tasks than a fresh 10-agent board: 16.7% against 6.9%, +9.7 [0.0, +20.8].
   - But voting also gains with size (+4.2 [−2.8, +11.1]), and the 10-agent board already has a positive premium, +4.2 [−1.4, +11.1].
   - The premium grows by +5.6 [−5.6, +18.1], an interval that includes zero. The fresh 10-agent board matches 25-agent voting (both 6.9%).
   - So these data do not support the outline's claim 5 wording, "At 25 agents the payoff region extends into problems individuals almost never solve", as a size effect. The board's premium on these tasks is positive at both sizes and larger at 25, and the difference is within noise. Claim 5, Figures 6(c) and 11, and the A12 reading were revised accordingly on 2026-09-27.
   - What stands is the within-25 comparison: board 16.7% against voting 6.9%, +9.7 [0.0, +20.8], an interval that touches zero.
3. **On ARC-AGI-2, the premium hardly changes with group size on the hard tail.** The premium is +4.2 [0.0, +9.4] at 10 agents and +5.2 [+1.0, +10.4] at 25, a growth of +1.0 [0.0, +3.1]. Voting is 3.1% at both sizes.
4. The intervals are wide relative to the effects, most of all on ARC-AGI-1. The 10-agent side is now independent, but the hard tail stays a comparison of a handful of right pools.

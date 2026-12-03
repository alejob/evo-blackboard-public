# A5: the recognition sweep (design, registered before launch)

Exploratory series, Kevin's worktree. Condition `recognition_sweep_a5_v1`. Never pooled with A3, A4, or any v3 condition. Drafted 2026-09-22 after the A4 held-out result and the two planted-board probes.

## 1. Question

A4 showed that within one difficulty band Luna's board premium is task-specific: on four held-out peak tasks the rationale board gained 30 to 50 points and on the rest nothing. The separating quantity, measured on the same data, was recognizability: when one or two of five proposers held the correct answer, deliberators recovered it 100 percent of the time on the hill tasks and 14 to 17 percent on the others. Pappu et al. (arXiv 2609.22682, 2026-09-19) report the benchmark-level analogue ("demonstrability", a judge-panel rating) and find it predicts team gains across eight benchmarks. A5 measures recognizability per task, behaviourally, on real boards, for two models on the same tasks, with difficulty alongside, so the payoff surface can be drawn in two dimensions.

Two planted-board probes (2026-09-22, about $10) showed that a board of the true answer plus four distinct wrong proposals does not measure this: five draws per task, correlation 0.25 with natural-board recovery, and the score mostly tracks solving ability. The instrument is the natural one: recovery on real pools.

## 2. Definitions (per task, per model)

- `p_blind`: single-worker accuracy, from the pools of this run (20 pools x 10 proposals = 200 draws), pooled with the sweep's 30.
- `premium(arm)`: accuracy of the arm minus `pure_sampling_10` on the same 20 pools.
- `recovery`: among pools where 1 or 2 of the first 5 proposals are correct, the fraction where the `5+5_prc` group's final answer is correct. Reported with its count; tasks with fewer than 4 such pools are reported but flagged thin.
- `vote_rescue`: among pools where 1 to 4 of 10 proposals are correct, the fraction where `pure_sampling_10` is correct (the coherence of wrong answers, inverted).
- `recognition` (the registered quantity): `recovery` minus `vote_rescue`, the board's recognition gain over what a plurality already recovers.

## 3. Design

Same machinery as the 2026-09-20 sweep (`scripts/structure_probe.py`): shared blind pools, arms `pure_sampling_10`, `5+5_grid`, `5+5_prc`, `8+2_everyone_prc`; 20 replicate pools per task (the sweep used 3). Tasks: every sweep task with solo accuracy in [0.02, 0.95) for that model (`scripts/a4/split_a5_luna.json`, `split_a5_dsv41.json`), so that low-k pools can occur. Luna medium effort, 16,384 tokens; DeepSeek V4.1 Flash at concurrency 12 with the 10 percent failed-call guard, 32,768 tokens. Chunked launches with `setsid` and `caffeinate -is`, as in the sweep.

## 4. Registered predictions

- **P1.** Per task, `recognition` predicts `premium(5+5_prc)` better than `p_blind` does: the task-level Spearman correlation of premium with recognition exceeds its correlation with any function of `p_blind` (linear, or the sweep's binned curve), for both models, with task-bootstrap intervals.
- **P2.** Recognition is not a function of difficulty: within each `p_blind` band of width 0.2 that holds at least 10 tasks, recognition's interquartile range exceeds 0.3, for both models.
- **P3.** The model contrast is a voting effect, not a recognition effect: pooled over tasks with `p_blind` in [0.2, 0.7), DeepSeek's `recovery` is within 0.10 of Luna's, while DeepSeek's `vote_rescue` is at least 0.20 below Luna's (the sweep's provisional values: recovery 0.72 to 0.84 vs 0.68 to 0.77; vote rescue 0.18 to 0.35 vs 0.25 to 0.66).
- **P4, reported without a threshold.** The two-dimensional map of `premium(5+5_prc)` over (`p_blind`, `recognition`) for each model; the location of the region where the premium exceeds +0.15.

What would falsify the recognizability account: P1 fails for both models, with premium tracking difficulty at least as well as recognition.

## 5. Cost and time

Calls per pool: 10 (shared proposals) + 5 + 5 + 2 (deliberators) = 22. Luna: 75 tasks x 20 pools x 22 calls = 33,000 calls at about $0.0075 = about $250. DeepSeek: 89 tasks x 20 x 22 = 39,200 calls at about $0.004 = about $160 including retries. About $410 total at list price; the 2026-09-20 sweep's measured rates were within 10 percent of the estimates. Wall clock about 6 to 8 hours for Luna in chunks; DeepSeek 12 to 20 hours at its OpenRouter pace. If the account holds less, Luna runs first and DeepSeek follows.

## 6. Guards

Reconciliation per chunk; transport failures retried once and flagged; any chunk with more than 10 percent failed calls after retry is quarantined with DO_NOT_CITE and rerun once at lower concurrency; tasks still failing the guard are excluded and listed. Secret scan before commits. Nothing here pools with earlier conditions; the sweep's 3-pool values are used only as the provisional numbers quoted in P3.

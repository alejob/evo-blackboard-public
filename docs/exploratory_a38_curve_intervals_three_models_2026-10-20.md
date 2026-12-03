# A38: the board against voting, with intervals, for three models on the same tasks (2026-10-20; descriptive)

Descriptive. Computed on 20 October, after all three models' curves were published; nothing here was registered in advance. Alejandro's export of 20 October (`runs/a16/cerberos/kevin_handoff_20261020/`, pull request 37) supplied Gemma's per-pool rows; Haiku's and Luna's rows were already in the repository.

**What is compared.** On each pool (N independent answers to one task), the board with reasons and confidence (5 + 5 at 10 agents, 13 + 12 at 25) against voting among all N, on the same answers. Mean over pools of board minus voting; task-clustered bootstrap intervals (10,000 draws, seed 20261020). Script: `scripts/a38/curve_intervals.py`; output `docs/a38_data/intervals.json`. The "middle band" is each model's own: tasks whose in-run single-agent rate on that curve is between .05 and .50.

## All 158 tasks (points; 95% interval)

| | Gemma 4 31B, 10 agents | Gemma, 25 agents | Haiku 5.5, 10 agents | Haiku, 25 agents | Luna 6, 10 agents |
| --- | --- | --- | --- | --- | --- |
| ARC-AGI-1 (48 tasks) | +2.8 [−0.7, +6.9] | +0.7 [−5.6, +7.6] | +2.1 [−3.5, +8.3] | +7.6 [+2.1, +13.2] | +7.6 [+1.4, +13.9] |
| ARC-AGI-1, middle list (51) | +3.3 [−0.7, +7.8] | +2.6 [−1.3, +7.2] | +1.3 [−2.0, +4.6] | −1.3 [−5.9, +2.0] | +4.6 [−0.7, +10.5] |
| ARC-AGI-2 (59) | +4.0 [−0.6, +9.6] | +2.3 [−0.6, +6.8] | +3.4 [−0.6, +7.9] | +4.0 [−1.1, +9.6] | +8.5 [+1.7, +15.8] |
| **All 158** | **+3.4 [+0.8, +6.1]** | +1.9 [−0.8, +4.9] | +2.3 [−0.2, +5.1] | **+3.4 [+0.4, +6.3]** | **+7.0 [+3.4, +10.8]** |

## Each model's middle band (curve pools only)

| | Gemma, 10 | Gemma, 25 | Haiku, 10 | Haiku, 25 | Luna, 10 |
| --- | --- | --- | --- | --- | --- |
| Tasks | 37 | 35 | 39 | 38 | 64 |
| Board minus voting | **+9.9 [+0.9, +19.8]** | +4.8 [−6.7, +17.1] | +6.8 [−1.7, +16.2] | +7.9 [−4.4, +18.4] | **+16.2 [+7.3, +25.0]** |

## Reading

- **The board beats voting on all three models,** but by different amounts. Over all 158 tasks the gain is established for Gemma at 10 agents (+3.4 points), Haiku at 25 (+3.4) and Luna at 10 (+7.0); for Gemma at 25 and Haiku at 10 the intervals include zero.
- **Luna's board gains about twice what the others' do,** over all tasks and in each model's own middle band (+16 against +7 to +10).
- **Gemma at 10 agents pays in its middle band** (+9.9, interval above zero) on 37 tasks.
- **10 against 25 agents is not a clean size comparison for Gemma** (Alejandro's caution): the curves used different context settings and some pools combine recovered runs. Within a pool the comparison is paired, so this does not bias board minus voting.
- **Not token-matched.** Both arms use the same number of calls (10 or 25), but deliberators read longer prompts. Token-matched comparisons need the token counts per arm, which the published rows do not carry.

## Gemma's task classes (from the export, A25/A28 rules)

Easy 46, Hill 32, Hard 74, Trap 6 (Haiku: 61, 31, 31, 35; Luna: 49 easy and 13 traps on its own classes). Gemma's wrong answers rarely agree, so a three-role evolution on Gemma would have only 6 trap tasks. The board's evolution, on cells chosen by the A10 rule, is the natural next step for Gemma.

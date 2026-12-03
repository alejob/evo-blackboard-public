# A4 interim results: one seed per band, Luna (2026-09-22)

Design: `docs/exploratory_a4_two_band_evolution_luna_2026-09-21.md`. Runs under `runs/a4_two_band/`. One seed per band was run (balance did not cover two); the design calls for two, so nothing here is final. All runs: zero failed calls, reconciliation ok. Spend: evolution $110 + $80, confirmations $38 + $26, held-out $33; about $290.

## 1. Evolution runs

| | Peak band, seed 81001 | Flat band, seed 83001 |
| --- | --- | --- |
| In-run blind accuracy (one Luna) | 0.13 | 0.44 |
| Voting on shared pools, gens 5 to 7 | 0.333 | 0.764 |
| Selection minus control, gens 5 to 7 | +0.012 [-0.014, +0.035] | +0.020 [-0.012, +0.052] |
| Selection arm gens 5 to 7: reasons on board | 89 percent (control 86) | 47 percent (control 78) |
| Selection arm gens 5 to 7: 6 or fewer proposers | 36 percent (control 78) | 92 percent (control 31) |
| Champion by the A3 rule | 5 propose, 5 deliberate, reasons and confidence, everyone votes | 4 propose, 6 deliberate, reasons and confidence, everyone votes, verify first |

P5 (selection beats control in every run) did not hold in either run; both control arms kept a strong genotype in their random elites throughout. P4 (structure) did not hold as written: reasons on the board separated the bands in the predicted direction, but deliberator count went the other way.

## 2. Confirmation on fresh pools (240 per band; task-clustered intervals)

| Arm minus voting | Peak band (voting 0.300) | Flat band (voting 0.775) |
| --- | --- | --- |
| Selection champion | +0.008 [-0.08, +0.10] | +0.108 [+0.03, +0.19] |
| Hand-written 5+5, bare grids | -0.008 [-0.09, +0.06] | +0.125 [+0.04, +0.23] |
| Control champion | -0.021 [-0.11, +0.07] | +0.092 [+0.00, +0.20] |

P1 (peak premium minus flat premium at least +0.08): failed; the difference is about -0.10. P2 failed, P3 failed.

## 3. Held-out band tasks (the sweep's four arms at 10 pools per task)

| Arm minus voting | Peak held-out, 9 tasks, 90 pools (voting 0.267) | Flat held-out, 10 tasks, 100 pools (voting 0.78) |
| --- | --- | --- |
| 5+5 bare grids | +0.089 [-0.02, +0.20] | +0.080 [+0.01, +0.15] |
| 5+5 reasons and confidence | **+0.222 [+0.10, +0.34]** | +0.100 [+0.04, +0.16] |
| 8+2 everyone votes | +0.111 [+0.04, +0.18] | +0.090 [+0.03, +0.15] |
| Peak selection champion (separate run) | +0.089 [-0.06, +0.23] | not run |

Per task on the peak held-out set, the rationale board gains 30 to 50 points on four tasks (845d6e51, 2037f2c7, c87289bb, 55783887) and nothing on the other five. The four are tasks the sweep had already flagged at three pools each. Pooled over all 21 peak-band tasks, the peak selection champion is +0.030 [-0.05, +0.11] over voting.

## 4. Reading

1. The flat-band result is robust across both task sets: at fail 50 to 70 percent, any deliberative structure is worth +8 to +12 over voting for Luna, and selection found it and converged on deliberation.
2. The peak band splits by task, not by difficulty. Within the same blind-accuracy band, some tasks give the rationale board +30 to +50 and most give nothing. The 12-task evolution draw, made by difficulty alone as the design required, landed mostly on the second kind, so the population had no hill to climb and found none. The held-out draw landed on the first kind. Difficulty is therefore a weak placement variable for Luna at the hard end; there is a task-type factor the curve does not carry.
3. The sweep's per-task gaps at three pools were signal, not noise: the tasks it flagged reproduced at ten pools. The band means it reported were right about the flat region and unstable at the peak because six tasks with one factor unaccounted for cannot fix a bin height.
4. The evolutionary claim survives in a weaker form: selection climbed where a hill existed (flat band) and found nothing where the drawn tasks had none (peak pool). It has not yet been shown climbing the tall hill, because the tall hill was in the held-out set.

## 5. What to run next (needs about $300)

- A peak-band run on the tasks that carry the hill: evolution on the 9 held-out peak tasks plus the 3 evolution-pool tasks with the largest confirmed gaps, two seeds, control arm. This is selection by measured premium, so it must be registered as such: it tests whether selection climbs a known hill, not where hills are.
- The second flat seed (84001), to replicate the one clean result.
- Then the DeepSeek twin, where the sweep's hill rests on about fifty tasks and this problem should not arise.

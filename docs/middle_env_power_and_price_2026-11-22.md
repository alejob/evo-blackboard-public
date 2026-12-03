# Luna middle environment: power and price (offline, 22 Nov 2026)

Status: offline check only, no calls made, nothing registered. Kevin (22 Nov): "Yes, run the power and price check." It answers test 1 of Alejandro's briefing of 22 Nov ("Division of Labor Where It Pays"): add a middle environment to A28, where the plain board pays and the advocate adds little.

Script `scripts/middle_env/power_and_price.py` (sha256 94e53352...8c7a). Output `docs/middle_env_data/power_and_price.json` (sha256 1f8d807f...61d2). It uses A28's own code and bank unchanged (A10's 474 pools and A22's advocate outcomes). Raw call logs are read from the `~/Desktop/evo-blackboard-a2` checkout through links in `runs/`. It reproduces A28's own check: Trap S_board 0.729 against A28's 0.732, Hill S_adv 0.406 against 0.419. P2 power on Trap minus Hill came out 0.70 to 0.76 here against A28's 0.57. Power figures near a threshold carry about ±0.15 of simulation noise.

## The middle environment
- **Definition.** It is A28's Hill band (Luna solo rate 0.05 to 0.5, trap tasks excluded), cut to the tasks where Luna's wrong answers rarely pile up. The cut is A25's p_wrong_consensus (the chance that 3 of 5 posted answers agree on the same wrong grid) at 0.05 or below. That leaves 35 tasks.
- **When it was fixed.** The cut uses proposer answers only and was fixed before any board outcome on these tasks was looked at.
- **Sensitivity.** Cuts of 0.02 (26 tasks) and 0.10 (42 tasks), and the whole Hill band (51 tasks).

**Bank payoffs (points, task-clustered 95% intervals):**

| Environment | Tasks | Board minus voting | Advocate minus board |
| --- | --- | --- | --- |
| Middle (cut 0.05) | 35 | +8.6 [−3.8, +21.0] | +1.0 [−1.9, +3.8] |
| Whole Hill band (A28's candidate) | 51 | +14.4 [+4.6, +24.2] | +3.3 [0.0, +7.2] |
| Trap | 13 | +20.5 [+7.7, +35.9] | +7.7 [0.0, +15.4] |
| Easy | 49 | +1.4 [−1.4, +4.1] | 0.0 [−2.0, +2.0] |

**The cut cost us part of the board's payoff.** It removes the advocate's payoff, but it also removes about 40% of the board's. The board pays most where wrong answers pile up, which is also where the advocate pays.

## Simulated evolution (2,000 replays per cell; A28's rules, 12 generations, 36 boards per generation)

Under A28's tie rule (ties go to the genotype with more evaluations, usually the incumbent), selection arm, averaged over generations 1 to 11:

| Environment | Board share | Advocate's share among boards | Advocate share under random parents (drift) |
| --- | --- | --- | --- |
| Middle (cut 0.05) | 0.59 | 0.23 | 0.29 |
| Trap | 0.73 | 0.57 | 0.28 |
| Easy | 0.32 | 0.14 | 0.30 |

The predicted pattern appears: boards spread in Middle and the advocate does not.

**Power (banked effect / half of it), Middle at cut 0.05:**

| Seeds per environment | P1: Middle minus Easy, board | P1b: within Middle, selection minus random parents | P2: Trap minus Middle, advocate |
| --- | --- | --- | --- |
| 24 | 0.78 / 0.94 | 1.00 / 0.96 | 1.00 / 0.52 |
| 36 | 0.92 / 0.99 | 1.00 / 0.99 | 1.00 / 0.76 |
| 48 | 0.97 / 1.00 | 1.00 / 1.00 | 1.00 / 0.89 |

**With ties broken at random**, the briefing's neutral rule:
- P1 falls to 0.41, 0.53 and 0.68.
- P1b stays at 1.00.
- P2 is 0.94, 0.99 and 1.00 (0.55, 0.70 and 0.84 at half the effect).

The reason is that under random ties boards also spread on Easy: board share 0.50, against 0.32 under A28's rule and 0.32 under no payoff at all. Two things push them up. One is a small real edge on Easy (+1.4 points). The other is A28's tie rule, which works for the incumbent voter. So part of A28's finding that "on easy tasks most populations stayed voters" comes from the tie rule. **The comparison with Easy is the weak spot; the within-Middle contrast and the Trap-minus-Middle contrast are robust.**

## Pre-launch payoff check on fresh pools
Simulated with fresh pools drawn as in the bank:
- **Board's payoff in Middle.** The task-clustered interval stays about 26 points wide whether we use 6, 10 or 20 pools per task, because it is limited by the 35 tasks. Its lower end clears zero only about 5% of the time.
- **Advocate's payoff in Middle.** The interval is about 7 points wide. Its upper end falls below +5 points about 64% of the time, and below +3 points only 8% to 23% of the time.

So the check cannot serve as a pass/fail gate on these tasks. It can serve as a drift check: has Luna changed since October? Price at list, 10 fresh pools per task: Middle $6.36, Trap $2.24, Easy $5.23, about $14 for all three.

## Price (list; this key has run at 0.96 of list)
- **Per population:** Middle $6.94 (upper bound $7.85), Trap $5.95, Easy $3.23. A28's bank predicted $6.04 and $3.20; its live run matched, at $221.62 for 24 + 24 seeds.

| Design | 24 seeds | 36 seeds | 48 seeds |
| --- | --- | --- | --- |
| Middle only (compared with A28's October Trap and Easy) | $165 | $248 | $330 |
| All three environments run together | $387 | $581 | $775 |

- **Balance:** OpenRouter $327.58 on 22 Nov. A28's stop floor was $60.
- **Run time:** about 2 hours for Middle alone at 36 seeds; about 6 hours for all three at 36 seeds (A28 took 161 minutes for 48 populations).

## What a registration would need to decide
1. The design. Middle alone is cheaper but compares against a 7-week-old run, so it needs the drift check. All three together is the clean design but needs a top-up of about $300 to $350.
2. Seeds. 36 per environment gives P1b 1.00, P2 1.00 (0.76 at half the effect) and P1 0.92.
3. The primary board test. Replace P1 (Middle minus Easy) with P1b (within Middle, selection minus random parents). P1b does not depend on the tie rule. Keep Middle minus Easy as secondary.
4. The tie rule. Keep A28's rule as primary, so the three environments match A28, and register random ties as a sensitivity analysis to be reported either way.
5. The fresh-pool check is a drift check only, not a go/no-go gate on the payoffs.

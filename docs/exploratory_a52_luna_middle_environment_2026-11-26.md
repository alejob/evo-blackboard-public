# A52: does selection stop at the plain board where the advocate adds little? (registered 2026-11-26)

> **Status: registered before any full-run call (2026-11-26, 23:31 EST).** The thresholds, power and price were computed offline from banked data. The code was fake-tested at full size, reviewed, and smoke-tested live. The pre-launch drift check has run (below). Results will be appended below; nothing above them changes.

Exploratory. Condition `a52_luna_middle_environment_v1`. This is test 1 of Alejandro's briefing of 22 Nov ("Division of Labor Where It Pays"), with the design he agreed to on 25 Nov: "I'd start with the middle environment alone at 36 seeds (about $250), using the October easy and trap runs as reference points. I'd keep selection versus random parents within the middle environment as the primary test, use the A28 tie rule for comparability, and preregister random tie-breaking as a sensitivity analysis. The fresh-pool check makes sense as a check for drift, not as a pass/fail gate. If the October runs no longer look comparable, I'd revisit the three-environment rerun rather than lean on those cross-environment contrasts." The offline check behind it is `docs/middle_env_power_and_price_2026-11-22.md`. Kevin's go, 26 Nov: "Everything is approved once he has the registration."

## Why

A28 (October) showed the division of labor assembling in one run where both roles pay: on trap tasks, voters gave way to boards and then boards gained the devil's advocate. On easy tasks, voting held. It did not show the step between them: an environment where the board pays but the advocate adds little. If selection tracks payoffs, the board should spread there and the advocate should spread much less than on trap tasks.

## Design (`scripts/a52/middle_evolve.py`, `scripts/a52/common.py`)

A28's runner, rules, prompts, model and settings are unchanged except as listed.

- **The Middle environment:**
  - It is A28's middle-difficulty band (Luna's solve rate 0.05 to 0.5 over all its banked proposer answers, trap tasks excluded), cut to the tasks where Luna's wrong answers rarely pile up.
  - The cut is A25's p_wrong_consensus at 0.05 or below: the chance that 3 or more of 5 posted answers agree on the same wrong grid. That leaves **35 tasks** (ids in `docs/a52_data/thresholds.json`).
  - The cut uses proposer answers only. It was fixed on 22 Nov before any board outcome on these tasks was looked at.
- **Bank payoffs on Middle (points, task-clustered, over all pools):** board minus voting +8.6 [−3.8, +21.0]; advocate minus plain board +1.0 [−1.9, +3.8].
  - For comparison, Trap: +20.5 and +7.7. Easy: +1.4 and 0.0.
  - The cut also removes about 40% of the board's payoff on the whole band (+14.4).
- **Three arms in lockstep on the same boards:**
  - **selection:** A28's rule, with ties going to the genotype with more evaluations (usually the incumbent), then index. This is the primary arm.
  - **selection with random ties:** the same rule, but ties are broken at random. This is the registered sensitivity analysis.
  - **random parents:** A28's control.
  - Each institution runs once per board per generation and is shared by every arm. The third arm adds calls only when it holds a phenotype neither other arm holds. With two arms the code is A28's evolution call for call, which `tests/test_a52_middle.py` checks.
- **Unchanged from A28:**
  - genes, phenotypes and the triggered advocate;
  - 12 generations, population 12, top 4 kept, crossover, per-gene flip 0.1;
  - 36 boards per generation, each 10 of Luna's banked answers on a task drawn uniformly from the environment, first 5 posted;
  - every group starts as a pure voter.
- **Model and scale:**
  - GPT-6 Luna (`openai/gpt-6-luna`) at medium effort, max output 32,768 tokens.
  - **Seeds 152101 to 152136** (36 populations), call-seed tag 152100.
- **Trap and Easy are not rerun.** They are A28's October runs (seeds 128101 to 128124, selection arm, A28's tie rule), read from `docs/a28_data/evolve`.

## Endpoints (`scripts/a52/analyze.py`; thresholds from `scripts/a52/thresholds.py`, `docs/a52_data/thresholds.json`)

**The statistics.** These are A28's, computed per arm.
- **S_board:** the mean over generations 1 to 11 of the arm's board share.
- **S_adv:** the mean over the same generations, among those with any board group, of the advocate's share among board groups.

**The tests.** There are two primaries, so each threshold is a null's 97.5th percentile (3,000 replays per environment and mode on the banked pools, with A52's exact rules and arms).

| Test | Contrast | Null | Threshold | Power (banked effect / half) |
|---|---|---|---|---|
| **P1b, primary:** the board spreads in Middle beyond drift | 36-seed mean, in Middle, of S_board(selection) − S_board(random parents) | no institution pays | **0.113** | 1.00 / 0.99 |
| **P2, primary:** the advocate spreads more where it pays | mean S_adv(Trap, A28's 24 seeds) − mean S_adv(Middle, 36 seeds) | the advocate adds nothing | **0.138** | 1.00 / 0.94 |
| P1, secondary: more board in Middle than on Easy | mean S_board(Middle) − mean S_board(Easy, A28's 24 seeds) | no institution pays in Middle; Easy as observed in October | 0.237 | 1.00 / 1.00 |
| P1b_rt, sensitivity: P1b under random ties | as P1b, with the random-ties selection arm | no institution pays | 0.175 | 1.00 / 0.99 |

**Which null sets each threshold.** A review before registration found that A28's nulls do not match the live run on one point, so each test was computed under every null below, and **the registered threshold is the largest** (`registered_thresholds` in the JSON).
- **A28's null:** a replaced outcome is drawn from an independent pool of the same task on every board. This is how A28's thresholds were computed.
- **The live-like null:** the same, except that on a board without a consensus the advocate board's outcome is the plain board's, as it is in the live run and in the bank. In Middle about nine boards in ten have no consensus, so this matters here.
- **October-anchored (P1 only):** the Easy side is a bootstrap of October's 24 observed seed values (mean 0.139) instead of a replay. The replay predicts 0.31 for Easy, which October did not show.

| Test | A28's null | Live-like null | October-anchored | Registered |
|---|---|---|---|---|
| P1b | 0.113 | 0.105 | | 0.113 |
| P2 | 0.138 | 0.071 | | 0.138 |
| P1 | 0.216 | 0.201 | 0.237 (0.227 live-like) | 0.237 |
| P1b_rt | 0.175 | 0.164 | | 0.175 |

A28's null is stricter than the live-like null in every test here. Power is against the registered threshold, with the half effect taken under the live-like rule.

**Descriptive:**
- per arm, the S values with seed-bootstrap intervals;
- within Middle, S_adv(arm) − S_adv(random parents) for both selection arms;
- shares of V, B and A by generation, and final counts;
- the live payoffs on the same boards (board minus voting; advocate board minus plain board on consensus boards), task-clustered.

**Validity rules:**
- A run with more than 10% failed calls after retry is reported as not interpretable.
- The registered tests are computed only on the full set of 36 seeds and 12 generations. The analysis marks anything else as not the registered test.

## Predictions (from the replay at the banked effect)

- **Middle, selection arm:** S_board about 0.59; S_adv about 0.23. Final shares: voting 0.17, plain board 0.54, advocate board 0.29.
- **Middle, random parents:** S_board about 0.26 and S_adv about 0.29.
- **Middle, random ties:** S_board about 0.61 and S_adv about 0.38.
- **P1b about +0.32** and P1b_rt about +0.35.
- **P2:** about 0.49 − 0.23 = **+0.27**, using October's observed Trap S_adv of 0.495.
- **P1:** about 0.59 − 0.14 = **+0.45**, using October's observed Easy S_board of 0.139.
- **If the board's payoff is nearer the drift check's +5.7 than the bank's +8.6** (below), S_board should fall between the half-effect replay's 0.52 and 0.59, and P1b between +0.24 and +0.32.

**A caveat registered in advance: what the tie rule does to the advocate.**
- Under A28's tie rule, the advocate's share among boards in Middle is predicted to stay below drift (0.23 against 0.29). It does so **even if the advocate is worthless**: the live-like replay gives 0.18 under the advocate-adds-nothing null. With so few consensus boards, the advocate board and the plain board tie in most generations, and the tie goes to the incumbent plain board.
- So "below drift" in Middle is not by itself evidence that selection rejects the advocate. P2 compares Middle with Trap under the same rule, which is why it is the registered advocate test.
- **Under random ties the replay predicts the advocate spreads a little in Middle:** 0.38, against 0.33 if it is worthless and 0.29 under random parents.
- We will report the random-ties arm beside the primary either way. The claim A52 can support is a dose-response, the advocate spreading far more where it pays more, not that it stops dead in Middle.

## Pre-launch drift check (`scripts/a52/drift_check.py`)

Has Luna's judging changed since October? The proposers are banked in the evolution run, so only the judging steps can drift.
- **The pools:** on every task of Middle, Trap and Easy, 10 fresh pools built exactly as the run builds a board. The plain board runs on every pool, and the advocate board on consensus pools.
- **The comparability rule, written before the check ran:** the October runs stand as A52's comparison unless, for any of the four Trap and Easy payoffs, October's point estimate lies more than 3 points outside the fresh 95% interval.
  - If the rule flags, the Middle-only run is not launched, and the three-environment design goes back to Kevin and Alejandro.
  - If more than 1% of the check's calls fail after retry, the check is rerun before any decision.
  - It is a drift check, not a test of the payoffs.

**Result (26 Nov, 23:17 to 23:26 EST; `docs/a52_data/drift`):** 970 pools, 7,640 calls, none failed. $14.05 at list price ($14.13 by this key's usage), 8.1 minutes.

| Environment | Pools (with consensus) | Voting | Board | Board − voting | Advocate − board, consensus pools | Advocate − board, all pools |
|---|---|---|---|---|---|---|
| Middle | 350 (34) | 50.0% | 55.7% | **+5.7 [−1.4, +12.3]** | +2.9 [−9.1, +18.5] | **+0.3 [−0.9, +1.4]** |
| Trap | 130 (91) | 16.2% | 33.8% | +17.7 [+6.2, +31.5] | +6.6 [+1.1, +13.8] | +4.6 [+0.8, +10.0] |
| Easy | 490 (433) | 98.4% | 98.4% | 0.0 [−1.6, +1.6] | +0.2 [−0.5, +1.1] | +0.2 [−0.4, +1.0] |

- **The last column** counts the advocate board as equal to the plain board on pools without a consensus, as the run does (`scripts/a52/drift_all_pools.py`, `docs/a52_data/drift/all_pools.json`).
- **October's live payoffs for comparison:** Trap +16.4 [+5.2, +29.9] and +10.4 [+3.7, +17.8] (consensus boards); Easy +0.4 [−0.3, +1.2] and −0.25 [−0.7, +0.2].
- **The rule did not flag.** All four October estimates lie inside the fresh intervals, with no need for the 3-point margin. The October runs stand as the comparison, and the Middle-only design goes ahead.
- **Middle is the environment the design asks for, with a smaller board payoff than banked:** the board adds +5.7 points (bank: +8.6) and its interval includes zero. The advocate adds about nothing (+0.3 over all pools; bank: +1.0). P1b's power at half the banked effect is 0.99.

## Designs considered

- **All three environments together** (36 new seeds each):
  - Power under A28's nulls: P1b 1.00, P2 1.00 / 0.80, P1 0.91. Under random ties, P2 0.99 but P1 only 0.38.
  - The P1 figure confirms that the Middle-versus-Easy comparison is the weak spot: part of A28's "Easy stayed voting" comes from the tie rule.
  - Expected cost $617 at list (upper bound $716).
  - It is the clean design (no seven-week gap) and is affordable. The agreed design runs Middle alone first, and the drift check found October comparable.
- **Cuts of 0.02 (26 tasks) and 0.10 (42 tasks), and the whole band (51 tasks):** in the 22 Nov check. On the whole band the advocate adds +3.3, so it is not a middle environment in the sense needed.

## Price, time and stop rules

- **Expected:** $7.06 per Middle population at list price with the third arm, so **about $254 for 36 seeds**. The 99th percentile is $7.39 per population and the upper bound (every institution in every generation) $7.85, so **at most about $283**. By this key's usage, today's drift check cost 1.01 of list.
- **Balance before launch:** $987.30.
- **Time:** about 2 hours, with 384 boards and 320 calls in flight, as in A28.
- **Stop rules (`scripts/a52/run_and_watch.py`):**
  - stop if this key's spend since launch passes $350 (the run), $40 (the drift check) or $5 (the smoke test);
  - stop if the balance falls below $60.
  - As in A28's watcher, a failed balance check is logged and the run continues. The design bounds the run at about $283.
- **Launch:** detached from the session, under caffeinate, as A28 was.

## Fake test and review (before this registration)

- **Full size, FakeModel:** 36 populations, 15,552 board records and 76,780 calls in 0.5 minutes. The analysis produced every endpoint.
- **Drift check, fake:** 970 pools and 7,640 calls. The summary and the comparability rule ran.
- **Tests:** `tests/test_a52_middle.py` and A28's tests pass (8).
- **Independent review (a separate Claude agent, before any full-run call):** nothing blocked launch. It confirmed that:
  - the two-arm code is A28's call for call;
  - the third arm does not change what the other two see;
  - the 35 Middle tasks are the same in the runner and in the thresholds;
  - the thresholds reproduce byte for byte.
- **Three changes followed the review:**
  - the live-like nulls above;
  - a check in the analysis that the seed set is the registered one;
  - the failed-call rule in the drift check.

## Smoke test (live, 26 Nov, 23:05 to 23:09 EST; `docs/a52_data/smoke`)

Seed 152199, Middle, 6 boards per generation, 3 generations, mixed start, so that every institution runs live.
- 18 board records and 95 calls, with no failures, retries or length cutoffs. $0.31 at list price ($0.33 by this key's usage), 3.6 minutes.
- The plain board ran on all 18 boards. The advocate board ran on the 1 consensus board and nowhere else.
- Cost per board at list price: $0.0165 for the plain board and $0.0162 for the advocate board. The bank's figure is $0.0182 per pool for both together.
- The analysis ran on the smoke output and marked it as not the registered seed set.

## Results (to be appended after the run; nothing above changes)
Appended 2026-11-27, 01:48 EST, after the run. Nothing above this section was changed.

**Both primaries were met, and so were the secondary test and the random-ties sensitivity test.** In the middle environment, selection spread the plain board beyond drift. The advocate stayed rare there, while on trap tasks in October it had spread.

- **P1b, the board spreads in Middle beyond drift:** the 36-seed mean of S_board(selection) − S_board(random parents) is **+0.182** [+0.089, +0.270] (seed bootstrap), against 0.113. Selection was above random parents in 27 of 36 seeds.
- **P2, the advocate spreads more where it pays:** S_adv is 0.495 on Trap (October, 24 seeds) and 0.119 in Middle (36 seeds), a difference of **+0.376**, against 0.138.
- **P1 (secondary):** S_board is 0.491 in Middle and 0.139 on Easy (October), a difference of **+0.352**, against 0.237.
- **P1b_rt (sensitivity, random ties):** **+0.266** [+0.171, +0.357], against 0.175, positive in 28 of 36 seeds. The board result does not depend on A28's tie rule.

**The run:** 75,855 calls and 15,552 board records, all 36 seeds and 12 generations. No call failed after retry (2 were retried), and none hit the length limit. $270.42 by this key's usage ($258.49 at list price), 133 minutes. No stop rule fired. The balance after the run was $716.82. The analysis reproduces from `docs/a52_data/evolve` (`docs/a52_data/analysis.json`); the board records there are compact (no call ids or token counts).

### Middle, by arm (36 seeds; seed-bootstrap intervals)

| Arm | S_board | S_adv (the advocate's share among boards) | Final generation: voting / plain board / advocate board |
|---|---|---|---|
| Selection (A28's tie rule) | 0.491 [0.417, 0.563] | 0.119 [0.088, 0.152] | 0.23 / 0.66 / 0.11 |
| Selection, random ties | 0.575 [0.499, 0.642] | 0.250 [0.174, 0.332] | 0.17 / 0.53 / 0.30 |
| Random parents | 0.309 [0.250, 0.371] | 0.290 [0.220, 0.365] | 0.54 / 0.29 / 0.17 |

- **Final generation:** board groups held 75% or more of the population in 27 of 36 seeds under selection (29 under random ties, 9 under random parents). Advocate groups held half or more in 4 seeds (10 and 3).
- **Selection arm, mean share by generation:**

| Generation | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Voting | 1.00 | .96 | .89 | .75 | .52 | .49 | .41 | .41 | .35 | .32 | .26 | .23 |
| Board | 0 | .04 | .11 | .23 | .44 | .46 | .51 | .53 | .60 | .60 | .62 | .66 |
| Advocate board | 0 | 0 | .00 | .02 | .04 | .05 | .08 | .06 | .04 | .08 | .12 | .11 |

### The advocate in Middle

- **Under A28's tie rule its share among boards is below drift:** 0.119 against 0.290, a difference of −0.171 [−0.249, −0.098]. As registered, this alone proves little, because the replay gives 0.18 for a worthless advocate under this rule. The observed 0.119 is lower still.
- **Under random ties it is at drift:** 0.250 against 0.290, a difference of −0.040 [−0.156, +0.077]. The replay predicted 0.38 at the banked payoff and 0.33 for a worthless advocate.
- **It came in below both predictions because on this run's boards the advocate did not add its banked +1.0.** It cost a little (next section).
- **Reading:** selection did not favor the advocate in Middle under either tie rule. On trap tasks in October its share among boards was 0.495.

### Live payoffs on the same boards (task-clustered)

- **The board minus voting: +6.8 points [+1.2, +12.3]** on the 13,961 boards where the plain board ran (the bank: +8.6; the drift check: +5.7 [−1.4, +12.3]).
- **The advocate board minus the plain board on consensus boards: −3.8 [−7.6, −0.9]** on the 1,203 consensus boards where both ran (the drift check: +2.9 [−9.1, +18.5] on 34 pools). 11.7% of boards had a consensus.

### Predictions against outcomes

- **The board spread less than predicted.** S_board under selection was predicted at 0.52 to 0.59 and came in at 0.491. Under random parents it was predicted at 0.26 and came in at 0.309. So P1b is +0.182, below the predicted +0.24 to +0.32, and P1b_rt is +0.266 against a predicted +0.35.
- **The advocate spread less than predicted.** S_adv under selection: predicted 0.23, observed 0.119. Under random ties: predicted 0.38, observed 0.250. Under random parents: predicted 0.29, observed 0.290.
- **The cross-environment contrasts:** P2 predicted +0.27, observed +0.376. P1 predicted +0.45, observed +0.352.

### Reading

With A28, the three environments line up with the payoffs:
- **Easy (October):** neither role pays, and voting held (S_board 0.14).
- **Middle:** the board pays (+6.8 points) and spread beyond drift. The advocate does not pay (−3.8 on consensus boards) and stayed rare: 0.12 of board groups, or 0.25 under random ties, which is at drift.
- **Trap (October):** both pay. Boards spread (S_board 0.74) and then the advocate (0.49 of board groups).

**Caveats:**
- **Trap and Easy are October's runs.** The drift check found them comparable, but they were not rerun.
- **There is no random-ties arm for Trap,** so P2 cannot be computed under random ties. Across tie rules, Trap's 0.495 against Middle's random-ties 0.250 is a difference of +0.245.
- **The board's effect in Middle is modest.** P1b cleared its threshold by 0.07, with selection above random parents in 27 of 36 seeds.
- **A28's tie rule holds the advocate down in Middle** (the registered caveat). The random-ties arm shows it at drift, not below it.
- **The answers that seed each board are banked,** as in A28. The board and the advocate ran live.

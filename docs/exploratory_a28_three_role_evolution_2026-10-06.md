# A28: the three roles evolving from pure voters in one run (registered 2026-10-06)

> **Status: registered before any full-run call (2026-10-06, 09:30 EDT).** The thresholds, power and price were computed offline from banked data. The code was fake-tested at full size and smoke-tested live first (below). Results are appended below; nothing above them changes.

Exploratory. Condition `a28_three_role_evolution_v1`. Kevin (2026-10-06): "Run the power check and exact pricing first, and then bring me a registration." His go on this design, its power and its price: "Please do that. I approve."

## Why

The paper now shows three roles evolving where they pay, but in separate experiments:
- the board (5 proposers and 5 judges against 10 voters) evolved from pure voters (A11, A13, A15);
- the devil's advocate evolved on top of a board that was already in place (A24 on planted boards, A27 on natural ones).

A reviewer can ask whether the whole division of labor, from voting to judging to an adversary, emerges in one run, each role arriving where it pays. A28 tests that.

**What the banked data predict.** These are natural pools of Luna's own answers, 3 per task, with all three institutions measured on the same pools (A10's voting and board, A22's advocate board):

| Tasks (by Luna's solve rate over all its banked answers) | Voting | Board | Advocate board | Board − voting | Advocate − board |
|---|---|---|---|---|---|
| Trap (A25's 13; Luna's wrong answers herd) | 12.8% | 33.3% | 41.0% | +20.5 | +7.7 |
| Middle difficulty (solve rate 0.05 to 0.5; 51 tasks) | 43.1% | 57.5% | 60.8% | +14.4 | +3.3 |
| Easy (solve rate above 0.5; 49 tasks) | 98.0% | 99.3% | 99.3% | +1.3 | 0 |

The roles stack. Judging pays across the middle range. The adversary pays on top of it mainly where errors herd. Where voting is already 98% right, neither matters much.

The prediction is a sequence on trap tasks: voters give way to boards, then boards gain the advocate. On easy tasks, neither should spread much.

## Design (`scripts/a28/three_role_evolve.py`, `scripts/a28/common.py`)

**Genes.** There are two: board (0 or 1) and advocate (0 or 1).
- **Phenotypes:**
  - **V:** voting, 10 agents answering alone, plurality of 10;
  - **B:** the plain board, 5 proposers and 5 deliberators (A10's best structure, reasons and confidence posted);
  - **A:** A22's triggered advocate board: 5 proposers, then 1 advocate and 4 deciders where 3 or more posted answers agree, and the plain board elsewhere.
- **The advocate gene is silent in a voting group:** the adversary needs a board to attack. It can ride along unexpressed until boards spread.

**Start:** every group in both arms starts as a pure voter, genotype (0, 0). Mutation brings in both genes.

**Selection:** A11's rules with two genes.
- population 12; the top 4 kept;
- offspring by uniform crossover, each gene flipped with probability 0.1 (A11's per-gene rate);
- ranking on the current generation, ties to the more-evaluated genotype, then index;
- a random-parent control in lockstep on the same boards;
- **12 generations**, since two roles must arrive in sequence.

**Environments:**
- **Trap:** A25's 13 trap tasks.
- **Easy:** the 49 non-trap tasks Luna solves more than half the time, judged over all its banked answers.

**Boards.** Each generation's 36 boards draw a task uniformly from the environment, then 10 of Luna's own banked answers on it, fresh each generation, as in A27.
- **Voting** is the plurality of the 10, with no calls.
- **The boards** post the first 5. The plain board runs where B is present, or where A is present and the board has no consensus. The advocate board runs where A is present and 3 or more agree.
- **Sharing:** each institution runs once per board per generation, shared by its copies and both arms.

**Scale:** seeds 128101 to 128124 in both environments (48 populations). GPT-6 Luna at medium effort. Call-seed tag 128100.

## Endpoints (`scripts/a28/analyze_a28.py`; thresholds from `scripts/a28/thresholds.py`, `docs/a28_data/thresholds.json`)

From the selection arm, per environment and seed:
- **S_board:** the mean over generations 1 to 11 of the board share (B or A).
- **S_adv:** the mean over the same generations, among those with any board group, of the advocate's share among board groups.

There are two primaries, so each threshold is its null's 97.5th percentile. Both nulls come from replays on the banked pools with A28's exact rules. Each replaced outcome is drawn from an independent pool of the same task, which gives them the pool-to-pool noise a live run has.

- **P1, the board evolves where it pays:** the 24-seed mean of S_board(Trap) − S_board(Easy), met if above **0.2033**.
  - The null is that no institution pays.
  - Power: **1.00** at the banked effect and **1.00** at half of it.
- **P2, the adversary evolves on top of the board where it pays:** the 24-seed mean of S_adv(Trap) − S_adv(Easy), met if above **0.2448**.
  - The null is that the advocate adds nothing while the board pays as measured.
  - Power: **1.00** at the banked effect and **0.72** at half of it.
  - The share is measured among board groups, so an advocate that only rides along with spreading boards does not count. Under that null the advocate's share among board groups stays near 0.13.
- **Secondary (descriptive):**
  - the S values with seed intervals, and the seeds with Trap above Easy;
  - the shares of V, B and A by generation in both arms, and final counts;
  - **the sequence:** the first generation at which boards reach half the selection arm, against the first at which the advocate reaches half of the board groups, with how often the board comes first;
  - the live payoffs on the same boards (board minus voting; advocate board minus plain board on consensus boards), task-clustered.

## Predictions (Claude's, from the replay at the banked effect)

- **Trap:** S_board about 0.73, with the final board share about 0.93. Boards reach half the groups by about generation 3, and the advocate reaches half of the board groups by about generation 6. S_adv is about 0.56, and the final share of advocate groups about 0.84.
- **Easy:** S_board about 0.31, because the board's small edge (+1.3) spreads it slowly, and S_adv about 0.13.
- **P1** about +0.42 and **P2** about +0.43 (about +0.54 and +0.28 at half the effect).

## Designs considered (`scripts/a28/power_and_price.py`, `docs/a28_data/power_and_price.json`)

- **Three environments** (adding the middle-difficulty tasks):
  - P1 as middle-difficulty − Easy has power 1.00.
  - **But the advocate's step is weak there.** P2 as Trap − middle difficulty has power **0.57**, or 0.37 at half the effect, because the advocate also helps a little on middle-difficulty tasks (+3.3 points).
  - Cost: about $382 at list price.
  - It would show a dose-response (the advocate spreading more where it adds more), but it is underpowered and costs 70% more. It is not proposed.
- **16 generations instead of 12:** little gain for 40% more cost.

## Price (exact, from the banked tokens of the same calls)

- **Per board, at list price:**
  - Trap: the plain board $0.0111, and the advocate board $0.0099 on consensus boards (62% of boards).
  - Easy: $0.0060 and $0.0055 (86% consensus).
- **Expected**, from the replay of which institutions each generation needs (voting costs nothing): $6.04 per Trap population and $3.20 per Easy population. That is **about $222 at list price, about $213 by this key's usage**.
- **Upper bound** (every institution in every generation): about $289 at list price.
- **Calls:** about 135,000. **Time:** about 2.5 to 3 hours.
- **Balance at registration:** $344.81. The expected cost leaves about $130. The upper bound (about $277 by this key's usage) would leave about $68, just above the $60 floor.
- **Stop rules (`scripts/a28/run_and_watch.py`):** stop if this key's spend since launch passes $300, or the balance falls below $60. A run with more than 10 percent failed calls after retry is reported as not interpretable.

## Fake test and smoke test (before this registration)

- **Fake run (full size, FakeModel):** 48 populations, 20,736 board records and 132,500 calls in 1.1 minutes. The analysis produced every endpoint. The code's tests pass.
- **A start option for the smoke test only.** From pure voters, a 3-generation smoke test would rarely run the advocate board, since a group needs both genes to mutate. So the runner gained `--start mixed`: 4 voters, 4 boards and 4 advocate boards at generation 0 in both arms, used only for the smoke test. The registered run uses the default start, every group a pure voter. After the change, the full-size fake run was repeated. Its 576 generation records and 20,736 board records are identical to the first fake run's.
- **Smoke test (live):** seed 128199, both environments, 6 boards per generation, 3 generations, mixed start.
  - 36 board records and 330 calls, with no failures, retries or length cutoffs. $0.58 at list price ($0.54 by this key's usage), 9.4 minutes.
  - Every institution ran. The plain board ran on all 36 boards. The advocate board ran on the 30 consensus boards (12 of 18 on Trap, 18 of 18 on Easy) and nowhere else.
  - Cost per board at list price: Trap $0.0117 for the plain board and $0.0128 for the advocate board; Easy $0.0062 and $0.0060. The bank's figures are $0.0111, $0.0099, $0.0060 and $0.0055. The Trap advocate board ran on only 12 boards here. Over A27's 6,912 trap advocate boards, the same board cost $0.0099 each, as the bank says. The price above stands.
  - The analysis ran on the smoke output.

## Cost, time and stop rules

- **Cost:** about $222 at list price and about $213 by this key's usage (above).
- **Time:** about 2.5 to 3 hours, with 384 boards and 320 calls in flight, as in A27.
- **Stop rules:**
  - The watcher (`scripts/a28/run_and_watch.py`) stops the run if this key's spend since launch passes $300, or the account balance falls below $60. The balance before launch was $344.81.
  - A run with more than 10 percent failed calls after retry is reported as not interpretable.
- **Launch:** detached from the session, as A24 to A27 were.

## Results (appended 2026-10-06 after the run; nothing above changed)

**Both primaries met.** Starting from pure voters, evolution built the division of labor in the order the payoffs predict where both roles pay, and kept voting where neither does.

- **P1, the board evolves where it pays:** the 24-seed mean of S_board(Trap) − S_board(Easy) is **+0.605**, against 0.2033. Trap was above Easy in all 24 seeds.
- **P2, the adversary evolves on top of the board where it pays:** the 24-seed mean of S_adv(Trap) − S_adv(Easy) is **+0.384**, against 0.2448. Trap was above Easy in 22 of 24 seeds (all 24 were defined).

**The run:** 135,795 calls and 20,736 board records. No call failed after retry (1 was retried), and none hit the length limit. $221.37 by this key's usage ($221.62 at list price), 161 minutes. No stop rule fired. The balance after the run was $123.41. The analysis reproduces exactly from `docs/a28_data` (`analysis.json`).

### Trap tasks

- **S_board 0.744 [0.707, 0.776]; S_adv 0.495 [0.392, 0.590]** (seed bootstrap).
- **Selection arm, mean share by generation over the 24 seeds:**

| Generation | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Voting | 1.00 | .94 | .75 | .38 | .20 | .10 | .07 | .09 | .08 | .06 | .07 | .06 |
| Board | 0 | .06 | .22 | .51 | .54 | .44 | .39 | .30 | .27 | .25 | .25 | .20 |
| Advocate board | 0 | .00 | .03 | .11 | .26 | .46 | .54 | .61 | .65 | .69 | .68 | .74 |

- **The sequence:**
  - Boards reached half the population in all 24 seeds, at a median of generation 3.
  - The advocate reached half of the board groups in 21 seeds, at a median of generation 5. In 18 of those 21, the board reached half first. In the other 3, the advocate passed half of the board groups one or two generations earlier, while there were only one to three board groups.
  - In the remaining 3 seeds, the board took over without the advocate.
- **Final generation:** board groups at 75% or more in all 24 seeds; advocate groups at half or more in 20.
- **Control arm** (random parents, so mutation and drift only; descriptive): the board share rose to 0.42 by generation 11, with S_board 0.29 and S_adv 0.29.

### Easy tasks

- **S_board 0.139 [0.100, 0.188]; S_adv 0.111 [0.070, 0.156].**
- **Selection arm:** voting held at 0.79 or more of the population in every generation. At generation 11 the shares were voting 0.795, board 0.177 and advocate board 0.028. Voters were the majority at the end in 21 of 24 seeds, and boards held 75% or more in 3.
- **Selection kept voting more firmly than drift alone.** The control's board share rose to 0.41 by generation 11, with S_board 0.26 against selection's 0.14.
  - The reason is ties. Voting and the board scored exactly the same in 141 of the 238 easy-task generations where both were present (on trap tasks: 2 of 244). A11's rule gives a tie to the genotype with more evaluations, which on easy tasks is the incumbent voter.
  - The same holds one level up. The advocate board tied the plain board in 88 of the 126 generations where both were present, and the advocate's share among board groups was 0.11 under selection against 0.31 under drift.

### Live payoffs on the same boards (task-clustered intervals)

- **Trap:**
  - The board minus voting: **+16.4 points [+5.2, +29.9]** (the bank: +20.5).
  - The advocate board minus the plain board on consensus boards: **+10.4 [+3.7, +17.8]** (A25: +9.5; A27: +8.1). 70% of trap boards had a consensus.
- **Easy:**
  - The board minus voting: +0.4 [−0.3, +1.2] (the bank: +1.3).
  - The advocate board minus the plain board on consensus boards: −0.25 [−0.7, +0.2]. 87% of easy boards had a consensus.
- **Mean accuracy per generation, by institution where present:** Trap: voting 15.9%, board 32.1%, advocate board 39.6%. Easy: 98.8%, 99.2% and 98.9%.

### Predictions against outcomes

- **Trap:**
  - S_board: predicted 0.73, observed 0.744.
  - Boards at half the population: predicted by about generation 3, observed median 3.
  - The advocate at half of the board groups: predicted by about generation 6, observed median 5.
  - S_adv: predicted 0.56, observed 0.495. Final share of advocate groups: predicted 0.84, observed 0.74.
- **Easy:**
  - S_board: predicted 0.31, observed 0.139. It was lower because the board's live edge on easy tasks was +0.4 points rather than the bank's +1.3, so ties with voting were common and went to the incumbent.
  - S_adv: predicted 0.13, observed 0.11.
- **Primaries:** P1 predicted +0.42, observed +0.605. P2 predicted +0.43, observed +0.384.

### Reading

In one run from pure voters, evolution assembled the division of labor in the order the payoffs predict.
- **Trap tasks:** voters gave way to boards (half the population by generation 3). Then plain boards gave way to boards with an adversary (half of board groups by generation 5, nearly three-quarters of the population by the end).
- **Easy tasks:** neither role adds anything, and evolution kept voting, more firmly than drift alone would.

This answers the limit in the outline that the roles had evolved only in separate experiments.

**Caveats:**
- **The answers that seed each board are drawn from Luna's banked answers,** as in A27. The board and the advocate run live.
- **The sequence measure is noisy while board groups are few.** In 3 seeds, the advocate passed half of the board groups before boards passed half of the population.
- **Ties go to the genotype with more evaluations,** which is A11's rule, used in the replay and registered. It favors incumbents, and on easy tasks it is what holds voting in place. With ties broken at random, boards would drift there as in the control arm.

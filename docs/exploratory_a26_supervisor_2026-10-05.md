# A26: a supervisor over the devil's advocate (registered 2026-10-05 at 09:53 EDT, before any full-run call)

> **Status: registered before any full-run call.** Fake-tested offline and smoke-tested live first (below). Results are appended below; nothing above them changes.

Exploratory. Condition `a26_supervisor_v1`. Kevin's go (2026-10-05): "Run the supervisor test," after a price of about $20 to $30.

## Why

Alejandro proposed a hierarchy on 4 and 5 October: supervisors for the judges, "a piramidal supervision," and "another layer over the advocates." This is the next step for the pin factory, from division of labor to hierarchy.

The devil's advocate (A22 to A25) pays against a wrong consensus and costs a little against a right one:
- **Gain where the leader is wrong:** about +9 to +10 points.
- **Cost where the leader is right:** about 3 points. The cost comes from deciders talked out of a right answer by an objection that does not hold up.

A supervisor that checks the advocate's case before the deciders see it, and withholds the cases that fail, could cut the cost and keep the gain. Whether it can depends on whether a second level of the same model catches errors the first does not. Our same-model judges were unreliable (A18). A focused check of one specific claim is a narrower job, though.

## Design (`scripts/a26/supervisor_test.py`, `evo_blackboard/experiments/supervisor.py`)

**The supervisor.** It reads the task (worked examples and test input, never the test output), the 5 proposals in the board's shared order, the leading answer and the advocate's case.
- **Its job:** test each specific claim in the case against the worked examples. The case holds if at least one specific claim is true and really shows a flaw in the answer under scrutiny. It fails if no claim does. "Unsure" is allowed.
- **Its reply:** a verdict (holds, fails, unsure) and a reason of at most 120 words.
- **What it knows:** that a failing case is withheld from the deciders.

**The filter.** The supervisor only removes objections; it never endorses one.
- **If the verdict is "fails":** the case and the alternative the advocate named are withheld. The 4 deciders are told that a supervisor checked the case against the worked examples, found it does not hold up, and withheld it. Their plurality is the board's answer, as everywhere.
- **Otherwise** (holds, unsure, unreadable or failed call): the deciders see exactly A22's prompt.

**Reuse of the banked cases (common random numbers).** Every advocate case already run on these boards is reused as logged, with the same shown order. The shown orders were checked against A22's logged orders: all 1,060 match.
- Where the supervisor passes a case, the supervisor board's outcome is the banked advocate board's outcome, since the prompt is identical.
- New decider calls are made only where the case is withheld.

**Parts:**
- **Planted (primary):** A17's 1,060 ARC-AGI-1 consensus boards (37 tasks; leader right on 666, wrong on 394), three advocate cases each: 3,180 cases.
  - Draw 0 is A22's planted run; draws 1 and 2 are A23's bank.
  - Banked plain and advocate outcomes come from A17, A22 and A23's committed rows.
- **Natural (secondary):** A25's 661 natural consensus boards (325 trap, 336 reliable), one advocate case each.
  - The pools are rebuilt from `docs/a25_data/tasks.json`; all 661 are found, and each rebuilt pool's leader matches A25's row.
  - Banked outcomes come from A25's rows.
- **Model and seeds:** GPT-6 Luna at medium effort, the same as A22 to A25. Seed 126001.

## Endpoints (fixed now; `scripts/a26/analyze_a26.py`)

The unit is one advocate case. The task-clustered bootstrap draws 10,000 times with seed 20261005.

- **Primary (planted):** supervisor board minus advocate board on cases whose leader is **right**, the cost the supervisor is meant to cut. Met if the 95% interval lies above 0.
- **Registered secondaries (planted):**
  - supervisor minus advocate where the leader is **wrong** (the gain it must keep);
  - cost and gain against the plain board for both boards;
  - the break-even share p* = cost / (cost + gain) for each, under A22's rules, with the paired difference p*(supervisor) − p*(advocate);
  - the verdicts by the leader's status, the effect where the case was withheld, and tokens per case.
- **Interpretation (fixed now):** the layer **pays** if the primary is met and p*(supervisor) is below p*(advocate). Only then is a third level worth testing.
- **Natural (secondary):**
  - supervisor minus advocate, and supervisor minus plain, for trap and reliable boards;
  - on trap boards, supervisor minus advocate by the leader's status.

## Predictions (Claude's, before the run)

- **Verdicts:** the supervisor withholds cases more often where the leader is right than where it is wrong, but far from perfectly. It is the same model as the deciders.
- **Planted:** supervisor minus advocate is about **+1 to +2 points** where the leader is right and about **−1 to −3** where it is wrong. So p* moves little, and the layer probably does not pay on the registered rule. This would make it the first evidence that levels of the same model add little unless each brings something new.
- **Natural trap boards:** the supervisor gives back part of the advocate's +9.5 gain.

## Fake test and smoke tests (before this registration)

- **Fake run:** all 3,180 planted and 661 natural cases, with fake supervisor replies (every parse path, including a transport failure and its retry) and fake deciders. The analysis produced every endpoint.
  - The banked numbers reproduce: A25's trap advocate edge (+9.5 [+2.5, +17.5]) and A23's three-draw break-even (0.28).
- **Smoke test 1** (6 planted and 6 natural cases, live): no failures.
  - **A wording flaw:** the first wording counted a case as holding if any claim in it was true about the examples, even a claim that did not apply to the leading answer. One natural case showed it: the supervisor said the claims were true about the examples but did not show a flaw, and answered "fails," against the literal rule.
  - **The fix:** the criterion was tightened to the wording above, before registration. Smoke test 1's logs are kept, renamed `smoke1_wording1_*`.
- **Smoke test 2** (30 planted and 12 natural cases, final wording): 150 calls, no failures, no retries, no length-outs. Cost $0.32 at list price, 1.3 minutes.
  - **Planted** (first 30 cases: 15 with a right leader, 15 with a wrong one):
    - right leader: 13 withheld, 2 passed;
    - wrong leader: 8 withheld, 7 passed.
  - **Natural** (first 12 cases): 6 withheld, 6 passed.
  - **Tokens per call:** about 8,200 prompt and 1,000 to 1,200 completion for the supervisor; about 8,000 and 3,200 for each new decider.
  - Plumbing only: these cases come from two tasks.

## Cost, time and stop rules

- **Cost:** about $30 at list price, by the smoke test's tokens and a withholding rate of 60 to 70 percent.
  - Each case costs about $0.0014 for the supervisor, plus about $0.0097 for the 4 new deciders where the case is withheld.
  - Planted: about $23 to $26. Natural: about $4.
- **Time:** about 20 to 30 minutes, with 160 + 64 calls in flight.
- **Stop rules:**
  - The watcher (`scripts/a26/run_and_watch.py`) stops both runs if this key's spend since launch passes $45, or the account balance falls below $60.
  - A run with more than 10 percent failed calls after retry is reported as not interpretable.
- **Launch:** detached from the session, as A24 and A25 were.

## Results (live, 2026-10-05, 09:54 to 10:22 EDT)

- **Run:** 3,841 advocate cases (3,180 planted, 661 natural) and 14,309 calls, with no failed calls, no retries and no length-outs.
- **Cost:** $21.73 by this key's usage ($25.64 at list price). The planted part took 26.0 minutes and the natural part 9.4.
- **Outputs:** `docs/a26_data/` holds the rows, the summaries and `analysis.json`. `analyze_a26.py --planted docs/a26_data/planted --natural docs/a26_data/natural` rebuilds `analysis.json` byte for byte.

### Registered endpoints (planted: 37 tasks; task-clustered 95% intervals)

**Primary: not met.** Where the leader is right, the supervisor board beats the advocate board by only **+0.5 points [−0.7, +1.8]**.

| | Advocate board | Supervisor board | Supervisor − advocate |
|---|---|---|---|
| Cost against the plain board, leader right (1,998 cases) | 3.5 [1.1, 6.3] | 3.0 [1.1, 5.2] | **+0.5** [−0.7, +1.8] |
| Gain over the plain board, leader wrong (1,182 cases) | +8.7 [+3.4, +14.3] | +10.0 [+5.2, +15.1] | +1.3 [−0.5, +3.0] |
| Break-even share of wrong consensus, p* | 0.28 [0.10, 0.58] | 0.23 [0.08, 0.45] | −0.06 [−0.18, +0.04] |

- **Verdicts:** the supervisor withheld **84%** of the cases against a right leader (1,682 of 1,998) and **39%** of those against a wrong one (466 of 1,182; one "unsure").
- **Where a case was withheld,** the deciders did +0.6 [−0.8, +2.2] points better with a right leader and +3.2 [−1.3, +7.7] with a wrong one.
- **Decision (registered rule):** the primary is not met, so **the layer does not pay**, although p* fell on its point estimate. No third level is warranted on this evidence.
- **Predictions:**
  - Held:
    - the supervisor withheld far more where the leader was right;
    - p* moved little;
    - the layer does not pay.
  - Missed:
    - the recovery where the leader is right was smaller than the predicted +1 to +2;
    - the predicted loss of the gain where the leader is wrong did not happen (+1.3, not −1 to −3);
    - on natural trap boards the supervisor did not give back any of the advocate's gain (below).

### Descriptive (not registered): the cost comes from the cases the supervisor believes

These figures split the planted cases by the supervisor's verdict, using raw accuracies (computed from `docs/a26_data/planted/rows.jsonl`).

**Where the leader is right:**

| Cases | Plain | Advocate | Supervisor |
|---|---|---|---|
| The 84% withheld | 91.3% | 89.9% | 90.5% |
| The 16% passed | 86.1% | 71.5% | 71.5% (passed cases keep the advocate's outcome) |

- The cases the supervisor withheld were nearly harmless: the deciders had already discounted them.
- The cases it passed, which it judged to hold, cost **14.6 points**. That is about two thirds of the advocate's whole cost, from one sixth of the cases.

**Where the leader is wrong:**

| Cases | Plain | Advocate | Supervisor |
|---|---|---|---|
| The 61% passed | 50.1% | 69.6% | 69.6% |
| The 39% withheld | 21.7% | 13.9% | 17.2% |

- The passed cases deliver the gain: +19.5 points.
- The withheld cases were hurting (−7.8 against plain), and withholding them helped a little.

**Reading:** the supervisor sorts the cases well. But the harmful cases against a right answer are the ones that convince the supervisor too: the same model has the same blind spot. A second level of the same model removes the objections that were not doing damage and lets through the ones that were. This is a concrete instance of correlated errors across levels. A level pays only if it brings something the level below lacks, such as different information, a tool, or a different model.

### Natural boards (registered secondary)

| | Cases (tasks) | Supervisor − advocate | Supervisor − plain | Advocate − plain (A25) |
|---|---|---|---|---|
| Trap | 325 (13) | +1.2 [0.0, +2.8] | **+10.8** [+3.4, +19.1] | +9.5 [+2.5, +17.5] |
| Trap, leader right | 48 (6) | **+6.3** [+1.7, +12.8] | | |
| Trap, leader wrong | 277 (13) | +0.4 [−1.1, +2.1] | | |
| Reliable | 336 (42) | 0.0 [−0.9, +0.9] | −0.3 [−1.8, +0.9] | −0.3 [−0.9, 0.0] |

- **Verdicts:**
  - trap: 90% withheld where the leader is right, 40% where it is wrong;
  - reliable: 94% withheld where the leader is right.
- **On trap tasks the supervisor adds to the advocate's protection of a right leader** (A25's descriptive finding). The trap edge over the plain board becomes +10.8.

### Tokens

In a real supervisor board, the supervisor is the only added call: 1 advocate, 1 supervisor and 4 deciders, against the advocate board's 5 calls.
- **Planted:** about 7,700 prompt and 1,100 completion tokens per board.
- **Natural:** about 6,300 and 900 per board.

That is roughly a fifth more than the advocate board. The new decider calls in this run replace banked ones; they are not an added cost.

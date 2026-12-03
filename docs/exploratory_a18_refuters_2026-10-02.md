# A18: what a refuter is worth, and where (registered 2026-10-02, before any full run)

Exploratory. Condition `a18_refuters_v1`. Kevin chose division of labor as the next institution to study and approved this step and its spending (2026-10-02: "Okay, go ahead and go. You can spend the money"). Design note: `docs/a18_division_of_labor_proposal.md`. This document registers steps 1 and 2 of that note; evolution with a role gene (step 3) needs its own registration.

## Roles

Implemented in `evo_blackboard/experiments/division_of_labor.py` (additive; nothing existing changes).
- **Refuter:** sees the task (instructions, worked examples, test input) and the five posted proposals (grid, rationale, confidence), in its own seeded order. It is told not to solve the task or propose an answer, but to check each proposal's rule against every worked example. It replies with one verdict per proposal: fits all examples (true or false), the first example the rule gets wrong (0 if none), and a short note. It never sees the test output.
- **Decider:** the designated board's deliberator, with every refuter's verdict listed under each proposal ("Refuters can be wrong too"). It uses the same reply format and closing instruction as the board. The deciders' plurality is the board's answer.

## Part 1: refuters on the planted boards

- **Boards:** A17's exactly. Same tasks (64 in version A, 63 in version C), k = 0 to 5 correct of 5 posted, 3 boards per task and k, seed 117001. The runner rebuilds them with A17's code and asserts that every posted proposal matches A17's committed rows (checked: all 2,286 match).
- **Split:** the five non-proposer calls become 2 refuters + 3 deciders (A17 had 5 deliberators). 4,572 refuter and 6,858 decider calls. Script: `scripts/a18/planted_refuters.py --refuters 2`.

## Part 2: the divided board on the 10-agent curve

- **Pools:** every pool of Luna 6's 10-agent curve (A10: 158 tasks, 3 pools each, 474 pools). Each pool posts its first five proposals, exactly as A10's boards did, read from A10's call logs.
- **Split:** the pool's other five calls become 2 refuters + 3 deciders. 2,370 calls. Seed 118002. Script: `scripts/a18/divided_curve.py --refuters 2`.
- **Comparisons:** voting among 10 and A10's plain board (5 + 5, reasons and confidence), on the same pools.

## Endpoints (fixed now)

Analysis: `scripts/a18/analyze_a18.py`, fake-tested on fake runs of both parts. Task-clustered bootstrap, 10,000 draws, seed 20261002. ARC-AGI-1 and ARC-AGI-2 are never pooled.

- **Primary (part 1):** version C (false consensus), ARC-AGI-1, boards with k = 1 or 2. Divided-board accuracy minus plain-board accuracy on the same boards. **Prediction:** above 0, with the interval's lower end above 0.
- **Secondary, part 1, reported without thresholds:**
  - the same contrast in version A and on ARC-AGI-2, by k and over all k;
  - the loss rate (board wrong where the vote on the board is right), divided against plain;
  - divided against the plain board cut to the same 3 deciders (every 3 of A17's 5 deliberators, plurality, averaged), which separates what the refuters' checks add from what the two lost deciders cost;
  - refuter accuracy: the share of correct proposals judged to fit, and of wrong proposals judged to fit.
- **Part 2, descriptive:** by benchmark and by A10 solve-rate band (below 5%, 5 to 50%, above 50%), the divided board against the plain board, against voting among 10, and against the plain board cut to 3 deciders; plus per-task estimates. Any cells for evolution will be chosen by a rule registered before the evolution, not here.

## Smoke test (before this registration's full runs)

Part 1's runner, live, on the first 2 tasks of version A, one board per k (12 boards, 60 calls, $0.14):
- all 24 refuter replies were readable and complete;
- of 120 verdicts, 95 matched the truth: 85% of correct proposals were judged to fit, and 27% of wrong ones;
- a refuter call averaged about 6,000 prompt and 4,900 completion tokens.

These 12 boards are not part of the analysis; the full run redraws every call with the registered seeds.

## Cost, time and stop rules

- **Cost:** about $0.003 per call on GPT-6 Luna, so about $27 for part 1 and $6 for part 2 (about $35 in all).
- **Time:** about an hour, with both parts running at once at 128 calls in flight each.
- **Stop rules:** stop both runs if the account balance falls below $60, or if this key's spend since launch passes $80. A run with more than 10 percent failed calls after retry is reported as not interpretable.

## Launch commands

```
nohup caffeinate -is ../evo-blackboard/.venv/bin/python scripts/a18/planted_refuters.py --mode live --refuters 2 --concurrency 128 --out runs/a18/planted > runs/a18/planted.log 2>&1 &
nohup caffeinate -is ../evo-blackboard/.venv/bin/python scripts/a18/divided_curve.py --mode live --refuters 2 --seed 118002 --concurrency 128 --out runs/a18/curve > runs/a18/curve.log 2>&1 &
```

## Results (added 2026-10-02 23:47; nothing above was changed)

Both runs launched at 22:49:27. Part 2 finished in 15 minutes and part 1 at 23:45.
- 13,800 calls, no failed calls after retry, no length-outs. One refuter reply covered 4 of the 5 proposals.
- Cost: $40.93 by this key's usage ($31.49 and $6.71 at list price in the summaries).
- Outputs: `docs/a18_data/` (rows and summaries of both parts, `analysis.json`).

**Primary: met.** Version C (false consensus), ARC-AGI-1, one or two correct answers posted: the divided board (2 refuters + 3 deciders) beats the plain board (5 deliberators) on the same boards by **+10.8 points [+1.4, +20.7]**.

**Part 1, planted boards** (percent; task-clustered 95% intervals; "plain, 3 deciders" is every 3 of the plain board's 5 deliberators):

| | A, ARC-AGI-1 | A, ARC-AGI-2 | C, ARC-AGI-1 | C, ARC-AGI-2 |
| --- | --- | --- | --- | --- |
| Correct answer in the minority (k = 1 or 2): divided minus plain | −2.2 [−9.5, +4.5] | −12.3 [−21.0, −3.7] | **+10.8 [+1.4, +20.7]** | +7.7 [−0.6, +16.7] |
| Same, against plain with 3 deciders | +3.4 [−3.6, +10.4] | −2.2 [−9.7, +5.7] | +12.7 [+4.0, +21.8] | +11.6 [+3.9, +20.3] |
| No correct answer posted (k = 0): divided / plain | 33.3 / 36.9 | 28.4 / 40.7 | 19.8 / 9.0 | 20.5 / 11.5 |
| Board wrong where the vote is right: divided / plain | 21.9 / 13.4 | 18.0 / 9.9 | 17.7 / 9.9 | 18.4 / 6.8 |
| All boards: divided minus plain | −6.2 [−10.8, −1.5] | −9.7 [−14.2, −5.3] | +1.5 [−3.8, +6.8] | −1.7 [−5.3, +2.1] |
| Refuters: correct proposals judged to fit / wrong ones judged to fit | 75 / 39 | 76 / 34 | 74 / 51 | 76 / 56 |

**Part 2, the 10-agent curve** (same pools, same posted proposals):

| Measure | ARC-AGI-1 | ARC-AGI-2 |
| --- | --- | --- |
| Divided minus plain board, all tasks | −2.0 [−7.1, +2.7] | −6.8 [−13.6, −0.6] |
| Divided minus plain, middle band (solo 5 to 50%) | −3.0 [−17.2, +10.1] | −13.3 [−31.7, +5.0] |
| Divided minus plain, solo above 50% (7 ARC-AGI-2 tasks) | | −14.3 [−28.6, −4.8] |
| Divided minus voting among 10, middle band | +14.1 [+1.0, +27.3] (the plain board: +17.2) | |
| Divided minus plain with 3 deciders, all tasks | +1.6 [−2.4, +5.5] | −5.1 [−11.5, +0.9] |
| Same, middle band | +4.7 [−7.5, +15.3] | |

**Reading.**
- **Refuters do what they were designed for.** When every wrong posted answer is the same, they lift the board by about 11 points on ARC-AGI-1 with zero to two correct answers posted, and by 5 to 10 points on ARC-AGI-2. Their checks are worth more there than the two deciders they replace.
- **They are unreliable judges.**
  - They reject about a quarter of correct proposals, and pass a third to a half of wrong ones.
  - In version C, the wrong slots repeat the task's most common, and usually most plausible, wrong answer, so one acceptance is repeated across every copy.
- **The false rejections cost more than the rescues gain.** On natural boards, correct answers are often the majority. The divided board drops a correct vote about twice as often as the plain board (18 to 22 percent against 7 to 13). Over all version-A boards it is 6 to 10 points worse.
- **On the reward curve the divided board never beats the plain board.**
  - In the middle band it still beats voting by 14 points on ARC-AGI-1, 3 points less than the plain board.
  - Holding the deciders at three, the refuters' checks are worth about what the two lost deciders were worth on ARC-AGI-1 (+1.6), and less on ARC-AGI-2 (−5.1).
- **In this form, division of labor does not pay for GPT-6 Luna at 10 agents.**
  - The refuter is the same model with the same thinking budget, given a narrower job, and its checks are too noisy to beat two more deciders.
  - There is no cell where this refuter pays, so step 3 (evolution with a role gene) does not run in this form, per the design note.
- **Why this is not the end of division of labor.** Gains from it usually come from a specialist's advantage: skill, tools or time. A natural next test gives the refuter one, such as more thinking (high effort) or a tool that runs the proposed rule on the worked examples. That test is not registered.

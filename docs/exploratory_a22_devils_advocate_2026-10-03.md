# A22: the devil's advocate (registered 2026-10-03, before any full-run call)

> **Status: registered 2026-10-03 at 18:46 EDT, before any full-run call.** Code fake-tested offline and smoke-tested live (60 calls) first. Results are appended below; nothing above them changes.

Exploratory. Condition `a22_devils_advocate_v1`. Kevin's idea and go (2026-10-03): "what if we see whether refutation pays as a function of consensus? Basically, you have a devil's advocate ... the people advocate for canonization, and the devil's advocate comes in and is just real difficult." Then: "Run the advocate test," after a price of about $30 to $40.

## Why

A18 and A19 put checkers on every board. A post hoc re-sort of their boards by how much the five posted answers agree (no model calls; `scripts/a22/analyze_a22.py` repeats it for the new arm) showed this pattern on ARC-AGI-1 planted boards:
- **Where 3 or more posted answers agree on a wrong answer,** refutation pays: +10.4 for A18's refuters and +18.0 for A19's coders with the tool.
- **Where the agreed answer is right,** it costs: −8.7 and −6.2.
- **Where no answer has 3 votes,** it does not help.

So refuting a consensus pays only if consensus is wrong often enough: roughly a quarter of the time with the tool, and half the time by judgment. On Luna's natural ARC-AGI-1 pools a 3-or-more consensus is wrong 15 times in 136, and a 4-or-more consensus 5 times in 92.

A devil's advocate is a different institution from a checker. It attacks only the leading answer, and the deciders are told the leader must survive its objections. This experiment measures that institution's value as a function of consensus.

## Design (GPT-6 Luna, 10 agents; `evo_blackboard/experiments/devils_advocate.py`, `scripts/a22/advocate.py`)

- **The board:** 1 devil's advocate + 4 deciders, replacing the plain board's 5 deliberators, so calls are matched.
- **The leading answer** is the grid posted by the most of the 5 proposals. Ties go to the lowest board slot, as plurality_vote; unreadable proposals abstain.
- **The advocate** sees the task and the 5 proposals with rationale and confidence.
  - It is told which proposals give the leading answer and asked to make the strongest honest case that it is wrong.
  - It works out the rule, applies it to every worked example and says exactly where it fails or what the examples do not support.
  - It may name one posted proposal as the better answer. It never proposes a new answer and never sees the test output.
  - Every objection must point to a specific worked example or step of the stated rule ("do not invent problems").
  - Strict JSON reply: `{"case_against", "better_alternative"}`. Naming a proposal that gives the leading answer counts as no alternative.
- **The deciders** see the proposals with rationale and confidence, plus:
  - which proposals give the leading answer;
  - the advocate's case (up to 1,500 characters) and its named alternative;
  - this instruction: "The advocate argues against it by role, whether or not it is right: weigh the case on its merits. The answer under scrutiny should be kept only if it survives the objections."
  - They reply in the board's format (grid, short rationale, confidence).
  - The board's answer is their plurality. A 2–2 tie goes to the lowest-index decider, as plurality_vote does everywhere; G0(4) below has the same rule.
- **One shared proposal order per board:** the advocate's case refers to proposal numbers, so the advocate and the deciders see the proposals in one seeded order.
- **The advocate runs on every board, whatever the consensus.** On boards where no answer is posted twice, it scrutinizes the answer the tie rule picks, and the prompt says so. This gives two arms:
  - **DA (always on):** the advocate's board on every board.
  - **DAtrig (triggered):** the advocate's board where 3 or more posted answers agree, and the plain board's own result elsewhere.
- **Boards:**
  - Part 1: A17's 2,286 planted boards. Version A has natural wrong answers and version C a false consensus, with k = 0 to 5 correct of 5, on ARC-AGI-1 and ARC-AGI-2.
  - Part 2: A10's 474 curve pools (natural).
  - Both use A19's builders, checked against A17's and A18's committed rows.
- **Calls:** 13,800 (2,760 advocates, 11,040 deciders). Medium effort, 32,768-token cap, seed 122001.

## Endpoints (fixed now)

The bootstrap is A19's: tasks resampled, 10,000 draws, seed 20261003. ARC-AGI-1 and ARC-AGI-2 are never pooled.
- **Primary:** part 1, versions A and C together, ARC-AGI-1, boards where 3 or more posted answers agree on a **wrong** answer: **DA − G0** board accuracy. **Met** if the 95% interval lies above 0.
- **Key estimate: the break-even share of wrong consensus,** p* = cost / (cost + gain).
  - gain = DA − G0 on boards whose 3-or-more consensus is wrong;
  - cost = G0 − DA on boards whose 3-or-more consensus is right.
  - Part 1, per benchmark; both pieces resampled jointly by task.
  - The advocate pays on average where more than p* of such consensuses are wrong. It is compared with the share of wrong consensus on natural boards (the curve and version A).
- **Secondary, descriptive:**
  - **By consensus:** DA − G0, DA − G0(4) (every 4 of the plain board's 5), S0 − G0 and S1 − G0, by how many posted answers give the leader (1–2, 3, 4, 5 of 5) and whether the leader is right.
  - **The two arms against the plain board:** DAtrig and DA against G0 on version A (all boards, and k = 1 or 2 for comparison with A18 and A19), on version C and on the curve (all tasks and the middle band, with voting among 10).
  - **The drop rate:** the board is wrong where the vote on the same posted proposals is right.
  - **What the advocate did:** unreadable replies, alternatives named and how often they were correct.

## Predictions (fixed now, from the post hoc re-sort)

- **Primary met:** the advocate helps against a wrong consensus, by about as much as A18's refuters (+10) or more.
- **Costly against a right consensus:** a few points.
- **Break-even:** p* between about 0.2 and 0.5 on ARC-AGI-1, above Luna's natural share of wrong consensus (0.11 on the curve, 0.15 on version A). So on natural ARC-AGI-1 boards the triggered advocate does not beat the plain board.
- **On ARC-AGI-2,** where a natural consensus is wrong about half the time (20 of 38 pools), the advocate may break even or pay.
- **Seen in the smoke test:** when it finds no flaw the advocate says so, which may let it cost less against a right consensus than the refuters did.

## Smoke test (live, before this registration)

`--part curve --limit 12 --concurrency 12`: 12 pools, 60 calls, 18:41 to 18:45.
- No failed calls, retries or length-outs. Every advocate reply was readable, and every decider reply had a grid.
- Tokens per call:
  - advocate: about 9,600 prompt and 1,350 completion;
  - decider: about 9,800 and 2,100.
- Cost: $0.12 at list price.
- **What the advocate wrote.** On these easy pools it mostly conceded, for example "The proposed rule reproduces both worked outputs ... So there is no demonstrated failure", and added only general doubts about extrapolation. It named an alternative on 2 boards.
- **Tie rule at work:** on one pool with a right 3-of-5 leader, two deciders kept it and two did not, and the 2–2 tie went against it.
- This checks the plumbing only.

## Cost, time and stop rules

- **Cost:** about $29 by this key's usage at the smoke test's rates, and up to about $40 at A18's refuter and decider rates. The smoke pools are easy, so the truth is likely in between.
- **Time:** about an hour, both parts at once, 128 boards in flight each; a board's 5 calls run one after another.
- **Stop rules:**
  - The watcher (`scripts/a22/run_and_watch.py`) stops both runs if this key's spend since launch passes $60 or the balance falls below $60.
  - A run with more than 10 percent failed calls after retry is reported as not interpretable.

## Launch commands (from the worktree root)

The first line is the watcher, which runs both parts. The second line is the analysis.

```
caffeinate -is ../evo-blackboard/.venv/bin/python -u scripts/a22/run_and_watch.py > runs/a22/watch_stdout.log 2>&1
../evo-blackboard/.venv/bin/python scripts/a22/analyze_a22.py --planted runs/a22/planted --curve runs/a22/curve --out runs/a22/analysis.json
```

## Fake runs (offline, before any live call)

- **Runs:** both parts ran end to end with fake advocate replies (every parse path, including transport failures that were retried) and FakeModel deciders: 11,430 and 2,370 calls.
- **Analysis:** `analyze_a22.py` produced every endpoint, the break-even share included, in about 20 seconds.
- **A check on the leader rule:** its wrong-consensus shares on natural boards equal the post hoc re-sort's:
  - curve ARC-AGI-1: 15 of 136 (3 or more agree) and 5 of 92 (4 or more);
  - version A ARC-AGI-1: 61 of 394.
- **Tests:** `tests/test_devils_advocate.py` covers the leader rule, prompts, schema, parser and the slot mapping of the named alternative.

## Not in this version

- **An advocate with the tool:** the rule runner on the leading answer, where its FITS was strong evidence.
- **A dishonest advocate:** one told to object whether or not it finds a flaw.
- **Evolution with an advocate gene** across environments that differ in how often consensus is wrong. That is the next step if the institution pays only where consensus is often wrong.

## Results (added 2026-10-03 19:35; nothing above was changed)

Both runs launched at 18:47:11. Part 2 finished after 15.3 minutes and part 1 after 45.0, at 19:33.
- **Calls:** 13,800, with no failed calls after retry (2 retried) and no length-outs.
  - Every advocate reply was readable.
  - 183 of 9,144 part-1 decider replies had no readable grid and count as misses.
- **Cost:** $29.45 by this key's usage. At list price the summaries give $28.47 and $6.15. Usage ran below list, likely because the four deciders of a board share one prompt.
- **Outputs:** `docs/a22_data/` holds rows and summaries of both parts, and `analysis.json`. The analysis rebuilds `analysis.json` byte for byte from the runs.

**Primary: met.** Part 1, versions A and C, ARC-AGI-1, the 394 boards where 3 or more posted answers agree on a wrong answer: DA − G0 = **+10.2 [+4.2, +16.7]**.

**By consensus, part 1, ARC-AGI-1** (percentage points; DA − G0, with A18's refuters and A19's tool coders on the same boards):

| Leader | Posted by | Boards | Plain board | DA − G0 | S0 − G0 (A18) | S1 − G0 (A19) |
| --- | --- | --- | --- | --- | --- | --- |
| right | 1–2 of 5 | 109 | 73.4 | +7.3 [−2.4, +17.0] | −5.5 | −0.9 |
| right | 3 of 5 | 222 | 84.2 | −1.8 [−9.0, +5.0] | −9.0 | −3.6 |
| right | 4 of 5 | 222 | 91.0 | −3.6 [−9.0, +1.4] | −11.3 | −6.8 |
| right | 5 of 5 | 222 | 96.4 | −3.6 [−9.0, +0.4] | −5.9 | −8.1 |
| wrong | 1–2 of 5 | 163 | 54.6 | −8.6 [−17.3, 0.0] | −4.9 | −5.5 |
| wrong | 3 of 5 | 149 | 54.4 | +4.7 [−3.2, +13.3] | +10.1 | +14.1 |
| wrong | 4 of 5 | 130 | 37.7 | +16.9 [+7.2, +26.4] | +10.0 | +25.4 |
| wrong | 5 of 5 | 115 | 9.6 | +9.6 [+2.7, +17.0] | +11.3 | +14.8 |

**Break-even share of wrong consensus** (3 or more agree; part 1):
- **ARC-AGI-1:** gain +10.2 [+4.2, +16.7], cost +3.0 [−0.1, +6.5], so **p* = 0.23 [0.00, 0.52]**. Consensus is wrong on 11% of the curve's natural pools and 15.5% of version A's boards.
- **ARC-AGI-2:** gain +3.5 [−2.0, +8.8], cost +2.7 [+0.4, +5.3], so p* = 0.44 [0.08, 1.00]. Consensus is wrong on 53% of the curve's pools and 9% of version A's boards.

**The two arms against the plain board:**

| | DAtrig − G0 (triggered) | DA − G0 (always on) | DAtrig − S0 | DAtrig − S1 |
| --- | --- | --- | --- | --- |
| Version A, ARC-AGI-1 | −0.3 [−3.1, +2.7] | −1.2 [−5.4, +3.0] | +5.9 [+1.2, +10.5] | +3.1 [−1.5, +7.5] |
| Version A, ARC-AGI-1, k = 1 or 2 | +2.2 [−0.4, +5.9] | +2.7 [−5.0, +9.9] | +4.5 | +0.4 |
| Version C, ARC-AGI-1 | +3.3 [−0.8, +7.4] | +3.3 | +1.8 | −3.1 |
| Version A, ARC-AGI-2 | −1.8 [−3.9, 0.0] | −3.7 [−6.8, −0.6] | +7.8 [+3.7, +12.3] | +10.7 [+4.3, +17.9] |
| Version C, ARC-AGI-2 | +1.1 [−3.0, +4.9] | +1.1 | +2.8 | +8.6 |
| Curve, ARC-AGI-1, all tasks | +1.4 [0.0, +3.0] | −1.4 [−6.1, +3.0] | +3.4 [−1.0, +8.4] | +6.7 [+2.4, +11.5] |
| Curve, ARC-AGI-1, middle band | +3.0 [−1.0, +8.1] | −4.0 | +6.1 | +17.2 [+6.1, +28.3] |
| Curve, ARC-AGI-2, all tasks | +2.3 [−0.6, +5.7] | −1.7 | +9.0 [+2.8, +15.8] | +4.5 |
| Curve, ARC-AGI-2, middle band | +6.7 [−1.7, +16.7] | 0.0 | +20.0 | +11.7 |

**More measures:**
- **Over voting among 10 on the curve,** the triggered advocate's board gains +7.4 [+3.0, +12.1] on ARC-AGI-1 and +20.2 [+9.1, +31.3] in its middle band. The plain board gains +6.1 and +17.2.
- **Board wrong where the vote is right** (version A, ARC-AGI-1): DA 13.6%, DAtrig 15.4%, plain board 13.4%, A18's refuters 21.9%, A19's coders 18.6%. On the curve, ARC-AGI-1: DAtrig 2.5%, plain board 3.2%.
- **What the advocate named** (part 1, ARC-AGI-1, 3 or more agree):
  - when the leader was right, an alternative on 63 of 666 boards (9%);
  - when the leader was wrong, the correct alternative on 141 of 394 (36%).
  - On the curve it named an alternative to a right 3-or-more leader on 2 of 121 pools.

**Reading.**
- **Refutation pays as a function of consensus, and the devil's advocate is the form of it that comes closest to paying its way.**
  - Against a wrong majority the advocate adds about 10 points, most where 4 of 5 agree (+16.9).
  - Against a right majority it costs about 3 points, a third of what A18's refuters cost (−6 to −11) and about half of A19's tool coders (−4 to −8).
  - The difference is the advocate's honesty. It rarely names an alternative to a right leader (9% of boards), and it names the correct one a third of the time when the leader is wrong. Its failure to find a flaw is itself evidence for the leader.
- **Triggering on consensus is what makes it work.**
  - Attacking a frontrunner that only 1 or 2 workers posted costs 8.6 points when that frontrunner is wrong.
  - So the always-on advocate loses on natural boards (−1.2 to −3.7). The triggered one, which acts only when 3 or more agree, breaks even or gains: −0.3 on version A, +1.4 [0.0, +3.0] on the curve's ARC-AGI-1 pools, +2.3 on ARC-AGI-2.
- **The break-even share (0.23 on ARC-AGI-1, interval 0 to 0.52) sits just above Luna's natural rate of wrong consensus (0.11 to 0.16).** That is why the triggered advocate about breaks even on natural boards.
  - It should pay where consensus is wrong more often: under the planted false consensus (+3.3 over all version C boards, +10.2 on its wrong-majority boards), and on the curve's ARC-AGI-2 pools, where a majority is wrong half the time (+2.3, middle band +6.7; not significant).
- **This is the first division of labor in the series that does not lose to the plain board on natural boards.**
  - It beats A18's refuters by 6 to 8 points on natural planted boards.
  - It beats A19's tool coders by 3 to 11, and by 17 in the curve's middle band.
- **Next step (Kevin's call, not registered): evolution with an advocate gene** across environments that differ in how often consensus is wrong. The institution should spread where consensus is often wrong and stay neutral or vanish where it is reliable.
  - A design must reckon with the size of the signal: about +3 points per board under a planted false consensus, and about 0 on natural boards.

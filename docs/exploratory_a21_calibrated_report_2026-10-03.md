# A21: a calibrated tool report for A19's specialists (registered 2026-10-03, before any full-run call)

> **Status: registered 2026-10-03 at 17:52 EDT, before any full-run call.** Code fake-tested offline and smoke-tested live (36 calls) first. Results are appended below; nothing above them changes.

Exploratory. Condition `a21_calibrated_report_v1`. Kevin's go: 2026-10-03 ("Push the results and run the calibrated test"), after a price of about $25. Follows A19 (`docs/exploratory_a19_tool_two_by_two_2026-10-03.md`).

## Question

A19's rule runner gave the specialists' deciders three verdicts. On natural ARC-AGI-1 boards they behaved like this:
- **FITS** is a strong signal: it came on 59% of programs for correct proposals and 4% for wrong ones.
- **FAILS** is about as common on correct proposals (22%) as on wrong ones (26%). A program can reproduce a correct answer and still miss a worked example.
- **COULD NOT VERIFY** leans wrong: 19% against 70%.

The decider prompt said otherwise. It described FAILS as damning ("So a program that produces this proposal's answer gets a worked example wrong") and COULD NOT VERIFY as neutral ("says nothing about the proposal, for or against"). Post hoc:
- when the correct answer got FAILS and no FITS, the board kept it 60% of the time;
- when it got only COULD NOT VERIFY, 34% of the time;
- when it got a FITS, 82 to 85% of the time.

**Do the specialists' boards do better when the deciders are told how reliable each verdict has been?**

## Design (GPT-6 Luna, 10 agents; A19's boards, programs and reports)

- **What is held fixed:** the boards (A17's 2,286; A10's 474 curve pools), both coders' programs and tool reports, and each decider's proposal order (A19's seed). Everything is rebuilt from A19's logs.
- **What is redrawn:** only the 3 decider calls per board, with new seeds (`a21dec`). The board's answer is their plurality, as in A19. This arm is called S1cal.
- **The one change:** the paragraph that explains the verdicts.
  - The verdict definitions stay word for word.
  - A19's two interpretive sentences are removed.
  - Added: how often each verdict came on correct and on wrong proposals elsewhere, and two sentences of explanation (`tool_roles.calibrated_rule_text`).
  - Everything else in the prompt is identical; a test checks this.
- **Calibration from the other part.** No board sees numbers measured on its own part. Percent of S1's programs, on correct / wrong proposals, rounded half up:

| Shown on | Measured on | Benchmark | FITS | FAILS | COULD NOT VERIFY |
| --- | --- | --- | --- | --- | --- |
| Part 1 boards (A and C) | Part 2 (the curve) | ARC-AGI-1 | 79 / 3 | 9 / 22 | 11 / 75 |
| Part 1 boards (A and C) | Part 2 (the curve) | ARC-AGI-2 | 42 / 2 | 27 / 21 | 32 / 77 |
| Part 2 pools | Part 1, version A | ARC-AGI-1 | 59 / 4 | 22 / 26 | 19 / 70 |
| Part 2 pools | Part 1, version A | ARC-AGI-2 | 29 / 4 | 21 / 18 | 50 / 78 |

  - Each decider sees its own benchmark's line; the benchmark is not named.
  - The runner recomputes these numbers from A19's committed rows and refuses to start if they differ.
  - Part 1's version C boards get the same numbers as version A: the deciders cannot tell which version they face.
- **Faithful rebuild.** Every A19 check is re-judged from the logged program outputs with A19's judge. It must match A19's logged verdict, reason, fidelity and example results, and the verdicts in A19's rows. Otherwise the run refuses to start. Before this registration, all 27,600 checks matched (2,286 boards and 474 pools, 2 coders, 5 proposals each).
- **Calls:** 6,858 (part 1) and 1,422 (part 2), 8,280 in all, at medium effort with a 32,768-token cap, as in A19.
- **Scripts:**
  - `scripts/a21/calibrated_deciders.py` (runner);
  - `scripts/a21/analyze_a21.py` (analysis);
  - `scripts/a21/run_and_watch.py` (watcher);
  - tests in `tests/test_a21_calibrated.py`.

## Endpoints (fixed now)

The bootstrap is A19's: tasks resampled, 10,000 draws, seed 20261003. ARC-AGI-1 and ARC-AGI-2 are never pooled.
- **Primary:** part 1, version A (natural wrong answers), ARC-AGI-1, all boards: **S1cal − S1** board accuracy (paired, same boards and programs). **Met** if the 95% interval lies above 0.
- **Secondary, descriptive:**
  - **Contrasts:** S1cal − S1, S1cal − G0, S1cal − S0, S1cal − G1(3), and S1 − G0 for reference.
    - Part 1: in every cell (A and C × ARC-AGI-1 and ARC-AGI-2), at k = 1 or 2, at k = 0 and over all boards.
    - Part 2: by benchmark and A10 solve-rate band, with S1cal − voting among 10.
  - **The drop rate:** the board is wrong where the vote on the same posted proposals is right.
  - **Accuracy by verdict:** board accuracy of S1 and S1cal by what the tool said about the correct answer (some FITS; FAILS but no FITS; only COULD NOT VERIFY), on part 1 boards with 1 to 4 correct answers posted.
- **Gate (decision rule):** part 2, ARC-AGI-1, all tasks: S1cal − G0 interval above 0. If met, evolution with a role gene becomes a candidate next step, with its own registration and Kevin's go.

## Predictions (fixed now)

- Correct answers that got FAILS and no FITS are kept more often. Boards whose correct answer got only COULD NOT VERIFY may do worse, since the note says that verdict leans wrong.
- Net: a gain on natural boards (the primary), smaller or none under a false consensus, where FAILS was informative.
- The gate is unlikely to be met: on the curve, S1 was 5.4 points below the plain board.

## Smoke test (live, before this registration)

`--part curve --limit 12 --concurrency 12`: 12 pools, 36 calls, 17:47 to 17:51.
- No failed calls, no retries, no length-outs. One reply had a parse error and counts as a miss, as in A19.
- About 10,400 prompt and 2,700 completion tokens per call; $0.09 at list price.
- On these 12 pools S1cal was right on 9 and A19's S1 on 9. This checks the plumbing only.

## Cost, time and stop rules

- **Cost:** about $23 at list price and about $24 by this key's usage.
  - Basis: A19's own S1 decider calls (about 9,000 prompt and 3,700 completion tokens on part 1; 8,200 and 4,100 on part 2) times 8,280 calls.
  - The calibrated paragraph adds about $0.14.
- **Time:** about 75 minutes for part 1 and 15 for part 2, both at once, at 128 boards in flight each.
- **Stop rules:**
  - The watcher (`scripts/a21/run_and_watch.py`) stops both runs if this key's spend since launch passes $40 or the balance falls below $60.
  - A run with more than 10 percent failed calls after retry is reported as not interpretable.

## Launch commands (from the worktree root)

The first line is the watcher, which runs both parts. The second line is the analysis.

```
caffeinate -is ../evo-blackboard/.venv/bin/python -u scripts/a21/run_and_watch.py > runs/a21/watch_stdout.log 2>&1
../evo-blackboard/.venv/bin/python scripts/a21/analyze_a21.py --planted runs/a21/planted --curve runs/a21/curve --out runs/a21/analysis.json
```

## Fake runs (offline, before any live call)

- **Runs:** both parts ran end to end with FakeModel deciders, after every check was rebuilt and matched: 6,858 and 1,422 calls, under a minute each.
- **Analysis:** `analyze_a21.py` produced every endpoint in about 40 seconds. Its S1 − G0 reference reproduces A19's (−3.5 [−8.4, +2.0] on version A, ARC-AGI-1, all boards).
- **Tests:** 668 pass (1 skipped). The new ones cover:
  - the calibrated text;
  - the unchanged A19 default;
  - the calibration numbers recomputed from A19's committed rows;
  - the rebuild of every verdict path from logged outputs.

## Not in this version

- **Calibrating the generalists' (G1) decide calls.** They judge their own programs.
- **A repair round.**
- **Evolution with a role gene.** It waits on the gate.

## Results (added 2026-10-03 18:28; nothing above was changed)

Both runs launched at 17:53:05. Part 2 finished after 8.8 minutes and part 1 after 31.5, at 18:26.
- **Calls:** 8,280, with no failed calls after retry and no length-outs. Replies without a readable grid: 166 and 38, against 174 and 41 for A19's deciders.
- **Cost:** $24.95 by this key's usage. At list price the summaries give $19.09 and $4.11.
- **Outputs:** `docs/a21_data/` holds rows and summaries of both parts, and `analysis.json`. The analysis rebuilds `analysis.json` byte for byte from the runs.

**Primary: not met.** Part 1, version A, ARC-AGI-1, all boards: S1cal − S1 = **−0.4 [−4.3, +3.5]**.

**Part 1, planted boards** (percentage points; task-clustered 95% intervals):

| | A, ARC-AGI-1 | A, ARC-AGI-2 | C, ARC-AGI-1 | C, ARC-AGI-2 |
| --- | --- | --- | --- | --- |
| All boards: S1cal − S1 (the primary is the first cell) | −0.4 [−4.3, +3.5] | −0.8 [−5.8, +4.1] | −0.9 [−4.3, +2.7] | +1.5 [−2.8, +6.0] |
| All boards: S1cal − G0 (S1 − G0) | −3.9 [−8.7, +0.9] (−3.5) | −13.4 [−21.2, −6.6] (−12.6) | +5.6 [+0.3, +10.8] (+6.5) | −6.0 [−12.4, −0.2] (−7.5) |
| k = 1 or 2: S1cal − S1 | −1.4 [−8.1, +5.4] | +1.8 [−5.6, +9.3] | −2.2 [−8.6, +4.5] | −3.9 [−13.5, +5.8] |
| k = 1 or 2: S1cal − G0 | +0.4 [−7.7, +8.1] | −11.7 [−21.6, −1.2] | +18.0 [+8.6, +27.9] | 0.0 [−9.0, +9.6] |
| k = 1 or 2: S1cal − G1(3) | −0.9 [−7.7, +5.9] | +4.3 [−3.1, +11.7] | +8.6 [+1.8, +15.3] | −0.6 [−9.0, +7.7] |
| Board wrong where the vote is right: S1cal / S1 / G0 | 19.2 / 18.6 / 13.4 | 25.1 / 26.0 / 9.9 | 17.1 / 15.6 / 9.9 | 22.2 / 28.6 / 6.8 |
| Correct answer has a FITS: S1cal − S1 | −1.0 [−5.6, +3.7] (295 boards) | +2.3 [−4.3, +10.3] (128) | −4.3 [−9.1, +0.3] (326) | +1.4 [−8.0, +9.9] (146) |
| Correct answer has FAILS, no FITS: S1cal − S1 | −4.3 [−14.8, +5.7] (117) | +7.0 [−1.0, +17.1] (100) | +2.1 [−8.0, +15.1] (94) | +7.4 [−3.9, +22.5] (81) |
| Correct answer has only COULD NOT VERIFY: S1cal − S1 | +15.6 [−19.2, +36.2] (32) | −2.1 [−12.6, +7.7] (96) | −8.3 [−23.5, +9.1] (24) | +1.2 [−10.6, +14.1] (85) |

**Part 2, the 10-agent curve:**

| Measure | ARC-AGI-1 | ARC-AGI-2 |
| --- | --- | --- |
| S1cal − S1, all tasks | +3.4 [−0.7, +7.7] | −4.5 [−11.9, +1.7] |
| S1cal − G0, all tasks (gate; S1 − G0 was −5.4 and −2.3) | −2.0 [−6.4, +2.7] | −6.8 [−12.4, −1.7] |
| S1cal − S1, middle band (solo 5 to 50%) | +7.1 [−2.0, +16.2] | −11.7 [−30.0, +5.0] |
| Middle band, minus voting among 10: S1cal / S1 / G0 | +10.1 [0.0, +20.2] / +3.0 / +17.2 | +5.0 / +16.7 / +21.7 |
| Board wrong where the vote is right: S1cal / S1 / G0 | 4.4 / 8.2 / 3.2 | 17.6 / 14.7 / 5.9 |

**Gate: not met.** On the curve, ARC-AGI-1, S1cal − G0 = −2.0 [−6.4, +2.7].

**Reading.**
- **Calibration does not fix the tool board.** On natural ARC-AGI-1 boards the calibrated deciders do exactly as well as A19's (−0.4). Under a false consensus the specialists keep their lead over the plain board (+18.0 at k = 1 or 2) and over generalists with the same tool (+8.6).
- **What the deciders were told about FAILS seems to matter more than the numbers' accuracy.** Post hoc, because the design crosses the two parts:
  - **Part 1's deciders** were shown the curve's rates, where FAILS leans wrong (9% of correct proposals, 22% of wrong ones). That is close to A19's own framing, and nothing changed. That includes boards whose correct answer got FAILS and no FITS: −4.3 on ARC-AGI-1.
  - **The curve's deciders** were shown part 1's rates, where FAILS is about as common on correct proposals as on wrong ones (22% against 26%).
    - On ARC-AGI-1 they dropped a correct vote about half as often as A19's deciders (4.4% against 8.2%; the plain board: 3.2%).
    - Their board gained 3.4 points overall and 7.1 in the middle band.
    - That closed most of its gap to the plain board (−2.0 from −5.4), but it did not beat it.
  - On ARC-AGI-2 the same note did worse (−4.5 overall), on few solvable tasks.
- **The bottleneck is the machine, not the reading of it.** Telling the deciders how reliable the verdicts are recovers part of the false alarms' cost at best. A machine that raises fewer false alarms would need a better coder. Two options:
  - a repair round, in which a coder sees its failing report and tries once more;
  - more coders per proposal.
- **The role-gene step stays closed:** neither A19 nor A21 meets the gate.
- **Next steps** are Kevin's call (not registered).

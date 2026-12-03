# A31: a "paranoid" supervisor over the devil's advocate (registered 2026-10-09 at 15:10 EDT, before any full-run call)

Exploratory. Kevin's go: 2026-10-09 ("we can do the supervisor test"). The idea is Alejandro's (2026-10-07). It changes no earlier result.

## The question

A26 put a supervisor between the devil's advocate and the deciders. It withheld 84% of the objections against a right answer but barely changed the outcome, because the objections that mislead the deciders mislead the supervisor too: it is the same model.

Alejandro asked: what if the supervisor is prompted to demand more? The blackboard already shows that one model can improve on itself through communication, so "the same model" cannot be the whole explanation. A different stance might give the same model different blind spots.

The alternative reading is that a stance moves the supervisor's threshold and nothing else: it believes fewer objections, or more, but the same kind. This experiment tells the two apart.

## Design: A26's test with one thing changed

- **The stance.** One paragraph is added after A26's supervisor instruction (`evo_blackboard/experiments/supervisor.py`). With no stance the prompt is A26's, character for character (test).
  - **strict:** hard to convince by the advocate's case. A claim counts only if the supervisor has reproduced it step by step on a worked example. If it cannot tell, the verdict is "fails" and the case is withheld.
  - **doubting:** hard to satisfy about the group's answer. Agreement among copies of one model proves little. The case fails only if every claim in it is found false. If the supervisor cannot tell, the verdict is "holds".
- **Why two stances.** "Demand more" can point at the objection or at the group's answer. Running both also gives three supervisors on the same cases (doubting, A26's, strict), which is what shows whether a stance moves a threshold or changes what the supervisor can see.
- **Cases:** A26's, unchanged. The 3,180 planted advocate cases (1,060 ARC-AGI-1 consensus boards, three advocate draws each; leader right on 1,998, wrong on 1,182) and the 661 natural cases from A25. Every case is the logged one, in the shown order the deciders saw.
- **Outcomes, with common random numbers throughout:**
  - the case passes: the banked advocate board's outcome, as in A26;
  - the case is withheld and A26 withheld it too: A26's banked deciders, who answered the identical withheld-case prompt;
  - the case is withheld here but passed in A26: 4 new deciders with A26's withheld-case prompt, plurality as everywhere.
- **Model:** `openai/gpt-6-luna`, medium effort, `max_tokens` 32,768, synchronous calls, as in A26. Seed 131101.

## Endpoints (`scripts/a31/analyze_a31.py`; task-clustered bootstrap, 10,000 draws, seed 20261009)

- **Primary (planted, strict stance): A26's primary, unchanged.** The supervisor board minus the advocate board on cases whose leader is right, with the 95% interval above 0. As in A26, the layer pays only if the break-even share p* is also lower with the supervisor than with the advocate alone.
- **Key secondary: separation.**
  - Harmful cases: the leader is right, the plain board is right and the advocate board is wrong.
  - Helpful cases: the leader is wrong, the plain board is wrong and the advocate board is right.
  - Separation is the share of harmful cases withheld minus the share of helpful cases withheld.
  - A stance gives the supervisor a different blind spot if its separation exceeds A26's with the interval of the difference above 0. A stance that only moves the threshold withholds more (or fewer) of both kinds and leaves the separation where it was.
- **Also reported:** for each stance, all of A26's registered secondaries; the three supervisors side by side (share withheld and board accuracy, by the leader's status); each stance's board against A26's supervisor board on the same cases; the natural cases by environment.

**Predictions, recorded before the run:**

1. The strict supervisor withholds more than A26's on both right-leader and wrong-leader cases; the doubting supervisor withholds fewer on both.
2. Neither stance's separation exceeds A26's.
3. The layer does not pay under either stance.

If the predictions hold, the reading for the paper is that a fourth role made of the same model adds nothing whatever its disposition, and a supervisor from a different model is the test that remains.

## Cost and stop rules

- **Projected:** about $20. The supervisor's call costs about $0.0014 a case (A26), so the two stances cost about $11 on 3,841 cases. New deciders cost about $0.0097 a case and are needed only where a case is newly withheld: at most about $12 if the strict supervisor withheld everything.
- **Ceiling:** $35 of this experiment's own spending, read from its own call logs at Luna's list price. The key is shared with other work, so the key's usage is not used.
- **Balance floor:** $60.
- **Watcher:** `python scripts/a31/run_and_watch.py --detach`, four runs, each in its own session.

## Checks before launch

- Offline tests: the stance adds only its paragraph; a fake run reuses both banks and pays only for newly withheld cases; A26's analysis reads the new rows; the separation statistic on made-up cases.
- A smoke test (24 cases of each of the four runs), reported below before the full run.

## Smoke test (2026-10-09, 15:11 to 15:12 EDT; added at 15:12, before the full run)

- 24 cases of each of the four runs: 96 supervisor calls, no failed calls, no retries, no length-outs, every verdict readable. One minute, $0.13 at list price.
- No new decider call was needed: every case these supervisors withheld had also been withheld in A26, so A26's banked deciders were used.
- Verdicts on the first 24 planted cases: strict withheld 18 and doubting 17, against A26's 18. On the first 24 natural cases both withheld 13, as A26 did.
- These 96 answers are not part of the full run, which starts again from the first case in new folders.

## Results (live, 2026-10-09, 15:12 to 15:23 EDT; added at 15:24; nothing above was changed)

- **Run:** 7,682 supervisor calls (3,841 cases under each stance) and 1,800 new decider calls. No failed calls, no retries, no length-outs, every verdict readable. 10.1 minutes.
- **Cost:** $14.33 at list price, by this experiment's own call logs. The stop rules never fired.
- **Outputs:** `docs/a31_data/` holds each run's rows and summary, and `analysis.json`. `analyze_a31.py --runs runs/a31` rebuilds it.

### Registered endpoints (planted: 3,180 cases on 37 tasks; percentage points; task-clustered 95% intervals)

**Primary: not met.** Where the leader is right, the strict supervisor's board beats the advocate board by only **+1.0 points [−0.8, +3.3]**. By A26's rule the layer does not pay.

| | Advocate alone | A26's supervisor | Strict | Doubting |
| --- | --- | --- | --- | --- |
| Cases withheld, leader right (1,998) | none | 84.2% | 90.0% | 77.1% |
| Cases withheld, leader wrong (1,182) | none | 39.4% | 39.9% | 33.3% |
| Cost against the plain board, leader right | 3.5 [1.1, 6.3] | 3.0 [1.1, 5.2] | 2.5 [0.9, 4.1] | 3.1 [1.2, 5.5] |
| Gain against the plain board, leader wrong | 8.7 [3.4, 14.3] | 10.0 [5.2, 15.1] | 9.8 [4.9, 14.9] | 9.5 [4.5, 14.7] |
| Break-even share p* | .28 [.10, .58] | .23 [.08, .45] | .20 [.07, .42] | .25 [.09, .50] |

- The doubting supervisor's primary is +0.4 [−0.8, +1.5], also not met.
- Against A26's supervisor on the same cases, the strict board is +0.5 [−0.5, +1.9] where the leader is right and −0.2 [−1.0, +0.7] where it is wrong. The doubting board is −0.2 [−0.7, +0.4] and −0.5 [−1.5, +0.5].
- The break-even share falls from .28 to .20 with the strict supervisor, but the difference is not established (−.08 [−.25, +.04]).
- The column for A26's supervisor is from A26's own analysis (`docs/a26_data/analysis.json`).

### Key secondary: separation (173 harmful and 218 helpful cases)

| Supervisor | Harmful cases withheld | Helpful cases withheld | Separation | Minus A26's |
| --- | --- | --- | --- | --- |
| Doubting | 60.7% | 12.8% | .48 [.30, .66] | −.00 [−.08, +.07] |
| A26's | 63.6% | 15.6% | .48 [.32, .65] | |
| Strict | 75.7% | 18.3% | .57 [.41, .72] | +.09 [−.01, +.19] |

**By the registered rule, neither stance separates better than A26's supervisor.** The strict supervisor's estimate is positive and its interval only just includes zero.

### The predictions

1. **Held, with a qualification.** The strict supervisor withheld more than A26's on both sides and the doubting supervisor fewer on both. But the strict supervisor's increase was lopsided: 5.8 points more where the leader was right and 0.5 more where it was wrong. The doubting supervisor's change was even: 7.1 and 6.1 points fewer.
2. **Held by the registered rule, narrowly.** See the separation table.
3. **Held.** The layer does not pay under either stance.

### Natural cases (661; secondary)

- **Trap tasks (325 cases):** supervisor minus advocate is +0.6 [−0.9, +2.5] for strict and +0.3 [−0.9, +1.9] for doubting. Both boards keep the advocate's gain over the plain board (about +10 points).
- **Reliable tasks (336 cases):** +0.3 [0.0, +0.9] for both.
- Only 3 of the trap cases are harmful by the definition above, so separation cannot be read there.

### Reading

- **A stance does not turn the supervisor into a layer that pays.** Whatever its disposition, the board's accuracy moves by a point at most, inside the noise, as in A26.
- **The demanding stance is not a pure threshold shift, though.** The doubting supervisor behaves like a moved threshold: it lets through more of everything. The strict supervisor blocked 12 points more of the harmful objections and only 3 points more of the helpful ones. That is the direction Alejandro's idea predicts. With 173 harmful cases it is not established.
- **Why accuracy still barely moves:** the harmful objections are a small share of all cases (173 of 1,998 where the leader is right), and the strict supervisor still lets a quarter of them through.
- **What would settle it:** more harmful cases, which means more advocate draws on boards where the leader is right, or a supervisor from a different model.

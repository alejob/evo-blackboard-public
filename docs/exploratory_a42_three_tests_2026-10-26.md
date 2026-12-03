# A42: three tests of the sequence-of-calls hypothesis (registered 2026-10-26, before any full-run call)

Exploratory. Kevin's go, 2026-10-26: "run tests 1-3", for tests 1 to 3 of `docs/note_sequence_of_calls_hypothesis_2026-10-26.md` at the price given to him (about $47). It changes no earlier result. It builds on A40 and A41 (pull requests 40 and 42).

Test 3 mixes two models on one board, which departs from one model per experiment. The note offers it for Alejandro's view. Kevin chose to run it now; it is descriptive of what mixing does and changes nothing in the single-model experiments.

## Why

Alejandro's hypothesis is that with one model, a group of calls is a sequence of calls, and its gain over one call is a better use of a fixed budget. The note states four testable forms of it. These three tests address three of them:
- **Test 1, the board in one context:** the walls form (H3), and the concentration form (H1) with the thinking forced by the task's structure rather than by a setting.
- **Test 2, every judge its own advocate against one specialist advocate:** H3 and the value of a specialized role, at the same number of calls.
- **Test 3, mixed-model boards:** the best-member form (H4).

## Design (`scripts/a42/three_tests.py`; boards, prompts and seeds fixed by the code and its unit tests)

### Test 1: the board in one context

- **Boards:** A40's own boards (Luna 640 natural and 192 planted; Haiku 468 natural), redrawn by A40's code and checked against A40's `boards.json` before any call.
- **The call:** one call per board, at medium effort with 65,536 output tokens. It reads judge 1's prompt with one instruction added before the closing lines: "Work through this as five separate, independent assessments, the way five different judges would. In each assessment, examine the worked examples and the proposals afresh and reach your own answer; do not simply carry an earlier assessment's conclusion forward. Then give your final answer."
- **The reply:** five assessments (a short rationale and a grid each), then a final grid, rationale and confidence.
- **Two answers from one call:** the plurality of its five assessments (the board's own procedure, in one context), and its final answer.
- **Compared with:** A40's board on the same boards (five calls, read from A40's rows).

### Test 2: every judge its own advocate against one specialist advocate

- **Boards:** consensus boards (3 or more of 5 posted answers agree) from each model's bank on its trap tasks (Luna: A25's 13; Haiku: A32's 35) and its middle-difficulty tasks (its confirmation lists).
  - Per task, seeded draws of 5 banked answers (at most 80) until 8 consensus boards are found.
  - Task ids that appear in both ARC-AGI-1 and ARC-AGI-2 are used only if the model's own lists give the source.
  - Result: Luna 423 boards on 61 tasks (104 trap, 319 middle); Haiku 490 boards on 65 tasks (272 trap, 218 middle).
- **The specialist board:** A22's, call for call (its prompts, seeds and shared order): 1 devil's advocate makes the case against the leading answer, and 4 deciders read it and answer.
- **The self-advocate board:** 5 judges see the same proposals in the same shared order, with the same leading-answer sentence.
  - Each is told to act as its own devil's advocate, in the advocate's instruction addressed to the judge, then to weigh its case under the deciders' rule: "The answer under scrutiny should be kept only if it survives the objections."
  - Each replies with its case (at most 200 words), then a grid, rationale and confidence.
- **Both boards** use 5 calls at medium effort; the answer is the plurality of the deciders or judges.

### Test 3: mixed-model boards

- **Tasks:** the 24 tasks on both Luna's and Haiku's confirmation lists.
- **Boards:** per task, 12 boards for each of three sources, drawn without replacement and shuffled.
  - The sources: 5 posted answers from Luna's bank, 5 from Haiku's, or mixed (3 Luna and 2 Haiku on even boards, 2 and 3 on odd).
  - That gives 288 boards per source.
- **Judging:** each board is judged by the plain board (5 judges, `plain_board`'s prompts, views and seed rule), once with Luna judges and once with Haiku judges.

### Transport

As A40 and A41: Luna on OpenAI's flex tier through OpenRouter, synchronous; Haiku through the Batch API pinned to Anthropic, in waves (test 2 needs two: advocates and self-advocates, then deciders), then every board is read from the answer cache.

## Registered analysis (`scripts/a42/analyze_a42.py`; task-clustered bootstrap, 10,000 resamples of tasks, seed 20261026, A40's code)

- **Test 1, primary:** per model and part, A40's board minus the one-context plurality, on the same boards.
  - The board wins if the 95% interval lies above 0; the one context wins if it lies below 0; otherwise not distinguished.
  - Secondary: board minus the one-context final answer; the one-context plurality minus judge 1 alone; output tokens per board; how many different answers the five assessments give; failures.
- **Test 2, primary:** per model, the specialist board minus the self-advocate board, on the same boards; read as above.
  - Secondary: by environment (trap, middle); by whether the leading answer is right; how often each keeps the leading answer; tokens per board; failures.
- **Test 3, primary:** per judge model, the mixed board minus the Luna board and minus the Haiku board, paired on (task, board).
  - The mixed board beats both if both intervals lie above 0.
  - A single-model board beats the mixed one if either interval lies below 0.
  - Otherwise the mixed board does not beat both.
  - Secondary: the vote of the posted answers per source; accuracy by the number of correct posted answers.

## Predictions (written before any full-run call)

**Disclosure.** A41's results were in hand when these were written. One judge thinking about twice as long as a medium judge beat the five-judge board on both models (Luna −11.4 [−17.0, −5.9], Haiku −7.7 [−13.5, −1.9]). So were the smoke tests below. Both changed what we expect from test 1.

1. **Test 1, one context.**
   - **Agreement:** the five assessments in one context will agree with each other more than A40's five judges do. The mean number of different answers per board will be lower, because a context carries its first assessment forward. The smoke test showed one answer per context on both of its boards.
   - **Primary:** the one-context plurality will match or beat the board, not lose to it. A41 says one call that thinks longer beats the board, and writing five assessments makes the call think about twice as long (smoke test: about 9,300 output tokens on Luna).
   - **The walls question:** in this design it is answered by the agreement measure, not by accuracy. If one context matches the board while its assessments agree far more, the board's independence is not what earns its accuracy on these boards.
2. **Test 2, advocates.** The specialist board and the self-advocate board will not be distinguished. If anything the self-advocates will do better: each does the advocate's thinking itself (smoke test: about 4,900 output tokens a self-advocate against 2,100 a decider), and A41 says more thinking per call helps.
3. **Test 3, mixed boards.** The mixed board will not beat both single-model boards. It will fall between them, above the weaker model's board.

If test 1 shows the board winning while the one context's assessments mostly agree, the separate contexts do work that one context cannot, and we will say so.

## Smoke tests (2026-10-26, through the same code; answers not part of the analysis)

Every smoke run used the first 2 boards in order (for test 3, the first 2 boards of each source):
- **Test 1, Luna:** 2 calls, no failures; 9,279 output tokens a call.
  - Board 1: four readable assessments (one unreadable), all giving the same right answer.
  - Board 2: five assessments, all giving the same wrong answer, where two of A40's five judges were right.
  - $0.0055.
- **Test 2, Luna:** 2 trap boards, 20 calls, no failures, both advocate replies readable. Output per call: the advocate 2,004, a decider 2,122, a self-advocate 4,935. $0.0257.
- **Test 3, Luna judges:** 6 boards, 30 calls, no failures; 4,430 output tokens a call; $0.0452.
- **Test 3, Haiku judges:** 6 boards, 30 calls, no failures; 6,777 output tokens a call; $0.0636.
- **Tests 1 and 2 on Haiku** (appended at 23:55 EDT, after the other four full runs had started and before these two):
  - **Test 1:** 2 calls, no failures; 8,002 output tokens a call; five readable assessments on each board, with 2 different answers on the first board and 1 on the second. $0.0049.
  - **Test 2:** 2 middle-difficulty boards, 20 calls, no failures, both advocate replies readable. Output per call: the advocate 1,988, a decider 3,534, a self-advocate 3,470. $0.0253.
  - Nothing in the design changes.

## Price (from A40's and A41's token counts at the discounted tiers)

| Test | Calls | Expected | Ceiling |
| --- | --- | --- | --- |
| 1, Luna | 832 | $4.5 | $8 |
| 1, Haiku | 468 | $4.7 | $8 |
| 2, Luna | 4,230 | $7 | $12 |
| 2, Haiku | 4,900 | $14 | $20 |
| 3, Luna judges | 4,320 | $6.5 | $10 |
| 3, Haiku judges | 4,320 | $10.4 | $16 |
| **Total** | 19,070 | **about $47** | $74 |

## Stop rules

- Each run stops if its own spending passes its ceiling (Luna's read from its call log at the flex price, Haiku's from its batch ledger), or if the account balance falls below $60.
- A run with more than 10% of calls failed after retry is reported as not interpretable.
- **Watchers:** `scripts/a42/run_and_watch.py --run <test>_<model> --detach`, logging to `runs/a42/watch_<run>.log`.

## Results (appended 2026-10-27, after all six runs; analysis as registered)

### The runs

| Run | Calls | Failed after retry | Cost |
| --- | --- | --- | --- |
| Test 1, Luna | 832 | 0 | $2.14 |
| Test 1, Haiku | 468 | 0 | $1.74 |
| Test 2, Luna | 4,230 | 0 | $5.57 |
| Test 2, Haiku | 4,900 | 0 | $8.40 |
| Test 3, Luna judges | 4,320 | 65 (1.5%; flex outages) | $7.01 |
| Test 3, Haiku judges | 4,320 | 0 | $11.47 |
| **Total** | 19,070 | | **$36.33** |

No stop rule fired and every run is under the 10% line. Data: `docs/a42_data/` (rows, summaries, boards, Haiku's batch ledgers, `analysis.json`, and the post hoc file below).

### Test 1: the board in one context

**Primary: A40's board minus the one-context plurality, on the same boards**

| | Boards (tasks) | Board | One context (plurality of its five) | Board minus one context [95%] | Reading |
| --- | --- | --- | --- | --- | --- |
| Luna, natural | 640 (64) | 54.2% | 45.3% | +8.9 [+4.1, +13.6] | **the board wins** |
| Luna, planted | 192 (64) | 56.8% | 43.2% | +13.5 [+5.2, +21.9] | **the board wins** |
| Haiku, natural | 468 (39) | 50.4% | 46.2% | +4.3 [−0.6, +9.4] | not distinguished |

**Secondary**

| | Luna, natural | Luna, planted | Haiku, natural |
| --- | --- | --- | --- |
| Board minus the one context's own final answer | +9.8 [+4.8, +14.7] | +13.5 [+5.2, +21.9] | +4.5 [−0.6, +9.4] |
| One-context plurality minus judge 1 alone | +3.1 [−1.9, +8.1] | +5.2 [−4.2, +14.6] | +4.7 [−0.9, +10.0] |
| Different answers per board: one context / A40's five judges | 1.06 / 2.72 | 1.04 / 2.69 | 1.41 / 2.57 |
| Right answers among the five: one context / A40's judges | 2.19 / 2.14 | 2.13 / 2.29 | 2.19 / 2.13 |
| Output tokens per board: one context / A40's five judges | 8,599 / 21,765 | 8,574 / 21,825 | 12,930 / 38,547 |

- **Same individual accuracy, different vote.** The one context's assessments are right about as often, one by one, as A40's separate judges: 2.19 against 2.14 of five on Luna. But they are near-copies, about one distinct answer per board on Luna, so a vote over them adds almost nothing to a single assessment. The separate judges' errors are spread over several answers, so their vote adds 11 to 12 points over a single judge. This is the jury-theorem mechanism, seen directly, and only the separate calls produced it.
- **Readability:** an average of 4.75 to 4.79 of the five assessments were readable.

### Test 2: every judge its own advocate against one specialist advocate

**Primary: the specialist board minus the self-advocate board, on the same consensus boards**

| | Boards (tasks) | Specialist | Self-advocates | Specialist minus self [95%] | Reading |
| --- | --- | --- | --- | --- | --- |
| Luna | 423 (61) | 62.7% | 61.9% | +0.7 [−3.0, +4.6] | not distinguished |
| Haiku | 490 (65) | 36.3% | 33.5% | +2.9 [−1.2, +7.4] | not distinguished |

**Secondary**
- **By environment:** Luna middle +0.9 [−3.7, +5.8] and trap 0.0 [−3.9, +3.9]; Haiku middle −0.5 [−7.4, +7.1] and **trap +5.5 [+1.1, +11.4]**.
- **How often the board kept the leading answer:** specialist 74.5% and self-advocates 79.0% on Luna; 70.4% and 76.9% on Haiku. The self-advocates argued against the consensus and then kept it more often.
- **When the leading answer was wrong:** the specialist board found the right answer more often (Luna 31.4% against 25.8%; Haiku 14.4% against 9.8%).
- **When the leading answer was right:** the self-advocates kept it slightly more often (Luna 92.6% against 89.1%; Haiku 90.9% against 89.5%).
- **Output tokens per board:** specialist 15,358 and self 21,189 on Luna; 22,439 and 28,216 on Haiku. The specialist board wrote about 25% less.
- No advocate reply failed or was unreadable.

### Test 3: mixed-model boards

**Primary, per judge model: the mixed board minus each single-model board, paired on (task, board); 288 boards per source**

| Judges | Luna's answers | Haiku's answers | Mixed | Mixed minus Luna's | Mixed minus Haiku's | Reading |
| --- | --- | --- | --- | --- | --- | --- |
| Luna | 60.8% | 67.0% | 67.0% | +6.3 [−2.8, +15.3] | 0.0 [−6.6, +6.3] | mixed does not beat both |
| Haiku | 61.5% | 49.3% | 57.3% | −4.2 [−13.5, +5.6] | +8.0 [+1.7, +14.6] | mixed does not beat both |

- **The vote of the posted answers:** Luna's 30.2%, Haiku's 43.4%, mixed 40.6%. On these 24 tasks Haiku's banked answers include more correct ones (1.50 a board against Luna's 1.06; mixed 1.23).

### The predictions

1. **Test 1:**
   - The assessments in one context agree more than separate judges: **supported**, strongly (about 1 distinct answer per board against 2.6 to 2.7).
   - The one context matches or beats the board: **not supported on Luna** (the board wins on natural and planted boards). **Supported on Haiku** (not distinguished).
   - As the registration said in advance: the board won while the one context's assessments mostly agreed, so **the separate contexts did work that one context could not.**
2. **Test 2:**
   - Not distinguished: **supported**.
   - "If anything the self-advocates will do better": **not supported**. The point estimates favour the specialist, significantly on Haiku's trap boards.
3. **Test 3:** the mixed board does not beat both: **supported** for both judge models. With Haiku judges it falls between the two, above the weaker. With Luna judges it ties the better one.

### Post hoc check (not registered; `scripts/a42/posthoc_a42.py`, `docs/a42_data/posthoc_own_vs_other.json`)

**Does a judge do better on the other model's proposals than on its own model's?**
- **Haiku judges, Luna's proposals minus Haiku's own:**
  - raw +12.2 [−0.3, +25.0];
  - **within boards with the same number of correct posted answers, +19.1 [+9.3, +28.5]**;
  - with no correct posted answer, Haiku judges were right 38.5% of the time on Luna's boards against 14.8% on their own.
- **Luna judges, Haiku's proposals minus Luna's own:** raw +6.2 [−5.6, +17.0]; within equal numbers of correct answers −1.2 [−12.0, +8.7].
- **Reading:** Haiku's judges are misled by Haiku's own wrong answers far more than by Luna's. Luna's judges show no such effect, and their raw gain on Haiku's boards comes from those boards holding more correct answers. This is one comparison chosen after seeing the data.

### What this means for the sequence-of-calls hypothesis

- **Walls (H3) fail on Luna.** The same procedure in one context gave one judgment five times, and lost to five separate calls by 9 to 14 points. On Haiku the direction is the same (fewer distinct answers, the board ahead by 4.3) but not distinguished. With one model, separate calls produce independent errors that one context does not, and a vote turns that independence into accuracy.
- **With A41:** one judge thinking longer beats five medium judges, so depth beat breadth at these settings. But breadth is real, and only separate calls deliver it. Whether it adds anything on top of depth is A43's question.
- **Specialization (test 2):** the specialist advocate and the self-advocates are not distinguished overall. The specialist is the one more willing to overturn a wrong consensus, and it does so with less writing.
- **Best member (H4) holds:** mixed boards did not beat the better single-model board. The post hoc result suggests where differences between models could pay: in who judges whose proposals.

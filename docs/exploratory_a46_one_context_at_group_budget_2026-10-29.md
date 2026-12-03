# A46: one judge, one context, at the deep board's budget (registered 2026-10-29, before any full-run call)

Exploratory. Kevin's go, 2026-10-29, in the Santiago working session with Alejandro: "Do the free look at A43 now, then 2" (item 2 being this test), then "Go, up to $60" for both models together. It changes no earlier result. It builds on A40, A41 and A43.

## Why

Alejandro's challenge is that the board's gain may be nothing more than more efficient thinking by one agent. A41 found that one judge thinking longer beat A40's board of five medium judges. A43 then found that five deep judges beat that one deep judge on both models (Luna +9.4 [+6.6, +12.2], Haiku +12.4 [+7.9, +16.9]), but the five wrote about five times the long judge's output (43,720 and 66,059 completion tokens a board, against about 8,930 and 13,254), and a single call will not think that long on request (A41). So A43 leaves open whether the group beats one agent that is given the group's budget.

A46 gives one judge that budget in one conversation. If the deep board still wins, breadth beats depth at equal tokens on these boards. If the one-context judge matches it, the group's advantage is a way around the depth limit of a single call, not more than that.

**Post hoc look at A43, run before this registration** (not registered; `scripts/a46/a43_posthoc_look.py`, output `docs/a46_data/a43_posthoc_look.txt` and `.json`). Where does the deep board beat the long judge?
- **Not concentrated on trap tasks.** Luna: trap +10.0 [+3.8, +17.5] (8 tasks), other +9.3 [+6.2, +12.1]. Haiku: trap +7.3 [−4.2, +17.7], other +13.7 [+9.1, +18.8].
- **Smallest where the long judge is stuck on a wrong answer** (the same wrong answer on at least 60% of a task's boards): Luna +3.3 (6 tasks), Haiku −11.1 (3 tasks). Largest where it varies (Haiku +18.1) or is stuck on the right answer (+10.6 on both). Across tasks, the share of boards on which the long judge repeats a wrong answer correlates negatively with the group's edge: Spearman −0.26 (Luna, permutation p 0.038, 64 tasks), −0.39 (Haiku, p 0.015, 39 tasks).
- **Reading:** where one deep reasoner is reliably wrong, four more independent deep reasoners of the same model mostly are too. The group's edge comes where the model's answers vary, which is where a vote has something to work with. That is the case a single continued conversation may or may not reproduce, and it is what A46 tests.

## Design (`scripts/a46/one_context.py`)

- **Boards:** A43's boards, which are A40's (Luna 640 natural and 192 planted; Haiku 468 natural), redrawn by A40's code and checked against A40's `boards.json` before any call.
- **The one-context judge:**
  - **Turn 1** is a fresh call with A41's long-judge prompt (judge 1's view of the posted answers, byte for byte), schema and matched setting: Luna effort "xhigh", Haiku effort "high", 65,536 output tokens, seeds of its own (`a46seq`). It is not A41's call reused: the next turn needs the reply exactly as the model gave it, reasoning included, and A41's log does not keep that.
  - **Turn t > 1** continues the same conversation. Every earlier turn stays in context as an assistant message, and then comes a fixed user message: "Reconsider the task from scratch. Check the rule behind your answer against every worked example, cell by cell. Consider whether another posted answer, or an answer no one posted, fits the worked examples better. Then reply in the same JSON format as before, with your final answer for the test input."
  - **Stop:** when the conversation's completion tokens (reasoning included, as the provider counts them) reach that board's A43 deep-board completion tokens; after 8 turns; or when a turn fails after its one retry (the conversation then ends on its last answered turn).
  - **The judge's answer** is its last answered turn. A board with no answered turn counts as wrong, as a failed call does everywhere.
- **What the continuation context carries** (measured on 2026-10-29 with a probe of a few cents, `scripts/a46/probe_reasoning.py`, output `docs/a46_data/probe_reasoning.json`: usage counts and record types only, no reasoning content):
  - OpenRouter returns each answer's reasoning in `reasoning_details`: for Luna, OpenAI's **encrypted** reasoning (`reasoning.encrypted`, format `openai-responses-v1`; the text is not readable by us); for Haiku, Anthropic's **reasoning text with a signature** (`reasoning.text`, format `anthropic-claude-v1`).
  - Sent back with the assistant message, it is accepted and counted as input by both providers: on the probe, the second turn read 802 prompt tokens with the reasoning carried against 36 + 746 for the question and the first turn's output (Luna), and 777 against 75 without it (Haiku).
  - **A46 carries it back on every turn.** So the judge continues its own full chain of thought, not just its visible answer: one agent thinking for a long time in one context, as close as these APIs allow. A row records whether every earlier turn's reasoning was returned and carried.
- **Transport:**
  - **Luna:** OpenAI's flex tier through OpenRouter, synchronous, as A41 and A43, with A43's resend on flex's "temporarily unavailable".
  - **Haiku: synchronous through OpenRouter, pinned to Anthropic** (no fallbacks), with A40's request fields (temperature 1.0, no top_p or seed), at list price. **This differs from A41 and A43,** which used the Batch API at half price: the batch answer cache keeps only the visible answer, and the next turn needs the reasoning too. Model, provider, setting and request fields are the same.
- **Compared with:** A43's deep board on the same boards, and, as secondaries, A41's long judge and the conversation's own first turn.

## Registered analysis (`scripts/a46/analyze_a46.py`; task-clustered bootstrap, 10,000 resamples of tasks, seed 20261026, A40's code)

Per model and part:
- **Primary:** A43's deep board minus the one-context judge's final answer, on the same boards. The deep board wins if the 95% interval lies above 0; the one-context judge wins if it lies below 0; otherwise not distinguished.
- **Secondary:**
  - the deep board minus the plurality over the judge's turns (ties to the earliest turn);
  - the final answer minus turn 1 (what continuing buys), and the final answer minus A41's long judge;
  - tokens written against the target, prompt tokens, turns, and the share of boards that reached the target;
  - distinct answers across turns; answer changes per board; changes from right to wrong and from wrong to right;
  - by the number of correct posted answers; failures; why conversations stopped; the share of conversations whose reasoning was carried on every turn.

## Readings, written before any full-run call

**What the smoke tests changed (see below).** Asked to continue, neither model writes anywhere near its first turn's length again: later turns averaged about 1,500 completion tokens on Luna and 1,000 on Haiku, against 4,000 to 11,000 for a first turn, under either wording of the continuation. With the 8-turn cap, the projection is that Luna's conversations reach about 56% of the deep board's tokens on average (16% of boards reach the target) and Haiku's about 36% (none). We keep the 8-turn cap: reaching the target would take about 24 turns on Luna and about 50 on Haiku, mostly restatements, at two to five times the price. So A46 compares the deep board with **one agent offered the group's budget and asked to keep using it**, not with one agent that actually spent it. The readings are written for that:

- **The deep board ahead, interval above 0, on both models:** on these boards one agent cannot match the group by continuing its own chain of thought, because it does not use the budget when asked to. Breadth beats depth as these models can be made to deliver depth. We do not call this a comparison at equal tokens; the tokens actually written are reported beside it.
- **Not distinguished or behind on both models:** we stop claiming that the group beats depth, and say only that breadth gets around the limit on how long one call will think. This reading is the stronger one here, since the one-context judge would have matched the group while writing fewer tokens.
- **Mixed across models:** reported as mixed, model by model.

**Predictions:**
1. The deep board beats the one-context judge on both models, by about as much as it beat A41's long judge in A43 (9 to 12 points): continuing adds little.
2. The final answer is not distinguished from turn 1 on either model.
3. The judge changes its answer on a small minority of boards (under 15%); changes from wrong to right outnumber changes from right to wrong.
4. The conversations write about half the deep board's tokens on Luna and about a third on Haiku.

## Stop rules

- Each run stops if its own spending, read from its turns log at the prices below, passes its ceiling (the watcher ends the run; the script also starts no new turn above it), or if the account balance falls below $60.
- A run with more than 10% of calls failed after retry is reported as not interpretable.
- **Watchers:** `scripts/a46/run_and_watch.py --run luna|haiku --detach`, under `caffeinate -i`, logging to `runs/a46/watch_<run>.log`.

## Fake test (2026-10-29, offline, the full design)

`--mode fake` on all boards of both models: 832 Luna boards (4,084 fake turns) and 468 Haiku boards (2,340), every conversation stopped at its target, reasoning carried on every turn, A43's deep board and A41's long judge read back exactly (Luna 75.0% and 65.6%, Haiku 70.5% and 58.1%). The analysis ran on the fake rows. Unit tests: `tests/test_a46_one_context.py` (stop at the target, reasoning carried back, the 8-turn cap, a failed turn ending the conversation, the row's counts, the ceiling).

## Smoke tests (2026-10-29, through the same code; answers not part of the analysis)

- **Smoke test 1, the registered wording** (`runs/a46/smoke_luna`, `smoke_haiku`): the first 2 natural and first 2 planted Luna boards, and the first 4 Haiku boards.
  - **Luna:** 19 turns, none failed or retried; 2 boards reached their target (in 1 and 2 turns, small targets), 2 stopped at 8 turns. First turns 6,410 completion tokens on average, later turns 1,528. $0.027 at the registered prices ($0.016 as OpenRouter reported it, since OpenAI bills cached input at a discount). 7.7 minutes.
  - **Haiku:** 32 turns, none failed; all 4 boards stopped at 8 turns at 47% of their targets. First turns 3,344 tokens, later turns 1,074. $0.068, 1.0 minute.
  - **Reasoning carried:** returned on every turn of both models (Luna encrypted, sometimes with a summary; Haiku signed text), and the next turn's prompt grew by the previous turn's full completion, reasoning included.
  - **Answers:** on 7 of the 8 boards the answer never changed across turns.
- **Smoke test 2, a stronger wording** (`runs/a46/smoke2_*`; "Now solve the task again from the beginning, as thoroughly as you did the first time, as if you had not seen your earlier answers..."): later turns 1,560 tokens on Luna and 977 on Haiku, no longer than under the registered wording. One Luna board went from wrong to right at turn 4. **The registered wording is kept**; the alternative stays in the code (`--continue-text resolve`) for the record only.
- **No change to the design after the smoke tests** other than recording the cap's consequence above.

## Price (projected per board from A41's first-turn tokens and the smoke tests' later turns, at the registered prices)

| | Boards | Mean turns | Share of target written | Expected | Ceiling |
| --- | --- | --- | --- | --- | --- |
| Luna, "xhigh", flex | 832 | 7.3 | 56% | $10.1 (less as billed, with cached input) | $20 |
| Haiku, "high", list price | 468 | 8.0 | 36% | $13.8 | $28 |
| **Total** | 1,300 | | | **about $24** | $48 |

The ceilings add up to $48, under Kevin's $60. Launch: `python scripts/a46/run_and_watch.py --run luna --detach` and `--run haiku --detach` (Luna at concurrency 96, Haiku at 48).

## Results (appended 2026-10-29, 15:48 Chile time, after both runs; analysis as registered; nothing above was changed)

### The runs

- **Luna:** 832 boards, 6,084 calls (6,081 answered turns), 3 failed after retry (0.05%; empty replies with `finish_reason` "error"), 38 retried. 114 conversations reached their target, 715 stopped at 8 turns, 3 ended on a failed turn (one board had no answered turn and counts as wrong). Reasoning was returned and carried on every turn. $12.13 at the registered prices; $6.92 as OpenRouter billed it (cached input is discounted). 101 minutes.
- **Haiku:** 468 boards, 3,744 calls, none failed or retried; every conversation stopped at 8 turns, none reached its target. Reasoning was returned on 99.6% of turns, and carried on every turn of 97.9% of conversations. $14.82. 17 minutes.
- **Total:** $26.95 at the registered prices ($21.75 as billed), against an expected $24 and ceilings of $48. No stop rule fired. Data: `docs/a46_data/analysis.json`; rows, turns and calls in `runs/a46/luna` and `runs/a46/haiku`.

### Primary: A43's deep board minus the one-context judge's final answer

| | Boards (tasks) | Deep board | One context, final | Difference [95% interval] | Tasks + / − | Reading |
| --- | --- | --- | --- | --- | --- | --- |
| Luna, natural | 640 (64) | 75.0% | 73.6% | +1.4 [−3.0, +5.8] | 23 / 19 | not distinguished |
| Luna, planted | 192 (64) | 75.0% | 80.7% | −5.7 [−13.5, +1.6] | 13 / 18 | not distinguished |
| Haiku, natural | 468 (39) | 70.5% | 64.3% | +6.2 [−1.9, +14.7] | 18 / 11 | not distinguished |

**By the registered reading ("not distinguished or behind on both models"): we stop claiming that the group beats depth.** One judge continuing its own chain of thought was not distinguished from five independent deep judges on either model, and it wrote about half (Luna) and a third (Haiku) of their tokens.

### Secondary

| | Luna, natural | Luna, planted | Haiku, natural |
| --- | --- | --- | --- |
| Turn 1 (a fresh long judge) | 62.8% | 67.7% | 62.6% |
| Final minus turn 1 | **+10.8 [+7.0, +14.5]** | **+13.0 [+8.3, +18.2]** | +1.7 [−4.1, +6.4] |
| Final minus A41's long judge | +8.0 [+3.8, +12.0] | +15.1 [+6.8, +24.0] | +6.2 [−0.9, +13.5] |
| Plurality over the turns | 70.8% | 76.6% | 64.3% |
| Deep board minus plurality over the turns | +4.2 [+0.5, +8.3] | −1.6 [−8.3, +5.2] | +6.2 [−1.9, +14.7] |
| Completion tokens per board: one context / deep board | 23,926 / 43,720 (55%) | 23,543 / 40,091 (59%) | 22,435 / 66,059 (34%) |
| Prompt tokens per board: one context / deep board | 174,036 / 39,324 | 166,687 / 37,673 | 204,591 / 45,830 |
| Reached the target | 12.3% | 18.2% | 0% |
| Distinct answers across turns | 1.23 | 1.21 | 1.16 |
| Boards whose answer changed | 147 (23%) | 43 (22%) | 75 (16%) |
| Changes wrong to right / right to wrong | 104 / 35 | 32 / 7 | 34 / 26 |

**By the number of correct posted answers** (deep board / one context, final):

| Correct posted | Luna natural | Haiku natural |
| --- | --- | --- |
| 0 | 58.1% / 62.4% (234 boards) | 48.8% / 50.6% (164) |
| 1 | 75.5% / 67.6% (188) | 80.0% / 61.5% (135) |
| 2 | 91.3% / 89.7% (126) | 82.8% / 78.5% (93) |
| 3 or more | 94.6% / 92.4% (92) | 85.5% / 81.6% (76) |

### The predictions

1. **The deep board beats the one-context judge on both models: not supported.** Not distinguished on all three sets; on Luna's planted boards the point estimate favours the one-context judge.
2. **The final answer not distinguished from turn 1 on either model: not supported for Luna, supported for Haiku.** Continuing added 11 to 13 points on Luna, with wrong-to-right changes outnumbering right-to-wrong three to one; on Haiku it added 1.7, not distinguished.
3. **Answers change on under 15% of boards, wrong to right more often: partly supported.** They changed on 16% to 23% of boards; wrong to right did outnumber right to wrong on every set.
4. **The conversations write about half the deep board's tokens on Luna and a third on Haiku: supported** (55% to 59%, and 34%).

### What this means

- **Alejandro's challenge, in its strongest form, holds on these boards.** One agent that keeps reconsidering, carrying its full reasoning forward, matched five independent deep judges on Luna and was not distinguished from them on Haiku, while writing fewer output tokens. A43's group advantage over the long judge was a comparison with a single call, and a single call is not the most one agent can do.
- **The group still owns one case.** Where exactly one posted answer is right, the deep board recognizes it more often (Luna +7.9 points, Haiku +18.5, descriptive). Where no posted answer is right, the continuing judge does as well or better (Luna 62.4% against 58.1%). Independent judges are better at recognizing a lone right answer; a continuing judge is at least as good at finding one nobody posted.
- **The models differ.** Luna's continued turns are short (about 1,500 tokens) but productive: most of the gain over turn 1 comes from changing wrong answers to right ones. Haiku's continued turns rarely change anything, and its remaining gap to the deep board (+6.2) is the largest of the three, though not distinguished.
- **Caveats.** Turn 1 is a fresh draw, not A41's call, and it differs from A41's long judge by −2.8 (Luna natural) to +4.5 points (Haiku): single deep calls are noisy at this sample size. The comparison is not at equal tokens: the one-context judge wrote fewer output tokens but read four to five times more input, since each turn re-reads the conversation. It is one task family (ARC-AGI), and only two models.

## Post hoc: the distribution of success across tasks (registered 2026-10-29, after an unregistered descriptive look)

Kevin asked whether the group and the one continuing judge differ in how their success is distributed across tasks, not only on average. That analysis is post hoc, registered separately before any interval was computed: `docs/exploratory_a46_distribution_posthoc_2026-10-29.md`. Nothing above is changed by it.

## Post hoc: time and cost (not registered)

The group's shorter critical path (judges side by side, against turns one after another), as output tokens, and the price per board: `docs/exploratory_a46_time_cost_posthoc_2026-10-29.md`. Not registered; nothing above is changed by it.

# A41: one judge thinking longer against the board's five judges (registered 2026-10-26, before any full-run call)

Exploratory. Kevin's go, 2026-10-26: "Go, run the smoke test and then the full run", on the design and price given to him (about $15 to $20, a stop at $45, a smoke test first). It changes no earlier result. It builds on A40 (pull request 40) and uses A40's boards.

## Why

A40 found that five reviewers in sequence and five independent judges do about equally well, and both beat one judge by 7 to 19 points. A critic can say the board's gain is only more thinking: five calls think five times as much as one. If one judge allowed to think as long as the five together does as well, the board is a way of buying thinking. If the board still wins, five separate lines of thought beat one long one, which is a first piece of evidence that the organization adds something beyond compute.

Our "same budget" has always meant the same number of calls. This test matches the amount of thinking instead, as far as the models allow.

## Design (`scripts/a41/long_judge.py`)

- **Boards:** A40's own boards, redrawn by A40's code and checked against A40's `boards.json` before any call (the run refuses to start otherwise):
  - Luna: 640 natural boards (64 tasks) and 192 planted boards;
  - Haiku: 468 natural boards (39 tasks).
- **The long judge:** one call per board, with judge 1's prompt and view, byte for byte (the unit test checks it against `plain_board`), a seed of its own (`a41long`), and 65,536 output tokens (A40: 32,768).
- **Settings** (each its own run, on every board):

  | Model | Setting | Request |
  | --- | --- | --- |
  | Luna | `high` | reasoning effort "high" |
  | Luna | `xhigh` | reasoning effort "xhigh" (accepted, smoke test) |
  | Haiku | `high` | reasoning effort "high" |
  | Haiku | `matched` | an explicit thinking budget of 38,500 tokens, the mean output of A40's five Haiku judges on a board (38,547) |

- **Read from A40's rows, not rerun:** the board, judge 1 at medium effort, the chain and its plurality.
- **Transport as A40:** Luna on OpenAI's flex tier through OpenRouter (half price, synchronous); Haiku through the Batch API pinned to Anthropic (half price, one wave), with stragglers of up to 50 sent synchronously.

## Registered analysis (`scripts/a41/analyze_a41.py`; task-clustered bootstrap, 10,000 resamples of tasks, seed 20261026, A40's code)

Per model, on the natural boards:
- **The matched setting** is the setting whose mean output tokens per call come closest to the five board judges' mean output per board together. It is fixed by this rule after the run, before any accuracy is read.
- **Primary:** board accuracy minus the long judge's at the matched setting, on the same boards.
  - The board beats the long judge if the 95% interval lies above 0.
  - The long judge beats the board if it lies below 0.
  - Otherwise they are not distinguished.
  - The ratio of the long judge's thinking to the board's is reported with it. Where the long judge thinks much less than the board, the contrast is the board against the longest single judge the model will give, and is read that way.
- **Secondary:** the same contrast at the other setting; the long judge minus judge 1 at medium effort (what more thinking buys one call); the chain and the chain's plurality against the long judge; output tokens per call at each setting; outcomes by benchmark and by the number of correct posted answers; failed and length-out calls.
- **Luna's planted boards:** the same quantities.

## Predictions (written before any full-run call)

1. **The model will not think five times longer on request.** On Luna the smoke test already shows it (below): "high" is close to medium and "xhigh" under twice medium. Haiku's explicit budget is an upper limit, not a target; we expect it to use well under 38,500 tokens.
2. **The board beats the long judge** on both models' natural boards (primary interval above 0). Our reason: the board's gain on these boards comes mostly from recovering a correct answer held by a minority, which needs several independent readings rather than one longer one.
3. **More thinking helps one judge a little:** the long judge beats judge 1 at medium effort by a few points at the longer setting, less than the board's gain over judge 1 (12 points on Luna, 9 on Haiku).

If the long judge matches or beats the board at a setting where it thinks about as much as the board, the board's advantage over one call is a way of buying thinking, and we will say so.

## Smoke tests (2026-10-26, before the full runs; answers not part of the analysis)

All on the first three natural boards of each model's list (Luna: task 103eff5b; Haiku: task 00dbd492; both ARC-AGI-1), through the same code:
- **Luna `high`:** 3 calls, no failures; 4,066 output tokens a call on average (A40's judges on these boards: 3,814 at medium; the five together 17,880 a board). $0.0042, 0.7 minutes.
- **Luna `xhigh`:** 3 calls, no failures; accepted by the API; 6,831 output tokens a call on average (at most 9,308). $0.0063, 1.4 minutes.
- **Haiku `high` and `matched`** (appended at 23:25 EDT, after the Luna full runs had started and before any Haiku full-run call):
  - Both batches came back complete: 3 calls each, no failures or length-outs, in 6 and 4 minutes.
  - **`high`:** 5,113 output tokens a call on average (at most 6,392). A40's judge 1 on these boards wrote 4,433 at medium effort, and the five judges together 19,667 a board. $0.0051.
  - **`matched`:** 3,246 output tokens a call (at most 3,711). That is less than judge 1 at medium: the 38,500-token budget is a limit the model does not approach. $0.0037.
  - So on both models, prediction 1 already looks right on these few boards. Nothing in the design changes. The Haiku contrasts will compare the board with a single judge that thinks about as much as one ordinary judge, and will be read that way.

## Price (from A40's token counts on these boards and the smoke tests)

- **Luna:** 1,664 calls. At the smoke tests' output and the flex price, about $5 for both settings. The worst case, every call writing its full 65,536 tokens, is $28.
- **Haiku:** 936 calls. About $7 to $10 at the batch price if the calls think about as much as the board; the worst case is $16.
- **Total:** about $15, with a worst case of $44.

## Stop rules

- Each run stops if its own spending passes its ceiling: $14 for each Luna setting, $8.50 for each Haiku setting ($45 in all). Luna's spending is read from its call log at the flex price, Haiku's from its batch ledger.
- Every run also stops if the account balance falls below $60.
- A setting with more than 10% of calls failed after retry is reported as not interpretable.
- **Watchers:** `scripts/a41/run_and_watch.py --run luna_high|luna_xhigh|haiku_high|haiku_matched --detach`, logging to `runs/a41/watch_<run>.log`.

## Results (appended 2026-10-26, after all four runs; analysis as registered)

### The runs

- **Calls:** 832 for each Luna setting and 468 for each Haiku setting. None failed, none was retried, and none hit the length limit.
- **Cost:** Luna $1.86 (`high`) and $2.20 (`xhigh`) at the flex price; Haiku $1.77 (`high`) and $1.12 (`matched`) by the batch ledgers. **Total $6.95.** No stop rule fired.
- **Data:** `docs/a41_data/` (rows, summaries, Haiku's batch ledgers, `analysis.json`).

### How much each setting actually thought (mean output tokens a call)

| | Judge 1, medium (A40) | `high` | `xhigh` / `matched` | Five board judges together |
| --- | --- | --- | --- | --- |
| Luna, natural | 4,378 | 7,350 | 8,930 (`xhigh`) | 21,765 |
| Haiku, natural | 7,776 | 13,254 | 7,761 (`matched`) | 38,547 |

The matched settings, by the registered rule: Luna `xhigh` (41% of the board's thinking) and Haiku `high` (34%). Haiku's explicit 38,500-token budget left it thinking exactly as at medium.

### Primary: board minus the long judge at the matched setting

| | Boards (tasks) | Board | Long judge | Board minus long judge [95%] | Reading |
| --- | --- | --- | --- | --- | --- |
| Luna, natural (`xhigh`) | 640 (64) | 54.2% | 65.6% | −11.4 [−17.0, −5.9] | **the long judge beats the board** |
| Haiku, natural (`high`) | 468 (39) | 50.4% | 58.1% | −7.7 [−13.5, −1.9] | **the long judge beats the board** |
| Luna, planted (`xhigh`) | 192 (64) | 56.8% | 65.6% | −8.9 [−17.2, −1.0] | **the long judge beats the board** |

### Secondary

| | Luna `high` | Luna `xhigh` | Haiku `high` | Haiku `matched` |
| --- | --- | --- | --- | --- |
| Long judge | 54.2% | 65.6% | 58.1% | 44.0% |
| Board minus long judge | 0.0 [−4.7, +4.7] | −11.4 [−17.0, −5.9] | −7.7 [−13.5, −1.9] | +6.4 [+1.3, +11.5] |
| Long judge minus judge 1 (medium) | +12.0 [+7.2, +16.9] | +23.4 [+18.0, +29.1] | +16.7 [+10.7, +22.4] | +2.6 [−2.6, +7.5] |
| Chain's plurality (A40) minus long judge | +2.5 [−2.5, +7.5] | −8.9 [−15.3, −2.8] | −4.9 [−10.7, +0.9] | +9.2 [+3.4, +15.0] |

- **Luna's planted boards:** the long judge got 59.9% at `high` and 65.6% at `xhigh`, against the board's 56.8%. Long judge minus judge 1: +21.9 at `high`, +27.6 at `xhigh`.
- **Cost per board:** the matched long judge cost about a third of the board's five judges (Luna $0.0026 against about $0.0075; Haiku $0.0038 against about $0.012).

### The predictions

1. **The model will not think five times longer on request: supported.** Luna's highest setting wrote about twice a medium judge's output and Haiku's `high` about 1.7 times. Haiku's explicit budget changed nothing.
2. **The board beats the long judge: not supported, and reversed.** At the matched setting the long judge beat the board on every set (by 8 to 11 points), while thinking a third to two-fifths as much as the board's five judges.
3. **More thinking helps one judge a little: not supported in that form.** It helped a lot: +23 points on Luna and +17 on Haiku, more than the board's own gain over judge 1 (12 and 9).

### What this means

- **The judging layer.** One judge allowed to think harder beat five judges at medium effort, and cost about a third as much. For these models and boards, several judges do not beat one judge who thinks longer. This is the concentration form of the sequence-of-calls hypothesis (H1 in the note), in its strongest version: the concentrated call won with less thinking than the group.
- **What is untouched.** The long judge still reads the five posted answers, so the split between proposing and judging is still there. The board's advantage over voting is a comparison at the same number of calls at medium effort, and it stands as that. It should not be described as the best use of the same compute.
- **What it depends on.** The gain came from the model actually thinking longer. Haiku's explicit budget did not make it think longer, and that setting did no better than a medium judge, so the board beat it (+6.4).
- **Open question.** Whether several judges add anything on top of depth: a board of five `xhigh` judges against one `xhigh` judge would answer it.

# A16: second-model screen (registered 2026-09-30, before any screen call)

Exploratory. Condition `a16_screen_v1`. Kevin's go: 2026-09-30 ("We're going to do the second model screen"). This screen chooses which open model carries a replication of the Luna 6 results. It tests no claim of the paper.

## Why

Every result so far uses one model, GPT-6 Luna. A reviewer's first question is whether the reward curve and evolution toward reward hold for another model. Two open models, each on its maker's or a full-precision (bf16) endpoint, are screened before a replication is priced: Gemma 4 31B and Qwen 3.8 Flash.

## Design

- **Models and pinned providers** (OpenRouter, `allow_fallbacks` false; list prices checked 2026-09-30):
  - `google/gemma-4-31b-it` on Crusoe (bf16), $0.14 / $0.40 per million tokens in / out.
  - `qwen/qwen3.8-flash` on Alibaba (its maker's endpoint), $0.15 / $0.47.
- **Tasks:** 40 ARC-AGI-1 tasks, fixed by `scripts/a16/make_screen_pool.py` before any call: the 12 HILL and 12 NO-REWARD tasks of the Luna 6 evolution cells, plus 16 of the other 75 ARC-AGI-1 curve tasks spread over Luna 6's solo rate. Output `scripts/a16/screen_pool.json`, which also stores Luna 6's solo rate on each task (curve pools, 30 attempts).
- **Calls:** 4 solo attempts per task in the proposer format (grid, reasons, confidence), medium reasoning effort, `max_tokens` 32,768, seed 116001 (Gemma) and 116002 (Qwen). 160 calls per model. Script `scripts/a10/solo_calibrate.py --skip-arc2`.
- **Sampling temperature 1.0, top_p 1.0** for both. Every earlier run sent temperature 0, which OpenAI's reasoning models ignore: they sample at a fixed temperature. Open models honor it, and greedy decoding would make a group's independent answers near-copies, which voting and the board both depend on. Temperature 1 samples each model from its own distribution, the closest match to how Luna ran. The new options `--temperature`, `--top-p`, `--skip-arc2` and `--rate-limit-retries` default to the old behavior (unit test added; suite 539 passed, 1 skipped).
- **Rate limits.** In a smoke test (2 tasks, 2 attempts per model, 2026-09-30 08:50), Crusoe refused 2 of 4 Gemma calls with HTTP 429 at 4 calls in flight. A 429 is the provider declining to serve, not a model miss, so `--rate-limit-retries 4` waits 15, 30, 60 and 120 seconds and retries, counting every event. Concurrency: 8 (Gemma), 24 (Qwen). The smoke test also showed Qwen spending its whole 32,768-token budget on one easy task (a length-out, 12 minutes). Length-outs count as misses and are billed.

## What is measured and the choice rule (fixed now)

Analysis: `scripts/a16/analyze_screen.py`, fake-tested on fake runs of both models before launch.
- Per model: failed calls after retry, length-outs, rate-limit events, tokens, seconds and cost per call; solo rate overall and by cell; in-between tasks (solved in 1 to 3 of 4 attempts), where a group could gain; answer diversity (distinct answers per task); rank correlation with Luna 6's solo rate on the same tasks; a rough projected cost of the 10- and 25-agent replication.
- **Usable** for a replication: failed-after-retry plus length-outs at most 10% of calls, and at least 8 of the 40 tasks in-between.
- **Choice:** among usable models, the one with more in-between tasks; if the two are within 2 tasks of each other, the cheaper rough projection. If neither is usable, the next step is Kevin's.
- A replication is model-relative: it re-maps the chosen model's own reward curve on the 158 tasks and picks its own cells by the A10 rule. It needs its own registration, price and Kevin's go.

## Cost and stop rule

Expected about $2 to $6 in all (smoke test: about 1.5 to 2.3 thousand prompt tokens and 4 to 22 thousand completion tokens per call). Stop both runs if this key's spend since launch passes $25 or the account balance falls below $60.

## Amendment 1: two Gemini models (registered 2026-09-30, before any Gemini screen call)

Kevin's decision after the cost and speed projection (`scripts/a16/project_replication.py`, from the open-model screen while it ran): open models are too slow at the rate Crusoe accepts calls (Gemma), or too costly with too many unanswered calls (Qwen). He asked for a fast, research-reputable model from another lab ("run all this on the Gemini's as you recommend"). The open-model runs continue and are reported for the record.

- **Models:** `google/gemini-3.8-flash` ($0.75 / $3.75 per million tokens) and `google/gemini-3.1-flash-lite` ($0.25 / $1.50), both pinned to Google AI Studio's standard tier (`{"order":["google-ai-studio"],"allow_fallbacks":false}`). A one-line test call to each billed exactly the standard price.
- **Unchanged:** the 40 tasks, 4 attempts, proposer format, medium effort, `max_tokens` 32,768, temperature 1.0 (also Google's advice for Gemini 3 models), `--rate-limit-retries 4`, the analysis and the usability rule.
- **Seeds and concurrency:** 116003 (Gemini 3.8 Flash) and 116004 (Flash-Lite); 64 calls in flight each, which also tests throughput.
- **Smoke test** (2 tasks, 2 attempts per model): the answer format parses; 177 to 1,555 completion tokens and 1 to 5 seconds per call. Gemini 3.8 Flash gave the same answer, with the same token count, on both attempts of each task. A direct test (a random-number prompt, 5 calls per model) shows both models vary with the seed at temperature 1, so this reflects its answers on those tasks, not the settings. The screen's diversity measure reports it; low diversity limits what voting and the board can gain.
- **Choice between the two Gemini models:** the registered rule (usable; most in-between tasks; within 2 of each other, the cheaper rough projection). The rough projections for the 10- and 25-agent replication at Luna 6's token use are $7,527 (Gemini 3.8 Flash) and $2,890 (Flash-Lite), scaled by each model's measured output tokens. `project_replication.py` gives the stage-by-stage projection and the time at Luna's concurrency.
- **Stop rules:** the open-model runs keep their rule ($25 of this key's spend since the 09:06 baseline). All A16 runs stop if that spend passes $50 or the account balance falls below $60.

## Results, part 1: the two Gemini models (added 2026-09-30 09:58; nothing above was changed)

Both runs finished within about 2.5 minutes of launch (09:52): 160 calls each, no failed calls, no length-outs, and no rate-limit refusals at 64 calls in flight. Cost at list price: $2.95 (Gemini 3.8 Flash) and $0.45 (Flash-Lite). Outputs: `docs/a16_data/` (summaries, per-task results, `analysis_gemini.json`, `projection_gemini.json`).

| | Gemini 3.8 Flash | Gemini 3.1 Flash-Lite | GPT-6 Luna, same tasks |
| --- | --- | --- | --- |
| Solo rate, 40 tasks | .700 | .044 | .317 |
| HILL-12 / NO-REWARD-12 / spread-16 | .729 / .729 / .656 | .000 / .000 / .109 | .167 / .236 / .490 |
| Tasks never / always / in-between | 8 / 21 / 11 | 36 / 0 / 4 | |
| Distinct answers per task (of 4) | 1.4; all 4 identical on 28 tasks | 3.4 | |
| Output tokens per call | 4,130 | 1,225 | 4,488 |
| Median seconds per call | 12.8 | 4.8 | about 46 (mean) |
| Usable (registered rule) | **yes** | no (4 in-between) | |

**Choice under the registered rule: Gemini 3.8 Flash** (the only usable Gemini model).

Descriptive:
- Gemini 3.8 Flash's answers barely vary at temperature 1. On 21 tasks all four attempts are the same correct answer, and on 7 tasks all four are the same wrong answer. Groups gain from variety, so its reward curve on ARC-AGI-1 may be small; where it has one is an open question for its own curve (ARC-AGI-2 included).
- 151 of its 160 answers report high confidence.
- Its solo rate does not track Luna's across these tasks (Spearman +0.10); Luna's hard cells are mostly easy for it.

**Projection** (`project_replication.py`: Luna's recorded stages scaled by Gemini 3.8 Flash's measured ratios on the same 40 tasks: input 0.98, output 0.92, time 0.36; time is compute time at Luna's concurrency, stages in sequence):
- 10 agents: $2,213, about 4 hours;
- 10 and 25 agents: $7,043, about 8 hours;
- 10, 25 and 50 agents: $19,742, about 17 hours.
- Google's flex tier lists the same model at half price, with lower priority.

## Results, part 2: the two open models, and the choice across all four (added 2026-09-30 10:45; nothing above was changed)

Both open-model runs finished at 10:39 (Gemma in 91 minutes at 8 calls in flight, Qwen in 93 at 24). Cost at list price: $0.68 (Gemma) and $3.37 (Qwen). All four runs together cost $7.47 by this key's usage since the 09:06 baseline. Outputs: `docs/a16_data/` (summaries, per-task results, `analysis_all.json` for all four models, `projection_open.json`).

| | Gemma 4 31B | Qwen 3.8 Flash | Gemini 3.8 Flash | GPT-6 Luna, same tasks |
| --- | --- | --- | --- | --- |
| Solo rate, 40 tasks | .369 | .325 | .700 | .317 |
| HILL-12 / NO-REWARD-12 / spread-16 | .250 / .313 / .500 | .354 / .292 / .328 | .729 / .729 / .656 | .167 / .236 / .490 |
| Tasks never / always / in-between | 20 / 8 / 12 | 18 / 4 / 18 | 8 / 21 / 11 | |
| Rank correlation with Luna's solo rate | +0.68 | +0.54 | +0.10 | |
| Distinct answers per task (of 4); all 4 identical | 2.4; 8 tasks | 1.1; 4 tasks | 1.4; 28 tasks | |
| Failed after retry; length-outs | 0; 0 | 76; 167 | 0; 0 | |
| Output tokens per answer (billed, per slot) | 9,173 | 44,402 | 4,130 | 4,488 |
| Median seconds per call | 238 | 873 | 12.8 | about 46 (mean) |
| Rate-limit refusals (retried) | 179 | 0 | 0 | |
| Usable (registered rule) | **yes** | no | **yes** | |

**Choice across all four models under the registered rule: Gemma 4 31B.** Two models are usable, Gemma (12 in-between tasks) and Gemini 3.8 Flash (11). They are within 2 of each other, so the cheaper rough projection decides: $1,161 against $5,540 for the 10- and 25-agent replication. (Amendment 1 applied the rule to the Gemini pair alone, which chose Gemini 3.8 Flash; that choice stands as reported in part 1.) Qwen 3.8 Flash is not usable: its failed calls plus length-outs exceed the 10% limit many times over; half of its answers never arrived within the 32,768-token cap.

Descriptive:
- Gemma's difficulty tracks Luna's: the tasks that are hard for Luna are hard for Gemma (rank correlation +0.68), and its solo rate on Luna's two evolution cells (.28) is close to Luna's (.20). Gemini 3.8 Flash finds most of those tasks easy (+0.10).
- Gemma's answers vary across attempts (2.4 distinct of 4), much like the regime in which Luna's groups gained. Gemini's mostly do not.
- Through the API, Crusoe refused Gemma's calls 179 times at 8 in flight, each retried after a wait. That throughput is the obstacle, not the model.

**Projection for Gemma 4 31B** (`project_replication.py`, final ratios on all 40 tasks: input 0.99, output 2.04, time 5.81 of Luna's): $500, $1,580 and $4,374 through the API for 10, 25-and-10, and all three sizes, and 67, 127 and 277 hours of compute at Luna's concurrency. On a local server there is no API cost. The replication needs about 1.0, 3.1 and 8.1 billion output tokens for the three packages, so the time depends on the server's throughput, which the local screen (`docs/a16_local_server.md`) will measure.

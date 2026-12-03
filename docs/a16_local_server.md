# Running the second-model screen on a local server (for Cerberos)

The A16 screen (`docs/exploratory_a16_second_model_screen_2026-09-30.md`) measured four models through APIs. Gemma 4 31B looks like the right second model, but through an API its provider accepted only a few calls at a time, so a replication would take months. This note is for running the same screen, and then the replication, on a local OpenAI-compatible server. The checks below implement the settings review in [PR #15](https://github.com/alejob/evo-blackboard/pull/15).

## Three required settings

Use **temperature 1.0 on every Gemma run**, including blind proposals,
deliberations, reward curves and evolution. Historical scripts default to 0.0;
open models obey that setting, which can collapse answer diversity and obscure
communication effects. Each local entry point now rejects temperature zero
before loading environment files, datasets or creating outputs. The explicit
`--allow-temperature-zero` escape is for separately identified legacy conditions;
it cannot override the Gemma replication's requirement of exactly 1.0.

Use **thinking on**, explicitly sent as
`{"chat_template_kwargs":{"enable_thinking":true}}`. The Gemma profile refuses
missing or false thinking settings, and rejects request overrides of decoding,
model, prompt, output schema or chat template fields.

Use **vLLM with the prepared official BF16 weights**. Full precision or an
explicitly registered 8-bit condition satisfies the precision requested in
PR #15; this deployment uses BF16. Ollama's default 4-bit model is a different
condition. `--local-serving-manifest` binds the model and endpoint to the frozen
vLLM plan, checks explicit BF16 dtype and Gemma's reasoning parser, rejects
quantization overrides, and verifies the checksum, revision, path and BF16-only
dtype counts in `weights_receipt.json`. This is an offline configuration check;
the launcher must still verify the actual files/dependencies and serve that plan.
Historical OpenRouter defaults remain unchanged.

## Three settings that decide whether the replication can show anything

1. **Temperature 1.0 on every run: the screen, the curves and the evolution.** Our scripts default to temperature 0, the value every GPT-6 Luna run sent. Luna ignores it, because OpenAI's reasoning models sample at a fixed temperature. Gemma obeys it: at 0 it decodes greedily, so the agents in a group give nearly the same answer, and neither voting nor the board has anything to aggregate. A run at 0 would produce a false "communication does not help". Since this commit, the screen, curve and evolution scripts refuse an `--endpoint` run at temperature 0 unless `--allow-temperature-zero` is passed. Runs already started at temperature 0 should be stopped and restarted at 1.0.
2. **Thinking on.** Through OpenRouter (Crusoe), Gemma wrote about 9,200 output tokens per answer, most of it reasoning. A model with thinking off answers in a few hundred tokens and is a different condition.
3. **Full precision (bf16), or 8-bit, served by vLLM or SGLang.** The API screen used bf16 weights. Ollama's default Gemma build is 4-bit, which is a different model condition and far slower for batched work.

**How to confirm all three:** run the 40-task screen below first. With these settings it should come close to the API screen (`docs/a16_data/screen_gemma_*`):

| Measure | API screen (Crusoe, bf16) | Expect locally, roughly |
| --- | --- | --- |
| Solo rate, 40 tasks | .369 | .25 to .50 (sampling differs) |
| Output tokens per answer | 9,173 | within about 20% |
| Distinct answers per task, of 4 | 2.4 | 2.0 to 2.8; near 1.0 suggests temperature 0 |
| All four answers identical | 8 of 40 tasks | well under half the tasks |
| Answers that ran out of tokens | 0 | about 0 |

## Serving

- Model: Gemma 4 31B instruction-tuned (`google/gemma-4-31b-it`), bf16 weights. The API screen used a bf16 endpoint (Crusoe).
- Use a batch server such as vLLM or SGLang, one replica per GPU. Ollama serves a few requests at a time, which is too slow for this workload.
- Cerberos allows one GPU per Slurm job, so run one server per GPU (eight servers on eight ports) and point each run at one of them with `--endpoint`, or put a small round-robin proxy in front of them. For example, the 16 evolution runs of one group size go two per server, and the three curve task lists go on three servers.
- Thinking must be on, to match the API screen: through OpenRouter, Gemma used about 9,700 output tokens per answer on the evolution tasks. If the chat template needs a switch, pass it with `--extra-body-json`, for example `'{"chat_template_kwargs": {"enable_thinking": true}}'`.
- Our client sends `"reasoning": {"effort": "medium"}`, an OpenRouter field. If the server rejects it, add `"reasoning": null` to `--extra-body-json` to remove it.
- Context: the audited Cerberos screen reaches 12,489 prompt tokens and caps answers at 32,768. Its server context is 49,152; count curve/evolution prompts before launch as groups grow.

## The screen (about an hour)

```
export LOCAL_KEY=unused   # any value; the server ignores it unless it was started with an API key
python scripts/a10/solo_calibrate.py --mode live --model google/gemma-4-31b-it \
  --endpoint http://127.0.0.1:18010/v1/chat/completions --api-key-env LOCAL_KEY \
  --local-serving-manifest /home/tperezacle/a16_vllm_gemma4_bf16_unlimited/manifest.json \
  --extra-body-json '{"reasoning":null,"chat_template_kwargs":{"enable_thinking":true},"stream":false}' \
  --temperature 1.0 --pool scripts/a16/screen_pool.json --skip-arc2 --attempts 4 --seed 116001 \
  --concurrency 64 --price-in 0 --price-out 0 --out runs/a16/screen_gemma_local
python scripts/a16/analyze_screen.py --runs local=runs/a16/screen_gemma_local
```

`--model` must be the name the server uses for the model. The settings match the API screen (same tasks, attempts, seed, temperature, effort and token cap).

**Please report back:** `summary.json`, `per_task.json`, the log (it prints elapsed minutes), and the setup (GPUs, server and version, precision, maximum concurrent sequences). We will compare with the API run: solo rate, output tokens per answer, answer diversity and time per answer.

The completed durable Cerberos screen already checked these settings; it does
not need restarting. All 160 saved payloads have temperature 1.0 and thinking
on, the weight receipt records 1,188 BF16 tensors, and the audited raw responses
include 1,332,450 reasoning tokens. No owned experiment was active at review.

| Measure | PR #15 expectation | Cerberos BF16 screen |
| --- | --- | --- |
| Solo accuracy | API 36.9%; local 25–50% | 55/160 = 34.375% |
| Mean output tokens, including reasoning | 9,173 ±20% | 9,312.625 |
| Distinct answers out of four | 2.0–2.8 | 2.8 |
| Tasks with all four answers identical | Well under half of 40 | 6/40 |
| Length-outs | 0 | 0 |

The screen took 45m19s with no failures. Local lightweight results are in
`runs/a16/cerberos/screen_gemma_bf16_unlimited_v2_20261001/final/`; full traces
and checkpoints remain at
`/home/tperezacle/a16_vllm_gemma4_bf16_unlimited/runs/a16_screen_bf16_unlimited_v2`.

## The replication

Each step is registered before launch, as for Luna, so please send the screen's results first and we will write the curve's registration together. The steps and commands look like this (seeds and output names to be fixed in the registration):

1. **Reward curve at 10 agents**, the same 158 tasks and arms as Luna's curves, three pools per task:
   ```
   python scripts/a12/curve_n.py --mode live --agents 10 --reps 3 --seed <seed> --split scripts/a10/curve_arc1.json \
     --model <served model name> --endpoint http://localhost:8000/v1/chat/completions --api-key-env LOCAL_KEY \
     --temperature 1.0 --local-serving-manifest <frozen-manifest.json> \
     --extra-body-json '{"chat_template_kwargs":{"enable_thinking":true}}' --concurrency 64 --price-in 0 --price-out 0 --out runs/<dir>/curve10_arc1
   ```
   Repeat for `scripts/a10/curve_arc1_mid.json`, and for `scripts/a10/curve_arc2.json` with `--data-root data/arc_agi_2`.
2. **Cells:** confirmation pools on Gemma's in-between tasks, then HILL-12 and NO-REWARD-12 chosen by the rule in `scripts/a10/make_cells_and_power.py`, with Gemma's own numbers.
3. **Evolution at 10 and 25 agents:** `scripts/group_structure_evolution.py` with the A11 and A13 settings (`--initial voters --ranking current_generation`, population 12, 8 generations, seeds 105001 to 105008 on both cells; `--agents 25` for the larger size), plus `--endpoint`, `--api-key-env` and `--temperature 1.0`.
4. **Reward curve at 25 agents** (`--agents 25`), which can run on other servers alongside step 3.

The same four options (`--endpoint`, `--api-key-env`, `--extra-body-json`, `--temperature`) exist on `scripts/a12/curve_n.py` (reward curves) and `scripts/group_structure_evolution.py` (evolution). The replication therefore runs the same code as the GPT-6 Luna experiments: the model's own reward curve on the 158 tasks, its own cells by the A10 rule, then evolution at 10 and 25 agents, each registered before launch. With every option left at its default, both scripts behave exactly as before.

The same local settings and `--local-serving-manifest` exist on
`scripts/a12/curve_n.py` (reward curves) and
`scripts/group_structure_evolution.py` (evolution). They record the checked
serving manifest/receipt hashes and precision in the experiment metadata.
The replication uses the model's own reward curve on the 158 tasks and its own
cells by the A10 rule. PR #15 describes evolution at 10 and 25 agents; the user's
50-agent extension is a separate registered stage using the same worker settings.

Generate the shared settings for all three group sizes without GPU loading,
server startup, dataset execution or inference:

```bash
python scripts/a16_cerberos/replication_settings.py \
  --serving-manifest /home/tperezacle/a16_vllm_gemma4_bf16_unlimited/manifest.json \
  --out /path/to/new/replication_settings.json
```

This creates a settings profile, not an execution plan with registered splits
and seeds. Do not launch long studies from this file: their registered cells,
prompt/context counts, compute budgets and shared durable curve/generation
recovery must be prepared first. The current task authorizes implementation and
offline validation only. The completed screen's frozen deployment stays unchanged.

The updated source and common settings are staged separately on Cerberos at
`/home/tperezacle/a16_replication_settings_v1`. Its CPU-only check validated
the actual serving/weight receipts and all 540 source hashes, with zero model
loads, zero inference calls and no owned experiment running. The imported
profile checksum matches the remote audit. Review copies are at
`runs/a16/cerberos/replication_settings_preflight_20261001/`; the completed
screen deployment was not modified.

Validation: `python -m pytest -m 'not live_api and not live_ollama' -q`:
592 passed, 4 skipped, 1 live test deselected. The 69 focused tests cover the
three entry points, actual serialized request settings with a synthetic HTTP
client, serving receipts and the existing durable screen recovery.

## Cerberos recovery and three daytime GPUs (2026-10-02)

The corrected registered recovery lives at
`/home/tperezacle/a16_curve10_bf16_recovery_v2`. Its frozen context is 65536,
with BF16, thinking, temperature/top-p 1 and 32768 output tokens. It inherits
2943 known responses with original serving provenance; 171 zero-token context
rejections remain pending fresh calls. See its `recovery_ready.json` and
`docs/checkpoint_resume.md` for audit and preflight details.

The user authorized execution on three GPUs. An operational extension outside
the frozen source, `operators/v2/multi_gpu_control.py`, maintains two manual
extras plus the original base. The current daytime GPU indices are 1, 2 and 3,
selected by stable UUID; their ports are 18210, 18212 and 18213. All three remain
until the user requests removal. Other idle registered GPUs are admitted at
midnight, drained from 06:30 and retired after 07:00 once their calls persist.

`operator_resources_v2.json` is the live resource pointer; immutable commands
continue the earlier revision sequence in `operator_commands/`. The original
v1 resources, scientific source and manifest stay unchanged. To retire an extra,
use the new controller with `--root <deployment> --retire-gpu <registered-uuid>`;
this stops fresh admission, finishes admitted calls and prevents night readdition.
Use the exact new command in `current_launch.json` to resume this controller.
The earlier single-extra launcher does not apply the two-extra resource pointer.
The extension's 12 synthetic tests passed locally and in the Cerberos environment.

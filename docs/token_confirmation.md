# Auditable token-budget ARC confirmation

Status: the implementation is ready for a future evaluation. No live study has
used this protocol. The example configuration cannot run until a provider and
independent final tasks are registered. Synthetic tests establish behavior of
the software, not the reasoning performance of a model.

## Research question

`arc_token_confirmation_v1.0.0` compares strategies under **the same
prompt-plus-completion token allowance per task and replicate**. The
predeclared primary contrast is blackboard minus voting at `primary_budget`.
Other budgets show how accuracy changes with available resources; their
intervals and the additional controls are descriptive.

Historical A12 compared 25 independent calls with 13 proposals followed by
12 deliberations. Equal call counts do not imply equal context length or token
consumption. This protocol has a separate identifier, samples, and versioned
prompts. It neither changes A12's runner or results nor treats them as
confirmatory. It evaluates a previously selected architecture; it does not
perform evolution.

## Allowances, consumption, and reservations

For every arm, task, allowance, and replicate:

```text
consumption = sum(prompt_tokens + completion_tokens)
consumption <= allowance
```

OpenRouter's reasoning tokens are part of `completion_tokens`. They are
reported separately and **never added twice**. If the reasoning detail is
missing, its total is `null` even when total consumption is known. Cached
input tokens still count as prompt tokens. Prices and text estimates do not
replace provider usage.

Before starting a group, the runner reserves its maximum allowed cost: a fixed
completion cap plus a conservative prompt reservation of the serialized
request's UTF-8 byte count + 512. The reservation covers grids up to 30 x 30
and rationales up to 300 characters, including the worst Unicode escaping.
**It is not an exact provider tokenizer.** The runner saves each response
before checking its reported usage. A provider overrun or inconsistent usage
halts the study for audit, retains the response, and cannot be reported as a
valid within-budget run.

Complete groups repeat while another reservation fits. The runner never
shrinks a call's completion cap to spend the final remainder or starts a
blackboard group that cannot finish its deliberation stage. Residual allowance
can be substantial. Reports show consumption, utilization, and reservation
per episode. This conservative admission rule can affect strategies with
different context sizes differently and must be considered when interpreting
results. The runner does not generate filler tokens to force equal consumption.

The study-wide limit must cover the sum of **all** registered episode
allowances. Execution order therefore cannot starve a later arm.

## Fixed strategies

| Arm | One complete group | Answers eligible for aggregation |
| --- | --- | --- |
| `voting` | 25 independent answers | All 25 |
| `blackboard` | 13 independent proposals; 12 deliberators read those proposals | The 12 deliberator answers |
| `no_peer` | 13 proposals; 12 new answers cannot read them | The last 12; the first 13 also consume budget |
| `solo` | One answer may read its last record, if any | The last syntactically valid answer when the budget is exhausted |

The three collective arms use **plurality** among eligible answers from all
completed groups. The most frequent exact grid wins; a tie goes to its first
appearance. Plurality does not require an absolute majority. Each new group
starts without records from earlier groups. The `no_peer` control pays to
produce proposals that it does not display; it should not be described as the
strongest independent ensemble.

All calls use the same base task text, response schema, model, temperature,
top-p, reasoning effort, and per-call cap. Only record visibility differs by
arm. All calls return a grid, bounded rationale, and stated confidence. This
version executes one call at a time, and that limit is frozen. Unit and arm
order are deterministically shuffled to reduce temporal confounding.

Samples **are not shared across arms or allowances**. Keys and seeds include
condition, allowance, task, replicate, arm, group, and call position. A
provider seed cannot reproduce an unsaved response; recovery reuses the
original durable response.

Records establish format validity only until external evaluation.
Deliberators explicitly receive unverified proposals. They never see the
correct final answer, its score, or verifier feedback. A malformed or
truncated response keeps its token cost and abstains. It is not silently
replaced by a retry. Stopping never depends on correctness.

## Registration and task separation

The TOML configuration freezes the primary allowance, secondary allowances,
model and provider, seeds, replicates, limits, and analysis settings. The
example contains illustrative numbers, **not a statistical power
justification**. Choose the sample size and allowance using development data
and a target interval precision before freezing. Do not reduce either after
observing final results.

The split file declares `development`, `held_out`,
`additional_exposed`, and provenance. Identities include a test index,
for example `a1b2c3d4_00`, but exclusions cover the entire ARC task
family. Another test instance of a previously used task is not held out.
Preflight:

1. Checks disjoint families and duplicate public inputs.
2. Excludes identities found in historical JSON/JSONL under `docs/`,
   `scripts/`, `runs/`, and prior configuration split files. It
   records the inventory and file hashes. The new `token_confirmation`
   folder is excluded from that inventory.
3. Compares public content with exposed tasks whose source files are locally
   available, detecting renamed copies.
4. Calculates reservations from public demonstrations and test inputs. It
   does not read test outputs to set reservations and can use label-free
   copies.

The inventory is deliberately conservative and may exclude an ID that only
appeared in planning material. **It cannot discover undocumented exposure on
other machines.** Declare those tasks in `additional_exposed` and explain
them in `provenance`. It also cannot establish absence of model
pretraining contamination. If enough independent tasks are unavailable, the
confirmation must wait; A12 tasks cannot be renamed as held out.

`--freeze` checks that the deterministic checker can read the final
labels, then creates an immutable registration of the configuration, split,
inventory, data hashes, source code, prompts, runtime versions, and artifact
path. `--execute` requires the same identity. Changing model, allowance,
prompts, data, or code requires a new condition. ARC-AGI-1 and ARC-AGI-2 are
registered and analyzed separately.

## Analysis and claim limits

The report requires every planned task x replicate x arm x allowance
observation and rejects duplicates or missing units. Incorrect, invalid, and
truncated responses remain in the results.

The paired bootstrap resamples **task families**. Test instances and
replicates are averaged within each family first, so sibling tests and calls
are not counted as independent evidence. The report gives blackboard minus
voting accuracy with a two-sided 95% interval and describes the token
difference. With fewer than two task families, the interval is `null`.

Only the primary allowance has a predeclared confirmatory contrast.
Secondary intervals have no simultaneous adjustment. Selecting the most
favorable allowance after seeing results does not make it the primary result.
`quality_pass` requires every episode to meet the registered maximum
invalid-response fraction. A failure retains the complete result and flags a
protocol-quality problem.

An interval containing zero leaves the accuracy difference unresolved. Equal
allowances do not imply equal realized consumption, elapsed time, monetary
cost, or FLOPs. Reports distinguish these quantities. Software cannot
guarantee a positive result or statistical certainty.

## Future operation

Complete a copy of the example configuration and use persistent storage on
the execution machine for full artifacts. Also read
[checkpoint_resume.md](checkpoint_resume.md).

```bash
# Print only the plan; no data or credentials are required.
python -m evo_blackboard.experiments.token_confirmation \
  --config evo_blackboard/configs/token_confirmation/arc25_example.toml

# After preparing a real configuration and split:
python -m evo_blackboard.experiments.token_confirmation --config /path/condition.toml --preflight
python -m evo_blackboard.experiments.token_confirmation --config /path/condition.toml --freeze

# For a subsequently authorized live run:
python -m evo_blackboard.experiments.token_confirmation --config /path/condition.toml --execute
python -m evo_blackboard.experiments.token_confirmation --config /path/condition.toml --execute --resume
```

Select an explicit OpenRouter provider without fallback. The credential is
read from `.env` immediately before a new call and is never written into
artifacts. The direct OpenAI endpoint is not used.

Allocations default to 48 hours with a 30-minute safety margin and also
respect an earlier scheduler deadline. SIGUSR1, SIGTERM, and SIGINT stop new
admissions while allowing an in-flight response to be saved. Exit status 75
means the run is resumable. The runner reconstructs records and budgets from
durable responses, including a partially completed group. Each response is
saved before it is consumed.

A request lacking a durable response has uncertain outcome and cost.
Recovery stops without automatic retry. Corrupt checksums and a second writer
are also rejected. Do not remove receipts to force a rerun.

Full artifacts are `registration.json`, `checkpoints/` (requests,
raw responses, records, episodes, and allocations),
`observations.json`, `summary.json`, and `report.md`. The
Markdown report shows accuracy, consumption, utilization, the primary
contrast, and interpretation limits. The last three are lightweight
summaries. They identify or link to execution hosts, the registration host,
the scientific fingerprint, and the full artifact path. Large artifacts
stay on the execution machine. Copy only relevant summaries and logs to
`runs/<study>/<host>/` without overwriting earlier material. The runner
does not transfer them automatically.

## Auditing historical A12 usage

The original `calls.jsonl` files were not found in this checkout.
Current summaries cannot reconstruct tokens from cost. An auditor can run
**on the machine retaining each complete original study**:

```bash
python -m evo_blackboard.analysis.a12_token_audit \
  --calls /path/original/calls.jsonl \
  --rows /path/original/rows.jsonl \
  --summary /path/original/summary.json \
  --source-host HOST --source-run-path /path/original \
  --seed 2026092701 --out /path/new_summary.json
```

It checks slots, replicates, retry chains, and counts against the original
rows and summary. It attributes 25 proposals to voting and the first 13
proposals plus 12 deliberations to blackboard. Shared proposals are charged
to each hypothetical arm but only once in the physical study log. **Do not
sum attributed arm totals as an invoice.**

Historical failures recorded zero tokens even when the provider might have
billed them, so their usage is unknown. The old client could also retry
internally or estimate tokens when provider usage was missing; A12's wrapper
discarded `api_attempts` and `token_count_source`. Even counters
from successful responses are therefore **recorded counters**, not evidence
of complete provider cost. The auditor reports those subtotals separately
and leaves `total_tokens` as `null` without evidence of counter
origin and every attempt. It assumes neither that errors were free nor that
separate reasoning-token counts can be reconstructed. It does not alter
historical data or overwrite an existing audit. Recovering historical
counters describes A12; it cannot retroactively make A12 a study with matched
total-token allowances.

## Implementation validation

The 32 new tests use synthetic tasks and responses only. They cover budget
accounting, counting reasoning once, residual allowances, attribution of
historically shared proposals, unknown counter provenance, partial groups,
study recovery, uncertain requests, corruption, writer exclusion, frozen
protocol changes, signals, deadlines, task exclusion, and paired analysis.
Another 91 existing compatibility cases for reused modules also passed.

```bash
python -m pytest -q \
  evo_blackboard/tests/test_token_confirmation.py \
  evo_blackboard/tests/test_a12_token_audit.py
```

These tests verify protocol behavior and accounting. They do not measure the
reasoning performance of any model.

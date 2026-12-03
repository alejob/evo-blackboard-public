# Prospective Gemma A41 / A42-test-1 extension, 2026-10-28

Alejandro authorized both arms on seven GPUs, reducing to six at 07:00
America/Santiago on 2026-10-28 (and explicitly confirmed GPUs, not CPUs).
This local protocol, source hashes, board plan and exact context preflight
must be frozen on Cerberos before any inference. This is a new Gemma condition,
not an assertion that Luna/Haiku's high/xhigh effort settings exist on Gemma.

## Fixed sample and calls

Use the upstream A40 `natural_units('gemma',16)` directly: 37 confirmation
tasks, 16 boards per task, 592 boards, five banked proposals each, seed 140001.
Freeze the complete boards and their provenance/source hash; never substitute
the earlier 370-board custom control. No proposer calls and no A40 judge or
chain calls are authorized by this execution.

- A41 arm: 592 calls, exactly `long_prompt()` and schema from upstream A41,
  seed stable_seed('a41long', *A40.seed_parts(unit), 'thinking_65536').
- A42 test 1 arm: 592 calls, exactly upstream one-context prompt/schema,
  seed stable_seed('a42one', *A40.seed_parts(unit)). Parse the five assessments
  mechanically as upstream; record their plurality and the final answer.
- Total 1,184 new calls, dispatch order shuffled once with seed 141041.

The exact A40 Gemma baseline has not run. Therefore these arms may complete
now, but the registered board-versus-long/one-context comparisons remain
pending that matching baseline. Do not splice in the unrelated 370-board
results or invent baseline outcomes. The frozen boards can be verified against
a future exact A40 before joining results.

## New frozen serving condition

Same BF16 Gemma 4 31B revision 842da3794eaa0b77d5f08bae87a17459d91ff475,
temperature/top_p 1, native thinking enabled, strict original schema, local
vLLM only. One setting `thinking_65536`: maximum 65,536 completion tokens on
both arms. This permits longer output; it does not force additional thinking
or claim matched actual expenditure against five judges. No fake high/xhigh
or provider-specific effort flag is sent to Gemma.

Context is 90,112 tokens, a separate condition from earlier 65,536-context
studies. Local config reports native maximum 262,144; the prior engine
reported 92,562 KV tokens. Exact full-plan tokenizer preflight must preserve
all 65,536 output tokens and reject any overflow, without shortening proposals
or changing the budget. GPU startup must independently validate KV capacity;
fail rather than silently quantize, downsize output or alter context.

Each replica is single-GPU, BF16, max_num_seqs 16, batched tokens 8192,
memory utilization .90, original reasoning parser/structured output runtime.
The operational context change is shared by both arms and recorded explicitly.

## Resource reduction and bounded allocations

Seven separate scheduler-owned GPU jobs: master plus six helpers; helper slot
5 is the night-only seventh replica. Six normal jobs have a fresh maximum
48-hour allocation with a two-hour admission reserve. Night helper's Slurm
allocation ends no later than 2026-10-28 07:00 -03. It stops accepting new
requests at 05:00 -03, allowing two hours to drain, and is released at/by 07:00.
The remaining six continue until completion or their bounded allocation ends.
At most 112 client requests initially, 96 after night admission closes.

A scheduler hard stop can still interrupt an exceptionally long request;
preserve any resulting unknown intent and fail closed for audit, never silently
resample it. Neither unbounded socket waits nor a continuation instruction
removes scheduler limits. No arbitrary per-call timeout, no implicit retry,
no auto-requeue, and no interference with the unrelated workload on GPU 0.

## Scoring, checkpoints and analysis boundary

Use the existing deterministic ARC checker. Persist exact request intent,
raw response, usage and scored call with checksums/fsync/exclusive writer.
Audit the entire saved set before fresh dispatch. Known output length-outs
and empty final messages count as failed answers with real usage retained;
unknown transport outcomes stop admission and preserve all in-flight work.
Saved responses replay without a second inference. No cross-arm sample reuse.

Publish per-arm accuracy, failed/length-out counts, prompt/completion usage;
A42 additionally reports assessment plurality accuracy/readability. These
standalone arm summaries are not the missing A40 comparative test. Task-level
comparisons can be computed once the exact baseline is available and verified.
Raw bank, boards, requests and completions stay on Cerberos; only lightweight
summaries/provenance are retained locally. No emails or GitHub push are part
of this launch instruction.

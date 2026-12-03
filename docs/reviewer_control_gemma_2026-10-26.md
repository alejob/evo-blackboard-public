# Gemma reviewer control — prospective local registration, 2026-10-26

Authorized by Alejandro on 2026-10-26: run Kevin's sequential-versus-independent
reviewer control on six Cerberos GPUs. Kevin's source proposal is the incoming
2026-10-25 message `1a175719172c244b`. No new upstream registration exists as of
preparation (`origin/main` b7ae0bc). This document operationalizes the proposal;
it is not a claim that Kevin approved these specific implementation choices.
The source-host immutable manifest, registration and preflight must precede
all reviewer calls. This is a local timestamped registration, not an external
registry submission. No email or publication is authorized by this launch.

## Fixed sample and interpretation

Reuse exactly A39's 370 natural bank pools: its 25 ARC1 tasks and 12 ARC2 tasks,
ten pools/task; draw ten without replacement using seed 139001 and retain the
first five proposals with original grids, rationale and confidence. Bank bytes
and task fingerprints are frozen. No new proposals are generated. No task or
pool is selected by a reviewer outcome. These are previously selected tasks,
not a fresh held-out sample; neither previously measured A39 board responses
nor any other arm's samples are reused as reviewer outcomes.

This is NOT the planted-board population in Kevin's post-hoc analysis. Natural
boards' k=1 subset is secondary and may be small. Results cannot be read as a
replication of his 47%/62% figures or generalized to all ARC tasks.

## Two paired institutions: 3,700 new calls

P: five independent deliberator calls on the same five original proposals;
final answer is plurality, ties to earliest slot, using the existing checker.
Calls share no verdicts. Operational dispatch need not be simultaneous within
a board: independence is a context restriction, not a latency intervention.

S: five calls; pass 0 has the same base prompt as P0. Passes 1–4 additionally
see ONLY the immediately preceding pass's parsed output grid, rationale
mechanically capped at 300 characters, and confidence. No hidden thinking,
oracle correctness, gold test answer, earlier full transcript or evaluator
feedback is transmitted. A failed/unparseable verdict is transmitted as null
output, never repaired by another model. Final answer is pass 4, not a vote.
The suffix text and canonical JSON serialization are frozen in the source.

Both use the existing A23 plain-board structure/prompt, five proposals with
reasons/confidence, free adoption, and schema. For corresponding pass j the
proposal order is identical across arms, shuffled with
stable_seed('a40view', 140001, label, task, rep, j). Independent response seeds
are stable_seed('a40review', 140001, label, task, rep, arm, j). No response is
shared between arms. Work order is shuffled once with seed 140001.

## Matched budget and frozen worker

Same Gemma BF16 revision and serving runtime as A39: google/gemma-4-31b-it,
revision 842da3794eaa0b77d5f08bae87a17459d91ff475, thinking enabled,
temperature/top_p 1, 65,536 context, strict existing output schema, no retries.
Five calls/arm, maximum 32,768 completion tokens/call. If corresponding base
prompt j has Pj exact chat-template tokens, each arm's pass has an identical
input-plus-output allowance Pj+32,768. Sequential prompt overhead is subtracted
from its output cap, never granted as extra compute. Unused credit is not
recycled. All tokens, including reasoning and repeated input, count. Bank
proposal generation is a shared sunk cost, not new reviewer inference.

These are equal token CEILINGS, not necessarily equal realized token use or
equal runtime. Publish actual input/output usage and cap/length-out counts;
do not claim identical realized expenditure. This prospective allowance rule
is a new reviewer condition and is not pooled with A39 as unchanged sampling.
Insufficient context or nonpositive remaining allowance blocks BEFORE dispatch,
with no truncation of candidates and no automatic budget expansion.

## Outcomes fixed before inference

Primary: mean within-task paired accuracy difference S_final − P_plurality
on the 25 ARC1 tasks (250 pools). Task-clustered bootstrap: 10,000 draws,
seed 20261026, resample task means, percentile two-sided 95% CI. A CI entirely
above/below zero supports that direction on this fixed sample; a CI crossing
zero does not establish equivalence or a directional advantage. Complete the
fixed sample without outcome-dependent stopping or task exclusion.

Secondary/descriptive: ARC2 and all37; k=1 natural-board subset; plurality
among S's five passes (separates information flow from final aggregation);
mean single-independent-judge accuracy; posted-five plurality; failure and
length-out counts; input/output/total costs. No multiple-primary claims.

## Durable execution and provenance

Six scheduler-owned 1-GPU jobs (master + five helpers), 16 requests/GPU,
96 concurrent independent unit-arm chains. Max 48h allocation with 2h drain
reserve, no socket timeout, no auto-requeue. Preserve unrelated workloads;
helpers terminate after coordinator completion/pause/block or deadline.

Exact intents and raw responses/usage are atomically persisted with checksums,
fsync and exclusive writer lock. Score only durable responses. Audit the full
saved set and reconstruct every sequential prefix before admitting any fresh
call; an unknown intent, corruption, changed payload or non-prefix chain blocks
recovery. No implicit retries or replacement sampling. Resume only with the
same persistent root/fingerprint after audit; any new allocation must not
silently change the frozen manifest/deadline. Raw traces stay on Cerberos.

40 offline tests passed before deployment across the new reviewer adapter,
A39 GPU adapter, GPQA durable runner and shared checkpoint suite. Coverage
includes exact chained replay, no duplicate inference, unknown outcomes,
deadlines, corruption, writer exclusion, GPU remapping and helper release.
CPU preflight checks all 1,850 independent calls and 370 first-chain calls;
dependent calls receive exact template/budget admission after their actual
predecessor is durable. Both the source and proposal plan are hashed.

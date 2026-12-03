# Cerberos: one daytime GPU, idle nighttime replicas

The user authorized this launch on 2026-10-01. The separate deployment is
`/home/tperezacle/a16_curve10_bf16_elastic_v1` (`ssh zopi`); its source,
registration, logs, metrics and full durable checkpoints stay on Cerberos.
The completed A16 screens and the previous settings preparation remain intact.

The daytime replica uses the GPU UUID originally observed at index 1,
`GPU-0e020cc2-0349-03c6-a8a0-c5adc618d119`, port 18110. Every replica serves
the same official pinned Gemma 4 31B BF16 weights through vLLM 0.30.0 with
temperature 1, top_p 1, explicit thinking, a 32768-token output cap and
the audited screen's 49152-token context. There are at most eight active
requests per replica and 64 orchestrator threads. No HTTP or overall time
cutoff is applied. Direct execution remains the user's authorized workaround
for the drained scheduler; it does not change Slurm state.

The persistent controller follows **America/Santiago, the server timezone**,
every day while the registered work remains:

- 00:00: start a replica on each additional GPU only if its memory use is at
  most 100 MiB, utilization is zero, its port is free, and Slurm has no allocation.
  Occupied GPUs are skipped and reconsidered within the nighttime window.
- 06:30: stop assigning fresh requests to additional replicas. Existing
  requests continue through durable response persistence.
- 07:00: terminate each additional owned replica after its admitted requests
  finish. The user explicitly selected preserving results over a forced cutoff.
  A call taking more than the 30-minute reserve can delay its GPU's retirement.
  Keep the daytime replica admitting work.

Checks occur every 15 seconds; model warming can take longer. This is process
management, not hardware power control. Other users' processes are never stopped.
Only process groups created by this invocation are eligible for retirement.
On scheduler/controller faults or an explicit signal, no further calls are
admitted; already admitted responses drain before owned servers stop.

## Initial scientific registration

Start with Gemma's own A12-compatible **10-agent reward curve**, the prerequisite
for selecting its own confirmation pools and evolution cells in PR #15.
The initial queue has three repetitions per task and all original curve arms:
10 blind proposals, 27 deliberations and 5 blind-grid controls per pool.
Shared proposer pools, prompts, JSON schemas, seed rules, visible proposal
selection and vote order match `scripts/a12/curve_n.py`. No extra voters or
retries are introduced.

| Partition | Tasks | Seed | Calls |
| --- | ---: | ---: | ---: |
| ARC-AGI-1 hard | 48 | 116101 | 6048 |
| ARC-AGI-1 mid | 51 | 116102 | 6426 |
| ARC-AGI-2 | 59 | 116103 | 7434 |
| Total | 158 | | 19908 |

Source and dataset hashes and exact per-task fingerprints are frozen in
`manifest.json` before inference. ARC-AGI-1 is pinned to
`399030444e0ab0cc8b4e199870fb20b863846f34`; the
[official ARC-AGI-2 dataset](https://github.com/arcprize/ARC-AGI-2) is pinned to
`f3283f727488ad98fe575ea6a5ac981e4a188e49`. CPU tokenization checked all
registered proposer prompts: maximum 14821 tokens. Subsequent cells,
confirmation and 10/25/50-agent evolution are registered from Gemma's own
measurements; Luna's cell membership is not substituted.

## Recovery and telemetry

The shared `CheckpointSession` journals each logical request, its actual route,
full HTTP response and usage before scoring. An admission lease remains active
until the response is persisted, so retirement cannot interrupt checkpointing.
The endpoint chosen from identical replicas is operational provenance, not a
new sample or a different decoding condition. Raw prompts, seeds, schemas,
responses, scored calls and final pool rows are retained on persistent storage.

An interruption replays saved proposals and decisions without duplicate calls,
tokens or reset budgets. Every dispatched request and saved row is audited
before new work starts. An uncertain transport outcome or checksum failure
blocks recovery for audit. A normal signal exits resumably with code 75 after
draining, preserving the same scientific fingerprint and output paths.

`events.jsonl` records replica startup, readiness, retirement, skipped GPUs,
faults and curve transitions. `status.json` records the server clock, phase,
next midnight/07:00 transitions, owned PIDs and in-flight counts. Each replica
has a separate `metrics/throughput_<port>_<instance>.csv`, sampled every
10 seconds using vLLM token counters, with explicit missing/reset-counter errors.
Each completed call also saves its token counts and client duration.

The controller exits and frees all its GPUs when the registered queue finishes.
It survives SSH disconnection; it does not automatically resubmit ambiguous
work after a crash or reboot. Inspect the receipt and checkpoint status before
any explicit resume.

## Commands

Plan only (no model load or inference):

```bash
ssh zopi '/home/tperezacle/a16_curve10_bf16_elastic_v1/.venv/bin/python /home/tperezacle/a16_curve10_bf16_elastic_v1/source/scripts/a16_cerberos/elastic.py --root /home/tperezacle/a16_curve10_bf16_elastic_v1'
```

Read the controller state:

```bash
ssh zopi 'cat /home/tperezacle/a16_curve10_bf16_elastic_v1/status.json'
```

The authorized first launch is recorded in `launch_receipt.json`. To stop
gracefully, signal that verified controller PID with SIGUSR1; do not signal
individual vLLM servers with admitted requests. After confirming exit and
auditing checkpoints, repeat the launcher with `--execute --resume`, preserving
the root and using a new launcher log. The study lock rejects duplicate writers.
Before relaunching, verify that the replica ports can bind normally: closed TCP
connections may temporarily keep an old port unavailable after server exit.
Wait for that state to clear rather than changing serving ports. If a startup
fails before dispatch, retain its log/receipt and verify unchanged request
counts and a paused checkpoint before explicitly resuming again.

Validation before launch: 83 focused offline tests locally, followed by 14 tests
after additional whole-checkpoint audits; 45 synthetic tests in Cerberos's real
environment. No live call was used for interruption testing.

## Live manual GPU control (2026-10-01)

The user requested a second daytime GPU. The operational extension is deployed
outside the frozen worker source at `operators/v1/operator_control.py`. Its
controller preserves the original study, checkpoint and serving configuration;
`operator_resources.json` and immutable `operator_commands/*.json` record
resource changes. The first migration requires a cooperative pause, complete
response drainage, checkpoint audit and explicit resume through the extension.
Subsequent commands apply live within approximately 15 seconds.

The additional replica uses GPU index 2, UUID
`GPU-1c09d521-7a5a-1730-bb9a-b4b49ce8e127`, port 18112. Revision 1 initially
kept the original morning expiry while awaiting the user's preference. The user
then explicitly chose keeping this second GPU until requesting its removal;
revision 2 clears that expiry. Nighttime automatic expansion remains enabled
for other idle GPUs, whose morning retirement leaves the base and manual
replicas running. Removal always waits for admitted responses to persist.

Use the deployed controller entry point for every subsequent resume:

```bash
ssh zopi '/home/tperezacle/a16_curve10_bf16_elastic_v1/.venv/bin/python /home/tperezacle/a16_curve10_bf16_elastic_v1/operators/v1/operator_control.py --root /home/tperezacle/a16_curve10_bf16_elastic_v1 --execute --resume'
```

After an explicit user request to retire the manual GPU, run this CPU-only
command; the primary continues and admitted extra-GPU calls drain:

```bash
ssh zopi '/home/tperezacle/a16_curve10_bf16_elastic_v1/.venv/bin/python /home/tperezacle/a16_curve10_bf16_elastic_v1/operators/v1/operator_control.py --root /home/tperezacle/a16_curve10_bf16_elastic_v1 --clear-manual'
```

Explicit retirement blocks nighttime readdition of that UUID until it is
explicitly added again. `--set-manual-gpu UUID --until TIMEZONE_AWARE_TIME`
records a new addition; omit `--until` only when the user requests keeping it
during subsequent days. Expiring additions drain 30 minutes before their expiry.
The frozen primary UUID cannot be removed by this interface.

Validation: 106 offline tests cover the extension, daytime and nighttime
admission, morning retirement, live manual removal, held leases through
persistence, corruption rejection and replay without duplicate inference.

## Current 25-agent Slurm schedule (2026-10-07)

After Slurm recovered, the 25-agent study at
`/home/tperezacle/a16_curve25_bf16_v1` uses the versioned operational entry point
`operators/slurm_v4/slurm_cluster.py`. Earlier direct-execution commands above
describe the historical 10-agent deployment. Use the current allocated batch
scripts for the 25-agent study; its frozen source and manifest remain unchanged.

The primary checkpoint writer and two permanent HTTP helpers each have a
separate owned one-GPU allocation. At 00:00 America/Santiago the primary
requests up to five additional one-GPU jobs, respecting Slurm admission and
available resources. All helpers use the same BF16 weights and scientific
settings; only GPU placement is operational. There are at most eight leases
per replica and 64 total client threads.

Night helpers stop receiving new calls at 06:30. Queued helpers are cancelled
and late startups receive a release marker before attachment. From 07:00,
each attached night helper is released only after its persistence leases
reach zero. The three daytime replicas continue; slow calls can delay an extra
GPU's release beyond 07:00. The schedule repeats while registered work remains.

Submission receipts bind helpers to the current allocation generation and
frozen manifest hash. Released jobs cannot reattach. Known admission failures
may retry after five minutes; an ambiguous submission or scientific call
blocks automatic retry. Primary allocation expiry drains all calls and
audits checkpoints before requeue; the next generation creates fresh helpers.
`status.json` exposes `night_expansion`, `night_policy`, each replica's role
and job ID. Full checkpoints stay on Cerberos; local operational receipts are
under `runs/a16/cerberos/curve25_bf16_v1_20261005/night_slurm_20261007/`.

Validation: 47 local and 14 Cerberos synthetic tests, including 25-agent replay,
06:30 admission closure, persistence after 07:00, continued daytime work,
late-start rejection, pending cancellation and repetition on the next night.

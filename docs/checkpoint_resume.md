# Checkpointing and recovery across 48-hour allocations

The three `cooperation_v1.0.0` conditions enable durable checkpoints by default:
graph coloring with Gemma 4B/12B and ARC-AGI-1 with Luna. Recovery covers
calibration, every evolutionary arm and generation, champion validation,
all final baselines/controls, and graph transfer. This is implemented code;
no studies or live provider checks were run during implementation.

Future runners must integrate the same shared checkpoint module and pass
interruption tests, as required by the project's internal working rules. Historical frozen
runners retain their original recovery behavior; installing this module does
not retrofit those protocols.

## Before the first allocation

Set `output_dir` in the condition's TOML to a persistent path on the execution
machine or its shared filesystem. That path must survive job termination and
remain accessible at the same location in subsequent allocations. Do not use
temporary job scratch that the cluster deletes on exit. The default is a
sibling `evo_blackboard_artifacts/<condition_id>/`, outside the repository.

All three configurations contain:

```toml
[checkpoint]
format = "durable_v1"
wall_time_seconds = 172800
safety_margin_seconds = 1800
```

These are also the defaults when the section is omitted. The runner stops
admitting new work early enough to reserve the configured request timeout and
finish before 47 hours 30 minutes. For the current API client, admission also
reserves its possible internal transport attempts/backoff; an actual retry is
still rejected by the scientific usage guard. Slow requests can therefore
cause an earlier pause. Signals stop admission and let already dispatched
requests finish and save their responses.

When a user explicitly authorizes a run without a wall-time bound, the shared
`CheckpointConfig` accepts `wall_time_seconds=None` (JSON `null`). Signals,
durable writes and exclusive locks remain enabled; an actual scheduler
deadline still caps an allocated job. This is an opt-in exception: omitting
the configuration retains the 48-hour default. A transport timeout must be
disabled separately by the runner. The A16 Cerberos unlimited condition
records both settings explicitly in its manifest.

The timer covers the current process allocation. If starting a phase partway
through an existing allocation outside Slurm, set `wall_time_seconds` to the
actual remaining time, or launch one phase per allocation. Slurm's
`SLURM_JOB_END_TIME`, when supplied, automatically caps the deadline at the
projected job end, including when a later phase starts in the same job. The
format and signal behavior are documented by [Slurm's sbatch manual](https://slurm.schedmd.com/sbatch.html).

The time limit and reserve may change between allocations without changing
the scientific fingerprint. Model, endpoint, serving configuration, decoding,
prompts, token ceilings, seeds, dataset bytes, and code must remain frozen.

## Starting and resuming

First launch, in a future authorized allocation:

```bash
.venv/bin/python -m evo_blackboard.experiments.cooperation_study \
  --config evo_blackboard/configs/cooperation/arc_luna_v1.toml \
  --phase calibrate --execute
```

When the runner pauses, it prints a checkpoint message and exits with status
**75**. In the next allocation, repeat the command with **`--resume`**:

```bash
.venv/bin/python -m evo_blackboard.experiments.cooperation_study \
  --config evo_blackboard/configs/cooperation/arc_luna_v1.toml \
  --phase calibrate --execute --resume
```

Use the interrupted phase's name: `calibrate`, `evolve`, or `evaluate`.
Substitute `graph_gemma4b_v1.toml` or `graph_gemma12b_v1.toml` for graph coloring.
Advance to evolution only after a passing calibration, and to evaluation only
after the champion freeze completes. A first launch of a later phase does not
need `--resume`; restarting that same phase does. A completed phase with
`--resume` only checks/reuses its published result and does not sample again.

The runner never submits or requeues a cluster job. Removing `--execute`
prints only a static plan; `--resume` without `--execute` is rejected. No
provider or credentials are needed to reuse fully saved work. New OpenRouter
requests load the repository-root `.env` without recording its contents.

For an optional Slurm batch script, the relevant structure is:

```bash
#!/bin/bash
#SBATCH --time=48:00:00
#SBATCH --signal=B:USR1@1800

# Run from the persistent repository checkout; add site-specific resources.
# Add --resume only when restarting an existing phase.
exec .venv/bin/python -m evo_blackboard.experiments.cooperation_study \
  --config evo_blackboard/configs/cooperation/arc_luna_v1.toml \
  --phase evolve --execute
```

`B:` directs the signal to the batch process; `exec` replaces that shell with
Python so its handler receives the warning. The timer works without this
signal, and SIGTERM/SIGINT also request a graceful stop. SIGKILL cannot be
handled. This example has not been submitted to a scheduler.

## What is saved

The full output directory contains the manifest, each phase's original and
interrupted traces, generation records, final publications, and `checkpoints/`:

| Checkpoint | Contents |
| --- | --- |
| `identity.json` | Frozen scientific fingerprint and study seed |
| `allocations/*.json` | Allocation number, host, full artifact path, runtime settings and scheduler job ID/deadline |
| `<phase>_progress.json` | Status, last saved call/unit, current arm/problem and reason for stopping |
| `requests/`, `responses/` | Exact requests and raw responses, provider usage, original call duration and allocation |
| `episodes/` | Committed public episode result and trace integrity seal |
| `rows/` | Independently verified completed observations and complete trace checksums |
| `summaries/` | Durable phase results before publishing the human-readable summaries |

Files use a `durable_v1` envelope with a SHA-256 checksum and `payload`.
Directories are sharded by key hash. Updates use atomic publication plus file
and directory fsync; the study permits one writer at a time. Immutable results
are never overwritten. Completed publications can be reused only when equal
to their durable source. A changed/corrupted condition, request, response,
trace, or prior-phase summary blocks further execution.

An interrupted episode reconstructs its typed blackboard from saved responses
using the original prompts, seeds, and schedule, then continues at the next
unsent call. A completed episode/observation skips that reconstruction. Token
accounting includes saved prompt/completion/reasoning usage exactly once; a
new allocation does not reset the episode's allowance. Sample keys include
phase, arm, replicate, problem and call position, preventing cross-arm reuse.

Evolution reconstructs the same population/rank history from completed rows
and seeded genetic operators. Existing generation publications must match.
The constructor still receives only genomes and ranks. Recovery does not
expose held-out answers to workers or selection.

`rows/` is the authoritative incremental result store. `episodes.jsonl` is
materialized atomically when the phase finishes, avoiding duplicate or torn
aggregate rows. Original partial traces survive as `*.interrupted_*.jsonl`;
a torn final verification append is repaired without replacing the original
evidence. Reconstructed episodes report aggregate wall/coordination timings
as unavailable, with timing coverage in analysis; original per-call timings
remain available. Downtime is not reported as model generation time.

## Hard interruptions and ambiguous requests

Responses already durably saved survive abrupt process death. If the process
dies after journaling a request but before saving its response, it is unknown
whether the provider processed/billed that request. Recovery stops with
`UnknownCallOutcome` and preserves the request for audit. It never silently
resubmits it or skips the observation. A seed cannot recover that missing
remote response exactly. A transport failure with no durable response has
the same treatment.

Do not delete pending request records to force a retry. Retain the artifacts
and reconcile the outcome with provider evidence; this implementation does
not fabricate a recovery receipt. The advance timer and graceful drain are
the intended path for the normal 48-hour cutoff. A checksum failure similarly
requires investigating/restoring the original durable artifact.

For the Cerberos reboot on 2026-10-08, the user explicitly authorized audit
and relaunch. `scripts/a16_cerberos/prepare_reboot.py` prepares a separate recovery
condition after matching Slurm's boot time to uptime and binding the complete
24-call missing set to original request hashes and pre-reboot dispatch records.
It leaves the parent intact, imports 5749 known responses byte for byte, and
records new replacement attempts with the original prompts and seeds. This is
replacement sampling, not recovery of the lost completions. Original partial
token usage remains unknown and must be reported separately from the saved-call
token totals; its completion-token upper bound is 24 × 32768. The audit receipt,
parent snapshot digest and new registration preserve this distinction. Without
that explicit matched interruption audit, unknown outcomes still block import.
The Slurm operator also audits paired outcomes before loading any GPU server.

The October 12 Gemma25 recovery uses
`scripts/a16_cerberos/prepare_signal_recovery.py` and the separate Cerberos root
`/home/tperezacle/a16_curve25_bf16_signal_20261012_v1`. A session with
`handle_signals=False` must leave its enclosing controller's handlers installed
on both normal exit and failed entry. The historical runner violated that
ownership rule after finishing ARC1, and died at the next Slurm SIGUSR1 warning
on October 11. The new registration preserves 15,267 saved responses and
explicitly replaces 24 lost attempts; all ancestor interruption receipts and
original sample origins remain available. Both lost sets' original usage is
unknown and must stay separate from measured usage. The corrected registration
adds a 7,200-second clock reserve as well as the existing Slurm warning, without
changing model, context, prompts, decoding, seeds or scientific token caps.
Parent artifacts remain immutable. The new Slurm operator audits paired calls
before GPU startup and automatically requeues only clean allocation pauses.

Keep full checkpoints and traces on persistent execution storage. Copy only
lightweight summaries/pause logs into the local `runs/` index; these identify
the source host and full artifact/checkpoint path. Allocation records preserve
provenance if a later job runs on another host sharing that path. This does
not permit changing the frozen provider/serving condition between hosts.

## Integrating a future runner

Use `CheckpointConfig` for operational settings and a `CheckpointSession`
around the entire phase, with the study seed and a scientific fingerprint.
Calls require stable keys and serializable requests without credentials.
`CheckpointSession.call(...)` saves intent before dispatch and the response
before it can be consumed. Its optional `prepare` callback may only perform
local initialization; failures there create no ambiguous remote request.
For parallel waves, validate every saved request with `validate_call` and
reserve the whole wave before submitting any new member.

Use `load_value`/`save_value` for completed units and phase results; snapshots
must contain enough state for exact continuation or deterministic replay.
Check `session.control.check()` between units and during long CPU-only work.
Checkpoint writes and draining must remain possible after a stop request.
Set `session.completed = True` only after final publications succeed, and
propagate `PauseRequested` through an explicit resumable exit path. Never
share a checkpoint namespace between independent observations.

Before accepting a new runner, test partial-call/episode/generation recovery,
unknown outcomes, deadlines/signals, atomic publication, lock contention,
condition mismatches, and unchanged budgets with synthetic clients. Existing
examples are in `evo_blackboard/tests/test_durable_checkpoints.py`. These tests
must not run benchmark tasks or contact a live model.

## Cerberos capacity correction and immutable recovery

`scripts/a16_cerberos/prepare_recovery.py` operates only on CPU in a separate
deployment. It locks and audits the complete parent snapshot before importing
any calls. Unknown outcomes, mismatched payloads, corrupted checksums or active
writers stop preparation. It preserves original request/response bytes and
records the original serving condition for every inherited response. Only an
explicit zero-token HTTP400 context rejection is excluded from the import;
legitimate output length-outs remain counted. Interrupted imports are resumable
before a `recovery_ready.json` receipt authorizes execution. The old study is
never entered as a checkpoint session or edited by the recovery process.

The corrected curve10 serving context is 65536, with the same BF16 revision,
thinking, temperature/top-p 1, seeds, prompts and 32768 output budget. Every
whole proposal or board wave is tokenized with the exact thinking chat template
before any fresh request intent is saved. Insufficient context pauses the wave;
an unexpected server context rejection persists the response and pauses without
counting it as a scientific wrong answer. Future boards are checked after their
actual proposals exist. Recovery summaries identify inherited/fresh origins and
mixed pools explicitly; their descriptive composite accuracy must not be used
as a homogeneous serving-condition comparison.

The elastic controller bounds Slurm probes at five seconds. Transport failures
close a separate admission gate, retaining in-flight calls and owned servers,
then retry every 15 seconds. A successful idle probe reapplies the current
day/night/manual policy before reopening admission. Verified external allocations
or invalid node state still cause a durable drain. The HTTP calls and experiment
allocation retain the user's unlimited time settings. Resume with the exact
command recorded in the new deployment's `recovery_ready.json`; preparation and
synthetic tests start neither GPU models nor real calls.

### Future GPQA/A39/reviewer multi-replica deployments

Deploy each durable runner together with the matching
`scripts/cerberos/a39_durable.py` shared helper from the same source revision,
and freeze both files' hashes in the new deployment manifest. The GPQA preparer
requires its `--overlay` directory to contain `durable_solo.py`,
`prepare_durable.py`, and the matching `a39_durable.py`; it installs and hashes
the latter under `scripts/cerberos/`, replacing only the new root's inherited
copy. Reviewer deployments have no automated preparer: stage and hash both
`scripts/cerberos/reviewer_control.py` and `scripts/cerberos/a39_durable.py`
before registration/preflight. Never retrofit these files or hashes into a
historical frozen deployment.

Readiness receipts identify individual helper launches. Masters wait for
unreleased, scheduler-owned running launches, not merely existing files, and
acknowledge their launch tokens in status. Helpers ignore a prior launch's
terminal status; an unacknowledged helper releases its server after the
20-minute startup acknowledgement window. Acknowledged helpers retain servers
through the current master's drain until terminal status or allocation expiry.

# Gemma reward-curve handoff for Kevin — 2026-10-20

This is the requested, bounded export from the six completed Cerberos curves:
per-pool outcomes, the reusable 10- and 25-agent proposer bank, and task classes.
No new inference, evolution, cell selection, or prediction registration was run.

## Files

- `curve{10,25}_{arc1,arc1_mid,arc2}/rows.jsonl`: exact copies of the six
  original per-pool publications, including all arms and serving-origin labels.
  These 948 rows contain outcomes, not answer grids. Cluster by benchmark/task,
  not by repetition. The same task identities recur across group sizes.
- The adjacent `summary.json` files are exact copies; all arm means were
  recomputed from the rows and matched to these and the previous publications.
- `bank.jsonl.gz`: gzip-compressed, unchanged output of
  `scripts/cerberos/bank.py`, using all six curve folders. It contains 15,696
  proposals on 158 tasks, with grids, rationales, confidence, correctness,
  original curve name and seed. There are 21–105 included proposals per task.
- `task_classes.json`: the existing bank script's output, including counts,
  benchmark identities and classification diagnostics. All 158 tasks pass its
  minimum of 10 answers. These are **A25/A28 classes, not A10 evolution cells**:
  Easy 46, Hill 32, Hard 74, Trap 6. A10 HILL/NO-REWARD selection and any
  prospective evolution prediction still require an explicit registration.
- `solo_attempts.jsonl.gz`: all 16,590 original proposer-call records, with only
  `curve` and `benchmark` added. This preserves rep/slot, usage, parse failures
  and original serving conditions, including attempts excluded by the bank
  script. Join bank records using `(source, problem_id, seed)` to
  `(curve, problem_id, seed)` here. This key is unique in the export.
- `manifest.json`: source host, exact original paths/hashes/sizes, export time,
  source-code version, per-curve exclusion/origin counts and exported hashes.

| Curve | Pools | Proposer attempts | In bank | Excluded |
| --- | ---: | ---: | ---: | ---: |
| curve10_arc1 | 144 | 1,440 | 1,319 | 121 |
| curve10_arc1_mid | 153 | 1,530 | 1,504 | 26 |
| curve10_arc2 | 177 | 1,770 | 1,677 | 93 |
| curve25_arc1 | 144 | 3,600 | 3,287 | 313 |
| curve25_arc1_mid | 153 | 3,825 | 3,764 | 61 |
| curve25_arc2 | 177 | 4,425 | 4,145 | 280 |
| Total | 948 | 16,590 | 15,696 | 894 |

The bank script excludes `call_failed`, missing grids, retry-source records and
previously banked samples. Here all 894 exclusions have no parsed grid; two are
also flagged failed calls. The other missing-grid records are not reported as
transport failures. None was regenerated. Incorrect but readable answers ARE
included. Original curve outcomes retain all failed/unparseable attempts.
Do not use the readable-only bank's solo rates as the original curve accuracy.

## Use

From this directory:

```sh
gzip -dk bank.jsonl.gz
# scripts.cerberos.bank.read(Path(this_directory)) now reads the existing format.
# Expand all original solo attempts separately, only if needed:
gzip -dk solo_attempts.jsonl.gz
```

The uncompressed bank's construction, from a checkout on Cerberos with the
original publications available, is:

```sh
python scripts/cerberos/bank.py --runs \
  arc1=/home/tperezacle/a16_curve10_bf16_recovery_v2/runs/curve10_arc1 \
  arc1=/home/tperezacle/a16_curve10_bf16_recovery_v2/runs/curve10_arc1_mid \
  arc2=/home/tperezacle/a16_curve10_bf16_recovery_v2/runs/curve10_arc2 \
  arc1=/home/tperezacle/a16_curve25_bf16_signal_20261012_v1/runs/curve25_arc1 \
  arc1=/home/tperezacle/a16_curve25_bf16_signal_20261012_v1/runs/curve25_arc1_mid \
  arc2=/home/tperezacle/a16_curve25_bf16_signal_20261012_v1/runs/curve25_arc2 \
  --out /path/to/new/bank-directory
```

The bank script and its dependencies are pinned by repository source commit
`f0794bd9d721e705657b98e469031187816029a6`; the manifest additionally hashes
`bank.py`. This export used its `gather` and `write` functions without modifying
selection, classification, prompts, worker settings or any historical result.

## Provenance and validation

Source host: `cerberos`. Full original studies remain at:

- `/home/tperezacle/a16_curve10_bf16_recovery_v2/`
- `/home/tperezacle/a16_curve25_bf16_signal_20261012_v1/`

The separate retained export is
`/home/tperezacle/a16_handoffs/kevin_20261020_v1/`;
its `publication/` subdirectory retains the exact curated handoff.
Only these explicitly requested proposal artifacts and lightweight outcomes
were transferred. Complete checkpoints, raw provider completions/thinking,
model caches and benchmark input datasets remain on Cerberos.

Validation: unique pool identities and proposer slots, expected pool/proposal
counts, per-pool correct-proposal counts against `k_all`, every arm mean against
published summaries, source and transfer SHA-256 hashes, unique bank join keys,
exact bank-to-original-record equality, all readable proposals represented,
all excluded records retained, task-class regeneration and bank-reader
round-trip. No live model calls were needed.

Keep the recovery and context caveats in the
[completed-curves report](../../../../docs/gemma4_31b_interim_results_2026-10-15.md).
Group sizes use different samples/context conditions. Correctness is an
external analysis label and must not be passed to workers or the blind
constructor. Bank eligibility alone is not permission to use samples across
scientific train/validation/held-out partitions. Evolution pools, confirmation
and prediction registration remain separate work.

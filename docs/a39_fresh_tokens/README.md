# Gemma 4 31B: fresh proposals did not confirm a board advantage

The board scored **5.1 percentage points below** independent plurality voting
at a comparable realized token budget (board minus voting, 95% CI **−13.4 to
+3.1 pp**). The estimate is not evidence of a reliable voting advantage either.
This comparison tested payoff, not evolution.

| Comparison (board minus voting) | Difference | 95% CI |
| --- | ---: | ---: |
| Comparable tokens (primary) | −5.1 pp | −13.4 to +3.1 |
| Equal calls (10 vs. 10; secondary) | −1.4 pp | −9.7 to +6.9 |
| ARC-AGI-1, comparable tokens (secondary) | −8.8 pp | −19.6 to +2.0 |
| ARC-AGI-2, comparable tokens (secondary) | +4.0 pp | −2.0 to +12.0 |

This locally preregistered follow-up reused the 37 task instances selected for
[the original A39 banked-answer study](../exploratory_a39_gemma_confirmation_2026-10-20.md),
but generated fresh proposals. It is neither an exact A39 replication nor a test
on held-out tasks. The 370 pools cover 35 task families; intervals use 10,000
paired family-bootstrap draws. Gemma was fixed across arms.

Each pool generated 24 independent proposals. The board used the first five
and five deliberators. The voting baseline took the shortest ordered prefix
whose realized prompt-plus-completion tokens met or exceeded the board’s cost.
All 370 pools reached the target. This is not exact token equality: voting
used 56.93M tokens in the selected prefixes versus 54.31M for the board. Total
physical cost, including unused proposals, was 151.14M tokens over 10,730 calls
with zero recorded call failures. The registered superiority criterion was not met.
No Gemma evolution was run.

## Reproduce the analysis

From this directory, run `python registered_analyzer.py` (standard library only,
no model, dataset, or network). It checks exact agreement with `summary.json`.
The registered computations are preserved; only file loading and output
handling are adapted for the export. `registration.json` is the local prelaunch
registration, not an external registry entry. `shards.jsonl` contains six
compact shard summaries with one row per pool and no prompts, grids, or responses.

Source: Cerberos, `/home/tperezacle/gemma_fresh_a39_tokens_20261122_v1/`,
Slurm array 82609 and analysis job 82610, completed 2026-11-22 local time.
`source_sha256.json` records the hashes of the original files before the JSON
was repackaged; the full operator hash is in `registration.json`.

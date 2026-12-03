# Gemma A41/A42 long-context results

Both registered arms completed on Cerberos: 592 calls per arm (1,184 total), 37 tasks, `google/gemma-4-31b-it`, thinking mode, 90,112-token context and 65,536-token completion cap. Aggregate outcomes and token usage are in `summary.json`.

A41 accuracy was 46.28% (0 failed calls). A42 one-context accuracy was 41.05% (39.86% plurality accuracy), with 51 failed/length-out calls. These are standalone arm results only: the exact A40 Gemma baseline was not run, so no A40 contrast is claimed.

The frozen registration and complete run remain at `/home/tperezacle/gemma_a41_a42_long_20261028_v1` on `cerberos`. `provenance.json` records source paths and hashes. Full row exports and raw artifacts remain on Cerberos; only lightweight aggregate results are tracked in this repository.

# evo-blackboard

Code, registrations and recorded outcomes behind the *Pin Factory* paper on the division of labor and cultural selection among groups of AI agents (arXiv link to be added).

The worker models are kept fixed. What varies, and what selection acts on, is the structure of the group: how many agents propose, who reads what, who decides, and which roles (judges, a devil's advocate) the group adopts. Tasks are ARC-AGI-1 and ARC-AGI-2 puzzles. The models are GPT-6 Luna, Claude Haiku 5.5, Gemma 4 31B and DeepSeek V4.1 Flash.

## Layout

| Path | Contents |
| --- | --- |
| `evo_blackboard/` | Python package: agents and prompts, group structures, board and judging protocols, evolution, benchmarks loaders and verifiers, offline tests (`evo_blackboard/tests/`). |
| `scripts/aNN/` | The scripts of study ANN: runners, registered analyses and simulations. `scripts/cerberos/`, `scripts/a16_cerberos/` and `scripts/gemma4_31b_cerberos/` serve and run Gemma 4 31B on local GPUs. `scripts/paper/` builds the figure data. |
| `docs/exploratory_aNN_*.md` | One file per study. Each is the dated registration (design, endpoints, thresholds and predictions, written before the runs) followed by the results and any amendments. |
| `docs/aNN_data/` | Recorded outcomes for study ANN: per-pool or per-board rows, summaries and analysis outputs. |
| `docs/paper/figures/*.json` | Data behind the figures. |
| `runs/` | Lightweight provenance and aggregate outputs of the Gemma 4 31B runs on the local GPU server (launch records, audits, summaries, the proposer bank). |
| `tests/` | Offline tests for the study scripts. |

## Where each result comes from

| Paper section | Studies | Registration and report | Data |
| --- | --- | --- | --- |
| Where the board pays; reward curves at 10, 25 and 50 agents | A10, A12, A14 | `exploratory_a10_*`, `exploratory_a12_*`, `exploratory_a14_*`, `a12_token_audit_2026-09-27.md` | `docs/a10_data/`, `docs/a12_data/`, `docs/a14_data/` |
| Judges test (planted boards) | A17 | `exploratory_a17_planted_board_2026-10-01.md` | `docs/a17_data/` |
| Other models | A8, A9 (DeepSeek), A16, A38, A39 (Gemma), A29, A30 (Haiku) | `exploratory_a8_*`, `exploratory_a9_*`, `exploratory_a16_*`, `exploratory_a38_*`, `exploratory_a39_*`, `gemma_cerberos_results_2026-10-27.md`, `exploratory_a29_*`, `exploratory_a30_*` | `docs/a8_data/`, `docs/a9_data/`, `docs/a16_data/`, `docs/a38_data/`, `docs/a39_fresh_tokens/`, `runs/a16/`, `runs/a39/`, `docs/a29_data/`, `docs/a30_data/` |
| Selection on the board (HILL and FLAT; Table 1) | A10, A11, A13, A15 | `exploratory_a11_*`, `exploratory_a13_*`, `exploratory_a15_*` | `docs/a11_data/`, `docs/a13_data/`, `docs/a15_data/` |
| Where the advocate pays (Tables 2 and 3) | A21, A22, A25, A26 | `exploratory_a22_*`, `exploratory_a25_*`, `exploratory_a26_*` | `docs/a21_data/`, `docs/a22_data/`, `docs/a25_data/`, `docs/a26_data/` |
| Selection on the advocate (Table 4) | A23, A24, A27 | `exploratory_a23_*`, `exploratory_a24_*`, `exploratory_a27_*` | `docs/a23_data/`, `docs/a24_data/`, `docs/a27_data/` |
| Three environments from pure voters (Figure 5) | A28, A52; Haiku A32, A33 | `exploratory_a28_*`, `exploratory_a52_*`, `middle_env_power_and_price_2026-11-22.md`, `exploratory_a33_*` | `docs/a28_data/`, `docs/a52_data/`, `docs/middle_env_data/`, `docs/a32_data/`, `docs/a33_data/` |
| Roles that did not pay | A18, A19, A26, A31 | `exploratory_a18_*`, `exploratory_a19_*`, `exploratory_a26_*`, `exploratory_a31_*` | `docs/a18_data/`, `docs/a19_data/`, `docs/a26_data/`, `docs/a31_data/` |
| A sequence of calls and timing (Discussion) | A40 to A51 | `exploratory_a40_*` to `exploratory_a51_*`, `a51_cerberos_results_2026-11-11.md`, `timing_results_plain_summary_2026-11-11.md` | `docs/a40_data/` to `docs/a51_data/` |

The other studies of the same series (A2 to A7, A20, A34, A35, A37, A44, A45) are kept so the series is complete; several later studies build on their data, designs or task selections.

## Status labels

Each result in the reports carries one label:

- **registered**: the test and its threshold were written into the study file, dated, before the data were seen (*met* or *not met*).
- **exploratory**: the analysis was planned but had no threshold.
- **descriptive**: reported without a test.
- **post hoc**: chosen after seeing the data.

The registrations are dated files in this repository. None was filed in an external registry.

## Reproducing analyses

Python 3.11 or newer:

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[test,analysis]"
python -m pytest -m "not live_api and not live_ollama"
```

The offline tests use fake model responses and need no credentials. Registered analyses read the committed rows; for example, `python scripts/a40/analyze_a40.py --runs <dir containing rows.jsonl>` reproduces `docs/a40_data/analysis_gemma.json`. Live runs call models through OpenRouter (`OPENROUTER_API_KEY`, see `.env.example`) or a local vLLM/Ollama server. ARC-AGI task files are not included; place them under `data/arc_agi_1/` and `data/arc_agi_2/` (see `evo_blackboard/benchmarks/arc_agi.py`).

## What is not included

Raw model completions, prompts as sent, checkpoints, model weights and complete run directories are kept on the machines where the runs were made. This repository holds the compact outcome rows, proposer banks, summaries and provenance records (source paths and SHA-256 hashes) needed to recompute every reported number. This is a curated public snapshot of the project's working repository. Internal planning notes, task tracking and studies that the paper does not use were left out. As a result, re-running the A50 task screen, which excluded any task id mentioned anywhere in the working repository, would give a different candidate list. The candidates A50 actually used are recorded in `docs/a50_data/candidates.json`.

## License

Code is released under the MIT License (`LICENSE`). Data, documentation and figures are released under Creative Commons Attribution 4.0 International (`LICENSE-DATA`).

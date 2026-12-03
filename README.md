# The Evolution of the Artificial Pin Factory

**Can selection among groups of AI agents discover a division of labor on its own?**

This repository holds the code, the dated study registrations and the recorded results behind the paper *The Evolution of the Artificial Pin Factory: Selection Spreads a Division of Labor Among Language-Model Agents Where It Pays* (arXiv link coming soon).

![Three panels titled "A division of labor, where it pays". Easy puzzles: most groups keep voting. Middle puzzles: proposers and judges spread. Trap puzzles: a devil's advocate joins.](docs/images/division_of_labor_film_still.jpg)

<sub>Still from the project's short film (an illustration). GPT-6 Luna on ARC puzzles: the 12 groups at the end of the evolution runs, averaged over all runs.</sub>

## The idea in one minute

Adam Smith opened *The Wealth of Nations* with a pin factory: workers who split the job into steps make far more pins than workers who each do everything. We rebuild that factory with AI agents.

- **The workers** are identical copies of one language model. We never change the model itself.
- **The job** is solving abstract-reasoning puzzles from ARC-AGI-1 and ARC-AGI-2.
- **The organization** is what varies. In some groups every agent answers and the group votes. In others, some agents *propose* answers and the rest *judge* them on a shared board. Some groups also give one seat to a *devil's advocate*.
- **Selection** acts on groups, not on agents. Groups that solve more puzzles are copied into the next generation, with small random changes to their rules. A lottery control copies groups at random.

We first measured where each organization pays. Then we let selection run, starting from groups that only vote, and checked whether it finds the division of labor where it helps.

## What we found

- **Splitting the work pays mainly on puzzles of middling difficulty.** With GPT-6 Luna, groups of proposers and judges beat pure voting by up to 27 percentage points on those puzzles. On easy puzzles, voting is already enough. On the hardest puzzles the gain is smaller, because the proposers rarely produce a right answer for the judges to pick.
- **Selection found it where it paid.** Groups that began as voters adopted the proposer–judge split more often on puzzles where it paid than on puzzles where it did not. No agent changed; only the groups' rules did.
- **A devil's advocate spread where majorities were often wrong.** On "trap" puzzles, where the majority is often wrong, 74% of the final groups included an advocate.
- **It does not hold on every model.** The gain failed its registered confirmation tests on Gemma 4 31B and its registered ARC-AGI-1 test on Claude Haiku 5.5. On DeepSeek V4.1 Flash, the board did worse than voting.

This is a controlled first step. We wrote the roles and chose the measure of success; selection only decided which groups were copied. The paper gives every number with its interval and its status (see [How to read the results](#how-to-read-the-results)).

## Find your way around

| If you want to... | Look in |
| --- | --- |
| Read how a study was planned and what it found | `docs/exploratory_aNN_*.md`: one file per study. Each holds the dated plan, written before the runs, then the results. |
| Get the data behind a result | `docs/aNN_data/`: the recorded outcome rows, summaries and analysis outputs of study ANN |
| Redraw a figure | `docs/paper/figures/*.json` |
| See how an analysis is computed | `scripts/aNN/`: runners, registered analyses and simulations for study ANN |
| Use the agents, group rules and evolution code | `evo_blackboard/`: the Python package, with its prompts and offline tests |
| Check the Gemma 4 31B runs on our local GPU server | `runs/` (launch records, audits, summaries) and `scripts/cerberos/`, `scripts/a16_cerberos/`, `scripts/gemma4_31b_cerberos/` |

### Where each result in the paper comes from

| Paper section | Studies | Plan and report | Data |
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

The rest of the series (A2 to A7, A20, A34, A35, A37, A44, A45) is kept so that the record is complete. Several later studies build on their data, designs or puzzle selections.

## How to read the results

Each result in the study files carries one of these labels:

- **registered**: we wrote the test and its threshold into the study file, dated, before seeing the data. It is then reported as *met* or *not met*.
- **exploratory**: the analysis was planned, but without a threshold.
- **descriptive**: reported without a test.
- **post hoc**: chosen after seeing the data.

The registrations are the dated files in this repository. None was filed in an external registry.

## Try it yourself

You need Python 3.11 or newer:

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[test,analysis]"
python -m pytest -m "not live_api and not live_ollama"
```

The offline tests use fake model responses, so they need no API keys. Some tests are skipped: they need macOS or the ARC-AGI puzzle files, which are not included here.

To recompute a registered analysis from the committed rows, for example A40:

```bash
mkdir -p /tmp/a40 && cp docs/a40_data/gemma_rows.jsonl /tmp/a40/rows.jsonl
python scripts/a40/analyze_a40.py --runs /tmp/a40 --out /tmp/a40/analysis.json
# matches docs/a40_data/analysis_gemma.json
```

Live runs call models through OpenRouter (set `OPENROUTER_API_KEY`; see `.env.example`) or through a local vLLM/Ollama server. To run on real puzzles, download ARC-AGI-1 and ARC-AGI-2 and place them under `data/arc_agi_1/` and `data/arc_agi_2/` (see `evo_blackboard/benchmarks/arc_agi.py`). API models change and are not deterministic, so new live runs reproduce our results statistically, not number for number.

## What is not included

- **Raw model output.** Raw model completions, prompts as sent, checkpoints, model weights and full run directories stay on the machines where the runs were made.
- **What is here instead.** The compact outcome rows, proposer banks, summaries and provenance records (source paths and SHA-256 hashes) are enough to recompute every number in the paper. Replaying the simulations that reuse banked model answers needs those banks, which are not here.
- **This is a curated snapshot.** It is a public copy of the project's working repository. Internal planning notes, task tracking and studies the paper does not use were left out.
- **A50's puzzle screen.** A50 excluded any puzzle mentioned anywhere in the working repository, so re-running its screen here would give a different list. The puzzles A50 actually used are in `docs/a50_data/candidates.json`.

## Citation

Please cite the paper; the arXiv reference will be added here once it is posted.

## License

Code is released under the MIT License (`LICENSE`). Data, documentation and figures are released under Creative Commons Attribution 4.0 International (`LICENSE-DATA`).

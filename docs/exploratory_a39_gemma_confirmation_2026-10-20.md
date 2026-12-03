# A39: Gemma 4 31B confirmation pools from its answer bank, and its evolution cells by A10's rule (registered before any call; the commit time is the registration time)

Exploratory. Kevin's word, 2026-10-20 ("you can do all three of these"); Alejandro was told the registration would come before anything runs. It changes no earlier result. The run itself is Alejandro's, on Cerberos.

## Why

Gemma's evolution of the board needs cells chosen the way Luna's (A10) and Haiku's (A30) were: a HILL cell where the board pays and a NO-REWARD cell where it does not, matched on single-agent difficulty. A10's rule reads each candidate task's board premium from at least 5 pools. Gemma's curves give 3 pools a task, so, as in A10 and A30, the candidate tasks need confirmation pools first.

This step also gives a prospective test that Gemma's published curves cannot: whether the board beats voting on Gemma's middle-difficulty tasks, on pools no one has seen.

## What is fixed now

- **Tasks** (`scripts/a39/make_confirm_lists.py`, A10's rule): every task on Gemma's 10-agent curve whose in-run single-agent rate is between .05 and .50. That is **37 tasks**: 13 on the ARC-AGI-1 list, 12 on the ARC-AGI-1 middle list, 12 on ARC-AGI-2 (`scripts/a39/confirm_{arc1,arc1_mid,arc2}.json`).
- **Pools:** 10 a task, 370 in all. Each pool is 10 answers drawn at random from the task's banked answers, without replacement within the pool (seed 139001). Voting is the plurality of the 10. The first 5 are posted to the board.
- **Bank:** Alejandro's export of 20 October (`runs/a16/cerberos/kevin_handoff_20261020/bank.jsonl.gz`): 15,696 readable answers from all six curves, 21 to 105 a task.
- **The board:** the plain board with reasons and confidence (5 deliberators who see every posted answer and alone vote; `scripts/a23/common.plain_board`, the structure of the curves' `half_all_prc`). 5 calls a pool, **1,850 calls in all**, no solo calls. Call-seed tag 139000.
- **Model and serving:** the 10-agent curves' condition as recorded in Alejandro's snapshot: `google/gemma-4-31b-it`, BF16, temperature 1.0, top-p 1.0, thinking on, 32,768-token cap, context 65,536.
- **Runner:** `scripts/cerberos/confirm_from_bank.py`, once for each list (`--benchmark arc1` for both ARC-AGI-1 lists, `arc2` for the third), `--out runs/a39/confirm10_<list>`. Through the proxy with its cache, so a restart repeats nothing.

### Two differences from A10 and A30, stated now

1. **Confirmation pools come from the bank, not from fresh solo calls.** Each pool is a fresh draw, but drawn answers can recur across pools of the same task, and the 3 curve pools drew on the same answers.
2. **The bank holds readable answers only.** 894 of 16,590 solo attempts gave no readable grid and are left out, while the curves counted them as misses. Both arms of each pool see the same answers, so board minus voting stays paired; the levels of both will run slightly higher than on the curves.

## Analysis (`scripts/a39/atlas_and_cells.py`; fake-tested)

**1. Confirmation test (registered):** on the 370 confirmation pools, board minus voting, task-clustered bootstrap (10,000 draws, seed 20261021). It is met if the 95% interval over all 37 tasks lies above zero. Also reported by benchmark.

**2. Atlas and cells:** Gemma's curve pools (3 a task) and confirmation pools (10 a task) together, A10's atlas with empirical-Bayes shrinkage (`scripts/a30/cells.atlas`), then A10's cell rule on ARC-AGI-1 (`scripts/a30/cells.cells`): HILL is the 12 tasks with the largest shrunk premium; NO-REWARD is, from the tasks with shrunk premium at most 0.11, the 12 nearest unused matches on solo rate.

- **If the rule cannot be applied at 12 tasks a cell,** it is applied at the largest size from 11 down to 7 at which it can, in that order (A30 used 7 for Haiku's ARC-AGI-2 cells). If it applies at none, that is the result, and the evolution needs a new design.
- **ARC-AGI-2 has 12 candidate tasks,** too few for two cells of 7, so no ARC-AGI-2 cells are drawn.
- The cells are written with `--write-cells` only after the real run.

**What comes next, separately:** the evolution's thresholds and power from A11's simulation on these cells, registered with Alejandro before any evolution call.

## Predictions, recorded before any call

1. The confirmation test is met: the board beats voting over the 37 tasks, with the interval above zero.
2. The premium is larger on ARC-AGI-1 than on ARC-AGI-2.
3. A10's rule applies at 12 tasks a cell.
4. HILL-12's mean shrunk premium is at least 0.10, and NO-REWARD-12's at most 0.03.

## Cost and time

No API cost: the calls run on Cerberos. At Alejandro's measured 215 generated tokens a second per GPU (16 requests at once) and about 9,000 tokens an answer, 1,850 calls take roughly 22 GPU-hours: about 3 hours on all eight GPUs, or about 7 on three.

## Checks before launch

- `tests/test_a39_gemma_confirmation.py`:
  - pools are seeded draws with no repeated answer;
  - rows carry the curves' keys;
  - the atlas and cell rule find a planted hill, and say so when they cannot be applied;
  - the task lists follow the fixed rule;
  - the runner works offline on Gemma's real bank.
- **The whole step was run offline** on Gemma's real bank, with stand-in answers for the deliberators: 370 pools, 1,850 calls, and the analysis ran end to end.

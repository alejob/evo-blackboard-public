# The protocol as run: what the reported experiments did (16 October 2026)

Repository status and Gemma completion links updated on 19 October 2026.

This repository holds several generations of the design, and older documents describe protocols that were later replaced. This note says which design produced the results we report, and where each piece is registered. It is written for collaborators drafting from the repository, including through an AI assistant.

Where an older document says something different, this note and the registration documents (`docs/exploratory_a*.md`, each with its results appended) take precedence.

## 1. Models

- **GPT-6 Luna** (`openai/gpt-6-luna` through OpenRouter, medium reasoning effort, 32,768-token cap): every Luna result from A10 on. The code's default model name, `gpt-5.6-luna`, is an earlier Luna used in runs before A10.
- **Claude Haiku 5.5** (A29 to A35): temperature 1.0, medium effort, through OpenRouter's Batch API.
- **Gemma 4 31B** (A16 on Cerberos, run by Alejandro): local vLLM, BF16 weights, temperature 1.0, thinking on. All six 10- and 25-agent reward curves are complete; the report retains its original filename: `docs/gemma4_31b_interim_results_2026-10-15.md`, updated 19 October.

## 2. Tasks and the payoff map (A10, A12, A14)

- **158 tasks in three lists** (`scripts/a10/curve_*.json`): 48 harder ARC-AGI-1 tasks, 51 middle ARC-AGI-1 tasks, 59 ARC-AGI-2 tasks. Three pools per task.
- **A pool** is N independent ("blind") answers to one task. Every arm is scored on the same pools, so arms differ only in how the answers are used.
- **Arms** include voting among all N, and boards in which some agents propose and the rest (deliberators) read the proposals and answer. The main board at 10 agents is 5 proposers and 5 deliberators, with each proposal's reasons and confidence posted and only the deliberators voting (`half_all_prc`).
- **What the map shows:** the board beats voting mainly on tasks a single agent solves sometimes but not usually. The two evolution cells, **HILL-12** (the board pays) and **NO-REWARD-12** (it does not), were chosen from the map by a fixed rule (`scripts/a10/make_cells_and_power.py`) and matched on solo rate.

## 3. The evolution of the board (A11, A13, A15: 10, 25 and 50 agents)

- **Genome:** five genes. Proposers (10, 8, 6, 5, 4 or 2), read scope, final vote, post content, adopt policy: 144 genotypes. A group with 10 proposers is pure voting. The structures are scaled at 25 and 50 agents.
- **Population 12. Every group starts as a pure voter** (`--initial voters`).
- **Each generation:** one fresh pool of N blind answers for each of the cell's 12 tasks; every group is scored on all 12.
- **Ranking:** by the genotype's accuracy on the current generation's pools, all copies of a genotype pooled (`--ranking current_generation`). **Exact ties go to the genotype with more evaluations so far** (in practice the incumbent), then to list order.
- **Breeding:** the top 4 are kept; 8 offspring are uniform crossovers of two kept groups; with probability 0.6 one gene then changes. 8 generations.
- **Control:** a random-parent arm runs in lockstep on the same pools; it keeps and breeds groups drawn at random.
- **8 paired seeds at each size**, each seed run on both cells.
- **Registered endpoints:** D, the board share under selection minus the control's (generations 1 to 7), on HILL minus on NO-REWARD; and C, the same contrast for accuracy.
- **No held-out test** is part of these runs.

**How the design got here** (the earlier versions are in the repository and are superseded for the reported results):

- **The charter evolution of early September** (internal task note, not included in the public release; results of 8 September): a mixed starting population, ranking by accuracy pooled over all the generations a genome had lived, three selection seeds, comparisons with a hand-written board, and a held-out test on 20 reserved tasks.
- **A10** (24 September): a mixed start or pure voters, two seeds each, ranked by fitness only. Boards spread in both cells, including where they did not pay. The cause was the ranking: it pooled each genotype's accuracy across generations that drew different pools, so a new genotype (almost always a board) was judged on one generation's pools while the voting genotype carried hundreds of evaluations from others.
- **A11** (25 September): the current-generation ranking above, used in every later run.

## 4. The devil's advocate and the three roles

- **The advocate board** (A22 on): 1 advocate, who makes the strongest honest case against the leading answer, and 4 deciders, who read the proposals and the case. It is triggered where 3 or more of the 5 posted answers agree; elsewhere the plain board decides.
- **The three-role evolution** (A28 on Luna, A33 on Haiku): two genes, the board and the advocate (silent in a voting group); boards of 10 answers drawn from the model's banked answers; 36 boards a generation, 12 generations, 24 seeds. **Trap** tasks (where the model's wrong answers often agree) against **Easy** tasks (solved more than half the time). Mutation 0.1 per gene.

## 5. Results at a glance

Intervals, thresholds and the full reading are in each registration document.

| Step | Result |
| --- | --- |
| A11, 10 agents | Registered four-seed test met (D +0.232, C +0.087). Over eight seeds, D +0.205 (6 of 8 positive) and C +0.062 (6 of 8), under a rule set after the first four seeds; the four new seeds alone did not meet the original rule. |
| A13, 25 agents | D +0.510 (8 of 8), C +0.127 (7 of 8). Met. |
| A15, 50 agents | D +0.442 (8 of 8), C +0.167 (8 of 8). Met. |
| Each cell (selection minus control, board share) | HILL +0.35, +0.44, +0.47 at 10, 25, 50 agents; NO-REWARD +0.14, −0.07, +0.02. |
| A28, three roles on Luna | Board spreads on Trap tasks and not on Easy (+0.605 against a threshold of 0.203); advocate spreads among boards on Trap (+0.384 against 0.245). Both met. |
| A30, Haiku evolution at 10 agents (ARC-AGI-2 cells) | D +0.289 (7 of 8), C +0.101 (7 of 8). Met. |
| A33, three roles on Haiku | Board: met (+0.443 against 0.172). Advocate: **not met** (+0.146 against 0.195). On Haiku's trap boards the advocate added +0.5 points [−1.0, +2.5], against +10.4 [+3.7, +17.8] on Luna's. |
| A34, both models | Within a model, boards with more different answers do not in general pay more. What pays is the right answer being on the board when the majority is wrong. |
| Gemma, completed curves (19 October) | At 10 agents PRC exceeds voting by +2.8, +3.3, +4.0 points; at 25 agents by +0.69, +2.61, +2.26 points on ARC1, ARC1-mid and ARC2. Descriptive only, without token-matched superiority or completed evolution claims. |

## 6. Caveats any write-up should carry

- **The tie rule matters where institutions tie,** as on NO-REWARD and on easy tasks: there it holds the incumbent voters in place.
- **The random-parent control is close to the selection rule's own neutral baseline, but by cancellation.** Two effects of the rule act even on an institution that pays nothing: shared scores favour rare genotypes, and ties favour the incumbent. They nearly cancel. Against that baseline the HILL results stand at every size; NO-REWARD is neutral at 25 and 50 agents and borderline at 10.
- **Every step is exploratory.** Each was registered before it ran, but each was designed after the previous results.
- **The agents do not invent institutions.** Selection chooses among institutions we designed.
- **ARC's evaluation sets are public,** so a model may have seen them in training. Every arm uses the same model, so this does not favour one way of organizing over another.

## 7. Where things are

- Registrations and results: `docs/exploratory_a10_*` to `docs/exploratory_a35_*` are on main, including A35's reach-prediction results. For A37 (Luna's GPQA solo step), see `docs/exploratory_a37_luna_gpqa_solo_2026-10-15.md` for its registration and results.
- Tools for Cerberos: `scripts/cerberos/`.
- The paper draft is not in the repository yet.

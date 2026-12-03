# A18 proposal: the evolution of division of labor on the board (not registered)

A design for discussion with Alejandro, written 2026-10-02 at Kevin's request. Nothing here has been run. Each step gets its own registration, price and go before any call.

## Question

If a group can split its agents into specialized roles (proposers, refuters and deciders), does specialization pay, where on the difficulty curve does it pay, and does evolution discover it where it pays and not elsewhere?

This is the natural sequel to the main result. Communication evolves where it pays (A11, A13, A15). Division of labor is the institution economists and biologists find most consequential: Smith's pin factory, the castes of social insects, the immune system's split between detection and response, and the adversarial structure of a court. The open question is whether it emerges among language-model agents under selection, and on which tasks.

## Why refuters

The planted-board test (A17) showed how the board gains and how it fails, with the task held fixed:
- **It gains by recognition.** With one correct answer among five, deliberators reach it on 60 to 65 percent of boards; a vote on the same board reaches it on 7 to 14 percent.
- **It fails in two ways.**
  - *A false consensus pulls deliberators toward it.* When the wrong answers all agree, a lone correct answer is reached on 40 percent of boards instead of 60.
  - *Deliberators sometimes drop a correct majority.* When the vote on the board is right, the board is wrong on 10 to 13 percent of boards.

A refuter gives the deciders evidence other than popularity. Its only job is to check each posted answer against the task's worked examples and say where it fails. Both failures are about weighing answers by how many agents posted them rather than by whether they fit the examples, so a refutation step targets both.

## Roles

- **Proposer** (as now): solves the task and posts an answer, reasons and confidence.
- **Refuter** (new): reads the worked examples and every posted proposal. For each proposal it states whether the proposal's rule reproduces every worked example and, if not, which example it fails and how. It posts these verdicts and does not propose an answer of its own. It never sees the test output, so nothing leaks.
- **Decider** (the current deliberator, now also reading the verdicts): reads the posted proposals and the refuters' verdicts and gives a final answer. The deciders' plurality is the group's answer.

**The labor force is fixed.** As in every design so far, a group has a fixed number of calls. So specialization is a trade-off: every refuter is one fewer proposer or decider.

## Steps

### Step 1. What a refuter is worth (planted boards, GPT-6 Luna)

**Design.**
- Reuse A17's boards: the same posted answers, k = 0 to 5 correct of 5, in versions A (natural wrong answers) and C (false consensus).
- Hold the five non-proposer calls fixed and vary the split between refuters and deciders: 0 + 5 (A17, already measured), 1 + 4, 2 + 3 and 3 + 2.

**Measures.** Board accuracy by k, the recognition gap, the rescue rate (a correct answer is posted but the vote is wrong), the loss rate (the vote is right but the board is not), and per-decider accuracy.

**Predictions to register.** Refuters raise the rescue rate under a false consensus (version C, k = 1 and 2) and lower the loss rate. If they do neither, specialization adds nothing here.

**Cost.** Refuter and decider calls read the five proposals, at roughly $0.003 to $0.0035 each on Luna.
- The full grid (three splits, both versions, about 34,000 calls) is about $110.
- A first pass at one split (2 + 3), both versions (about 11,400 calls), is about $40.

### Step 2. Where refuters pay (a role curve)

**When.** Only if step 1 shows a large effect.

**Design.** The 158 tasks at 10 agents, 10 calls per group, three pools per task:
- voting with 10;
- the board, 5 proposers + 5 deciders;
- a divided board, 5 proposers + 2 refuters + 3 deciders.

This shows where on the difficulty curve refuters pay, and it picks the cells for evolution: tasks where the divided board beats the plain board, and matched tasks where it does not.

**Cost.** About $100 to $150.

### Step 3. Does evolution discover specialization?

**Design.**
- Add a role gene to the genome: the number of refuters, taken from the deciders (0, 1, 2 or 3; 0 is the current board).
- A second gene, the refuter's instruction (check against the examples, or argue against the most popular answer), is possible.
- Start every population with no refuters, as we started from pure voters.
- Run selection and the random-parent control in lockstep on the two cells from step 2.

**Prediction.** Refuters spread where they pay and not elsewhere, which is division of labor evolving toward reward.

**Size and cost.** By the limit-of-evidence result, the effect should be large on the HILL cell, or each generation should see more evidence (two pools per task). About $500 at 10 agents, about $1,000 or more at 25.

## Engineering

All of it is additive; the defaults reproduce the current board exactly.
- **Prompts and schemas:** a refuter prompt and schema (a verdict per proposal), and a decider prompt that shows each proposal with its verdicts. These go in `evo_blackboard/experiments/group_structure.py`, beside the current renderers.
- **Runners:** a planted-board runner option for refuter and decider splits, and a curve-script arm for the divided board.
- **Genome:** a role gene in the evolution runner, defaulting to 0 refuters.

Alejandro owns the package and the runner design. He may prefer to build the role himself; otherwise it comes as a pull request with tests.

## Open questions for discussion

- One refuter per proposal (adversarial assignment), or every refuter reviewing every proposal (as above)?
- Should refuters see the proposers' confidence, or only answers and reasons?
- Should deciders see the refuters' identities and agreement counts, or only the verdicts?
- Gemma 4 31B on Cerberos as the second model for steps 1 and 2, once its own curve exists?

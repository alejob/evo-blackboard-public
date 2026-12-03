# Testing the "sequence of calls" hypothesis: what A40 and A41 show, and four tests that would separate it from collective intelligence (note, 2026-10-26)

Status: a note for discussion. Only A40 and A41 have been run. The tests in the last section are proposals with estimated prices, and none has been run.

## The hypothesis, and why it needs sharper forms

Alejandro's point (25 Oct): with one model at one temperature, a group of calls is a sequence of calls. The board's gain over one call shows a better use of a fixed budget, not a new collective capability.

In its broad form the hypothesis cannot fail, because any protocol run on one model is some way of spending calls. To test it, it has to be stated in forms that make predictions. Four such forms:

- **H1, concentration:** one call given the group's total thinking does as well as the group.
- **H2, wiring does not matter:** with the same calls and the same thinking, how the calls are connected does not change accuracy.
- **H3, walls do not matter:** the same procedure run inside one context does as well as run across separate calls.
- **H4, no gain beyond the best member:** a group can do no better than its best member's own group at the same cost. This matters only when members differ.

A collective-intelligence reading predicts that at least one of these fails. A test where a form fails is evidence for the stronger reading; a test where it holds is evidence for Alejandro's.

## What the evidence says so far

| Evidence | What it compares | Result | Bearing |
| --- | --- | --- | --- |
| The board against voting (A10 to A15; A28's table) | 10 calls split into 5 proposers and 5 judges, against 10 calls all doing the same job | Luna's middle-difficulty tasks: voting 43.1%, board 57.5% | Structure matters at a fixed number of calls. Both readings allow this: the board can be a better algorithm for spending calls |
| A40 | 5 judges kept apart against 5 reviewers in sequence, same calls | Totals not distinguished (Luna +4.5 [0.0, +9.1]; Haiku −2.6 [−7.5, +2.6]). The board keeps a right first judgment more often; the chain repairs a wrong one more often | **Supports H2** for the totals. Against H2 for the kind of mistakes made |
| A41 (results in its registration) | The board against one judge at the highest thinking setting each model accepts | The long judge beat the board on both models: Luna −11.4 [−17.0, −5.9] at "xhigh", Haiku −7.7 [−13.5, −1.9] at "high". It thought a third to two-fifths as much as the five judges together, and cost about a third as much. Neither model thinks five times longer on request | **Supports H1, in its strongest form:** the concentrated call beat the group while thinking less. The split between proposing and judging is untouched, since the long judge reads the posted answers |

## Four proposed tests

Each runs on boards and banks we already have, so no new proposer calls are needed. Prices are estimates from A40's token counts at the discounted tiers (Luna flex, Haiku batch).

### 1. The board in one context (H3; also H1, with thinking forced by structure)

- **What runs:** one call per board is asked to do the board's work itself: write five separate assessments of the posted answers, each ending in an answer grid, then a final answer. It reads judge 1's prompt with that instruction added.
- **What is compared:** the board (five contexts) against the same procedure in one context, at about the board's total output. Two answers come from one call: the plurality of its five assessments, and its own final answer.
- **Predictions:** H3 says equal. A collective-intelligence reading says the board wins, because each of its judges starts clean, while a single context anchors on its first assessment.
- **Why it matters:** this fixes A41's limitation. A single call that won't think longer on request can be made to write as much by the task's structure.
- **Price:** about $10 for Luna's 832 boards and Haiku's 468; worst case $22.

### 2. Every judge its own advocate, against one specialist advocate (H3 and specialization)

- **What runs:** on consensus boards (3 or more posted answers agree), A22's advocate board (1 advocate arguing against the consensus, read by 4 deciders) against 5 judges who are each told to argue against the consensus themselves before deciding. Both use 5 calls.
- **Predictions:** H3 says equal. A collective-intelligence reading says the specialist wins, because a separate advocate cannot be pulled back by its own first reading. Published work finds models poor at correcting their own reasoning within one context (Huang et al., 2023).
- **Boards:** only 25% of A40's natural boards on Luna and 35% on Haiku have a consensus, too few for a precise answer. So the boards would be drawn from each model's banks for its trap and middle-difficulty tasks, about 400 consensus boards a model.
- **Price:** about $15 for both models.

### 3. Mixed-model boards (H4)

- **What runs:** on the 24 tasks both Luna and Haiku have on their confirmation lists, boards whose five posted answers mix the two models' banked answers, against boards from each model alone. All are judged by the same five judges, once with Luna judges and once with Haiku judges.
- **Predictions:** H4 says the mixed board does no better than the better model's own board. Collective intelligence through diversity (Hong and Page, 2004) says the mixed board beats both, where the two models' errors differ.
- **Note:** this departs from one model per experiment, and is offered for Alejandro's view.
- **Price:** about $22.

### 4. Accumulation (the strongest sense; a larger design, not yet priced)

- **What runs:** a blackboard that persists across tasks, keeping notes, solved pieces and rules from earlier tasks. Later tasks are compared with fresh-start tasks at the same calls.
- **Predictions:** the sequence-of-calls reading has no place for gains that come from what earlier calls left behind. A collective-intelligence reading in Henrich's sense (a "collective brain") predicts that later tasks gain from it.
- **Status:** this needs its own design note.

## What would count

- **If tests 1 or 2 show the separate-calls version winning:** the walls between calls do work that the same procedure in one context cannot. That is the clearest single-model evidence against the sequence-of-calls reading.
- **If test 3 shows mixed boards beating both pure ones:** groups gain from differences among members that no one member has.
- **If all of them come out equal:** the gains we see are a better use of a budget, and the paper's claims, which rest on dividing jobs at the same number of calls, should be stated in that form.

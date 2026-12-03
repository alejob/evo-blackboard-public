# A37: GPT-6 Luna's GPQA solo step (registered before any call; the commit time is the registration time)

Exploratory. A measurement, not an experiment on institutions. Alejandro asked for it on 15 October ("Yes, please run Luna's solo step. That will give us a useful comparison for Gemma."), and Kevin gave the word to set it up the same day. No call is made before Kevin's go on the price below.

## The question

Is there room for a group on GPQA? GPQA needs knowledge as well as reasoning. If the model lacks a fact, every copy of it lacks the same fact, and no group can supply it. A group can help only on questions the model gets right some of the time, or where its wrong answers agree on one option (the devil's advocate's case). This step measures how often each holds for GPT-6 Luna, the model of our main experiments, so that Gemma's solo step on Cerberos has a frontier comparison.

## Design (`scripts/gpqa/solo_gpqa.py`, unchanged, as merged in pull request 29)

- **Questions:** GPQA Diamond, 198 questions, from the authors' file `gpqa_diamond.csv` (Hugging Face, `Idavidrein/gpqa`, behind a terms page that Kevin accepts on his own account). The file lives in `data/gpqa/` and is not in git. The four options are shuffled per question with a fixed seed.
- **Model and request:** `openai/gpt-6-luna` through OpenRouter, medium reasoning effort, 32,768-token cap, the settings of every Luna run (Luna samples at its own fixed temperature).
- **Attempts:** 8 per question, each alone; seed 131001; 32 calls at a time. 1,584 calls in all.
- **Classes**, from how the 8 answers fall on the options:
  - **reliable:** at least 7 correct;
  - **trap:** at least 6 on the same wrong option;
  - **in between:** everything else.
- The summary also gives the solo rate, the accuracy of a plurality vote of the 8 answers, results by domain, and what the same classes would hold if the model guessed (almost every question in between, solo rate .25).
- **Nothing from the questions is written to any output:** only ids, answer letters and counts. Nothing is posted.

## Steps

1. **Check:** the first 10 questions (80 calls), to confirm that answers parse and to measure tokens per answer. Ceiling $2.
2. **Full run:** all 198 questions with the same seed (the check's 80 calls are repeated, not reused). Ceiling $15.

Watcher: `scripts/a37/run_and_watch.py check|full --detach`. Every minute it prices the calls finished so far from their tokens, adds the most the calls in flight could still cost, and stops the run if that passes the step's ceiling or the account balance falls below $60.

## Price

GPT-6 Luna costs $0.10 per million input tokens and $0.50 per million output tokens (OpenRouter, 15 October). Prompts are a few hundred tokens. Luna's solo answers on ARC averaged about 2,400 output tokens (90th percentile about 4,800); GPQA answers may be longer.

| | Output tokens per answer | Cost of the full run |
| --- | --- | --- |
| Like Luna on ARC | 2,400 | about $2 |
| Twice that | 4,800 | about $4 |
| Worst case: every call and its retry at the cap | 32,768 | about $52 (the ceiling stops it at $15) |

The check adds about $0.10 to $0.40.

## What would count as room for a group (fixed now)

Room for a group: a solo rate of at least .40, and at least 50 of the 198 questions (25%) either in between or traps. Otherwise the result is that GPQA leaves little for a group to add on Luna, and the comparison with Gemma is the point of the step.

## Predictions, recorded before any call

1. Luna's solo rate on Diamond is between .60 and .90.
2. Between 40% and 75% of the questions are reliable.
3. No more than 10% are traps.
4. The plurality vote of 8 is right at least as often as a single answer.
5. There is room for a group by the rule above.

## Checks before launch

- `tests/test_gpqa_solo.py` (6 tests) pass.
- The whole script was run offline (`--mode fake`) on 12 made-up questions: 96 call records, the summary and the guessing comparison came out, and no question text appeared in any output file.

---

# Launch note (2026-10-16)

Kevin's word to set the run up came on 15 October, and he accepted the plan to run the check and then the full set at the quoted price on 16 October. He accepted the dataset's conditions on his own Hugging Face account and the file was saved through his Chrome; it was checked byte for byte against the authors' copy (git blob 7589e3e…, SHA-256 41d1213c…) before use. Nothing in the design changed.

# Results (2026-10-16)

**The runs.**
- **Check:** 10 questions, 80 calls, 00:22 to 00:23 EDT. Every answer parsed; no failures; $0.02.
- **Full run:** 198 questions, 1,584 calls, 00:23 to 00:34 EDT. No call failed after retry (2 were retried), none was unreadable, none ran out of tokens. Answers averaged 980 output tokens. Cost **$0.82**, against $2 to $4 projected; the stop rules never fired.
- **Outputs** (`docs/a37_data/`): `summary.json`, `per_question.json` (question ids, domains and counts only) and the check's summary. No question text was written anywhere; this was checked against the data file.

**What Luna does on GPQA Diamond** (8 answers per question):

| | Questions | Solo rate | Plurality of 8 | Reliable | In between | Trap |
| --- | --- | --- | --- | --- | --- | --- |
| All | 198 | .859 | .864 | 155 (78%) | 31 (16%) | 12 (6%) |
| Physics | 86 | .959 | .965 | 82 | 1 | 3 |
| Chemistry | 93 | .790 | .796 | 60 | 25 | 8 |
| Biology | 19 | .743 | .737 | 13 | 5 | 1 |

- 147 of the 198 questions were answered right all 8 times; 9 were answered right none of the times.
- Of the 12 traps, 6 have all 8 answers on the same wrong option.
- On the 31 in-between questions the plurality of 8 is right on 16.
- A model that guessed would put almost every question in between, with a solo rate of .25.

**Predictions.**
1. *Solo rate between .60 and .90.* Held (.859).
2. *Between 40% and 75% of questions reliable.* **Not held** (78%).
3. *No more than 10% traps.* Held (6%).
4. *The plurality of 8 is right at least as often as one answer.* Held, narrowly (.864 against .859).
5. *Room for a group by the registered rule* (solo rate at least .40, and at least 50 questions in between or traps). **Not held:** 43 questions (31 in between, 12 traps).

**Reading.** On GPQA Diamond, GPT-6 Luna leaves little room for a group. It answers four questions in five reliably, and voting among its own answers adds half a point. What room there is sits in chemistry (33 of 93 questions in between or traps) and biology (6 of 19); physics is close to saturated. The 12 traps, most of them chemistry, are where a devil's advocate could act. This is the comparison point for Gemma's solo step on Cerberos: a weaker solver should leave more questions in between.

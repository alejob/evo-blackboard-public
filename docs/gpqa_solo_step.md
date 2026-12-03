# GPQA: the solo step (for Cerberos)

Before a board or a devil's advocate is tried on GPQA, this step asks whether a group has anything to add there. It asks one model each question 8 times, alone, and looks at how the answers are spread.

## Why this comes first

- GPQA needs knowledge as well as reasoning. If the model is missing a fact, every copy of it is missing the same fact, and no group can supply it.
- A group can only help on questions the model gets right some of the time, or where its wrong answers agree on the same option. The second case is the one the devil's advocate was built for.
- GPQA has four options. A model that knows nothing still gets 1 to 3 of 4 attempts right on about two questions in three, so "solved on some attempts" shows nothing by itself. That is why the step uses 8 attempts and reads how the answers fall on the options.

## What it reports

Each question lands in one class:

| Class | Rule (of 8 answers) | What it means |
| --- | --- | --- |
| reliable | at least 7 correct | the model knows it; a group adds nothing |
| trap | at least 6 agree on the same wrong option | the errors herd; the advocate's case |
| in between | everything else | a vote or a board could help, or the model is guessing |

The summary also prints what a model that guessed would show (almost every question in between, and a solo rate of .25). Room for a group means a solo rate well above .25 together with a good number of trap and in-between questions. If nearly every question is reliable, or the solo rate is near .25, we stop there.

## Getting the questions

- GPQA is distributed by its authors on Hugging Face (`Idavidrein/gpqa`) behind a terms page. Please accept the terms on your account and download `gpqa_diamond.csv` (198 questions).
- Put it at `data/gpqa/gpqa_diamond.csv`. The `data/` folder is not in git.
- The authors ask that the questions not be posted online. The script never writes a question or an option to its outputs: only ids, answer letters and counts. Please do not commit the CSV or paste questions into issues or pull requests.

## The run

Same server and settings as the A16 screen (`docs/a16_local_server.md`): temperature 1.0, thinking on, full precision.

```
export LOCAL_KEY=unused
python scripts/gpqa/solo_gpqa.py --mode live --data data/gpqa/gpqa_diamond.csv \
  --model <served model name> --endpoint http://localhost:8000/v1/chat/completions --api-key-env LOCAL_KEY \
  --temperature 1.0 --attempts 8 --seed 131001 --concurrency 64 --out runs/gpqa/solo_gemma
```

- 198 questions and 8 attempts make 1,584 calls. The prompts are a few hundred tokens, far shorter than ARC's.
- `--limit 10` runs the first 10 questions as a quick check.
- A local-server run at temperature 0 is refused, for the same reason as in A16.
- An offline check that needs no server: `python scripts/gpqa/solo_gpqa.py --mode fake --data data/gpqa/gpqa_diamond.csv --out runs/gpqa/fake`.

## Please send back

`summary.json` and `per_question.json` from the output folder, and the log. Neither file contains question text.

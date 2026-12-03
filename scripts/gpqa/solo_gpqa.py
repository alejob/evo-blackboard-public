"""GPQA solo step: is there room for a group on GPQA?

Before any board or advocate is tried on GPQA, this asks one model each question several times, alone, and reports
how its answers are spread. A group can only help on questions the model answers correctly some of the time, or
where its wrong answers agree (the case the devil's advocate was built for). If almost every question is either
always right or simply not known, there is nothing for a group to add, and we stop there.

Why 8 attempts and not 4. GPQA has four options, so a model that knows nothing still gets 1 to 3 of 4 attempts right
on about two questions in three. "Solved on some attempts" therefore shows nothing by itself. Each question is
instead put in one of three classes from how the answers fall on the options:
  reliable    at least 7 of 8 answers are correct
  trap        at least 6 of 8 answers agree on the same wrong option
  in between  everything else
The summary prints what the same classes would hold if the model guessed, so the two can be compared.

Input: the official GPQA file as CSV (columns "Question", "Correct Answer", "Incorrect Answer 1" to "3"; "Record ID"
and "High-level domain" are used if present), or the repository's JSONL format. The four options are shuffled per
question with a fixed seed. The questions themselves are never written to the outputs: only ids, answer letters and
counts. Please keep the data file out of git and off the web, as GPQA's authors ask.

  python scripts/gpqa/solo_gpqa.py --mode live --data data/gpqa/gpqa_diamond.csv --model <served model name> \\
      --endpoint http://localhost:8000/v1/chat/completions --api-key-env LOCAL_KEY --temperature 1.0 \\
      --attempts 8 --seed 131001 --concurrency 64 --out runs/gpqa/solo_<model>

Outputs in --out: summary.json, per_question.json, calls.jsonl (and calls_partial.jsonl, rewritten every minute)."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, pathlib, random, sys, threading, time, zlib
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

LETTERS = ("A", "B", "C", "D")
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string", "enum": list(LETTERS)}},
          "required": ["answer"], "additionalProperties": False}
PROMPT = ("Answer the following multiple-choice question. Think it through carefully before you answer.\n\n"
          "Question: {question}\n\nA. {A}\nB. {B}\nC. {C}\nD. {D}\n\n"
          "Return a JSON object with one field, \"answer\", whose value is the letter of your final answer: "
          "\"A\", \"B\", \"C\" or \"D\".")
LOCK = threading.Lock()


def stable_seed(*parts) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


def load_questions(path: pathlib.Path, seed: int) -> list[dict]:
    """Questions as {qid, domain, question, choices{A..D}, correct}. CSV options are shuffled per question."""
    out = []
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            missing = [c for c in ("Question", "Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3")
                       if c not in (reader.fieldnames or [])]
            if missing:
                raise SystemExit(f"{path.name} is not a GPQA CSV: missing column(s) {missing}")
            for n, row in enumerate(reader):
                qid = (row.get("Record ID") or "").strip() or f"row{n:04d}"
                options = [(row["Correct Answer"].strip(), True)] + [(row[f"Incorrect Answer {i}"].strip(), False) for i in (1, 2, 3)]
                random.Random(stable_seed("gpqa-order", seed, qid)).shuffle(options)
                out.append({"qid": qid, "domain": (row.get("High-level domain") or "").strip() or None,
                            "question": row["Question"].strip(), "choices": {L: o[0] for L, o in zip(LETTERS, options)},
                            "correct": next(L for L, o in zip(LETTERS, options) if o[1])})
    else:
        from evo_blackboard.benchmarks.gpqa import load_gpqa_jsonl
        for q in load_gpqa_jsonl(path):
            out.append({"qid": q.problem_id, "domain": None, "question": q.question, "choices": dict(q.choices), "correct": q.correct_answer})
    ids = [q["qid"] for q in out]
    if len(ids) != len(set(ids)):
        raise SystemExit("question ids are not unique")
    return out


def render(q: dict) -> str:
    return PROMPT.format(question=q["question"], **q["choices"])


def parse_answer(text: str) -> str | None:
    try:
        value = json.loads(text.strip()).get("answer")
    except (ValueError, AttributeError):
        from evo_blackboard.benchmarks.gpqa import extract_gpqa_answer
        return extract_gpqa_answer(text)
    return value.strip().upper() if isinstance(value, str) and value.strip().upper() in LETTERS else None


class FakeModel:
    """Offline stand-in: a third of the questions are known, a third are traps (one wrong option draws the answers)
    and a third are guessed. No claim of realism; it gives the classes something to find."""
    def answer(self, q: dict, prompt: str, seed: int) -> tuple[str, int, int]:
        kind = hashlib.sha256(q["qid"].encode()).digest()[0] % 3
        rng = random.Random(seed)
        wrong = sorted(L for L in LETTERS if L != q["correct"])
        if kind == 0:
            letter = q["correct"] if rng.random() < 0.97 else rng.choice(wrong)
        elif kind == 1:
            letter = wrong[0] if rng.random() < 0.9 else rng.choice(LETTERS)
        else:
            letter = rng.choice(LETTERS)
        return json.dumps({"answer": letter}), 300, 40


class LiveModel:
    def __init__(self, model: str, max_tokens: int, effort: str | None, temperature: float, top_p: float,
                 endpoint: str | None, api_key_env: str | None, extra_body: dict | None, provider: dict | None) -> None:
        from evo_blackboard.agents.local_model import OpenAICompatibleAPIClient
        self.client = OpenAICompatibleAPIClient(endpoint=endpoint or "https://openrouter.ai/api/v1/chat/completions",
                                                timeout=900, api_key_env=api_key_env or "OPENROUTER_API_KEY")
        self.kw = dict(model_tag=model, temperature=temperature, top_p=top_p, num_predict=max_tokens, response_format=SCHEMA,
                       reasoning_effort=effort)
        if extra_body:
            self.kw["extra_body"] = extra_body
        if provider:
            self.kw["provider_routing"] = provider

    def answer(self, q: dict, prompt: str, seed: int) -> tuple[str, int, int]:
        c = self.client.complete_response(prompt, seed=seed, **self.kw)
        return c.text, c.prompt_tokens or 0, c.completion_tokens or 0


def one_call(model, q: dict, seed: int, slot: int, calls: list[dict], retries: int = 1, attempt: int = 0) -> dict:
    rec = {"qid": q["qid"], "slot": slot, "seed": seed, "attempt": attempt}
    t0 = time.time()
    try:
        text, p, c = model.answer(q, render(q), seed)
    except Exception as exc:  # noqa: BLE001 - one bad call must not end the run
        rec.update(call_failed=True, error=f"{type(exc).__name__}: {exc}"[:200], answer=None, correct=False, prompt_tokens=0, completion_tokens=0)
        if attempt < retries:
            rec["is_retry_source"] = True
            with LOCK:
                calls.append(rec)
            return one_call(model, q, seed + 50_021 * (attempt + 1), slot, calls, retries, attempt + 1)
    else:
        letter = parse_answer(text)
        rec.update(call_failed=False, answer=letter, correct=letter == q["correct"], unreadable=letter is None,
                   prompt_tokens=p, completion_tokens=c)
    rec["seconds"] = round(time.time() - t0, 1)
    with LOCK:
        calls.append(rec)
    return rec


def classify(correct: int, top_wrong: int, answered: int) -> str:
    """reliable: at least 7 of 8 correct; trap: at least 6 of 8 on one wrong option; otherwise in between. The cuts
    scale with the number of answers (7/8 and 3/4, rounded up)."""
    if answered == 0:
        return "no_answer"
    if correct >= math.ceil(0.875 * answered):
        return "reliable"
    if top_wrong >= math.ceil(0.75 * answered):
        return "trap"
    return "in_between"


def guessing_null(attempts: int, draws: int = 20000, seed: int = 7) -> dict:
    """What a model that picked an option at random would show, for comparison."""
    rng = random.Random(seed); counts = {"reliable": 0, "trap": 0, "in_between": 0}; some = 0
    for _ in range(draws):
        picks = [rng.randrange(4) for _ in range(attempts)]   # option 0 is the correct one
        c = picks.count(0); w = max(picks.count(i) for i in (1, 2, 3))
        counts[classify(c, w, attempts)] += 1; some += 0 < c < attempts
    return {**{k: round(v / draws, 3) for k, v in counts.items()}, "some_but_not_all_correct": round(some / draws, 3), "solo_rate": 0.25}


def summarize(questions: list[dict], results: dict, attempts: int) -> tuple[list[dict], dict]:
    per = []
    for q in questions:
        rs = [results[(q["qid"], k)] for k in range(attempts)]
        letters = [r["answer"] for r in rs if not r["call_failed"] and r["answer"]]
        c = letters.count(q["correct"]); wrong = [letters.count(L) for L in LETTERS if L != q["correct"]]
        top = max(wrong) if wrong else 0
        per.append({"qid": q["qid"], "domain": q["domain"], "attempts": attempts, "answered": len(letters),
                    "failed": sum(r["call_failed"] for r in rs), "unreadable": sum(1 for r in rs if not r["call_failed"] and not r["answer"]),
                    "correct": c, "top_wrong": top, "distinct_answers": len(set(letters)),
                    "plurality_correct": bool(letters) and c > top, "solo_rate": round(c / attempts, 3),
                    "class": classify(c, top, len(letters))})

    def block(ps: list[dict]) -> dict:
        n = len(ps)
        return {"questions": n, "solo_rate": round(sum(p["correct"] for p in ps) / (attempts * n), 3) if n else None,
                "plurality_accuracy": round(sum(p["plurality_correct"] for p in ps) / n, 3) if n else None,
                **{k: sum(1 for p in ps if p["class"] == k) for k in ("reliable", "in_between", "trap", "no_answer")},
                "some_but_not_all_correct": sum(1 for p in ps if 0 < p["correct"] < attempts)}

    summ = {"all": block(per), "by_domain": {d: block([p for p in per if p["domain"] == d]) for d in sorted({p["domain"] for p in per if p["domain"]})},
            "if_the_model_guessed": guessing_null(attempts)}
    return per, summ


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["fake", "live"], required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="openai/gpt-6-luna"); ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=32768); ap.add_argument("--attempts", type=int, default=8)
    ap.add_argument("--seed", type=int, default=131001); ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (for a quick check)")
    ap.add_argument("--temperature", type=float, default=0.0); ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--endpoint", default=None, help="an OpenAI-compatible chat-completions URL, e.g. a local vLLM server (default OpenRouter)")
    ap.add_argument("--api-key-env", default=None, help="environment variable holding the key (default OPENROUTER_API_KEY)")
    ap.add_argument("--extra-body-json", default=None, help="extra request fields as JSON; null removes a field")
    ap.add_argument("--provider-json", default=None, help="OpenRouter provider preferences as JSON")
    ap.add_argument("--allow-temperature-zero", action="store_true", help="permit an --endpoint run at temperature 0 (refused by default)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.endpoint and a.temperature == 0.0 and not a.allow_temperature_zero:
        raise SystemExit("refusing a local-server run at temperature 0: open models obey it and give near-identical answers; "
                         "pass --temperature 1.0, or --allow-temperature-zero to insist")
    root = pathlib.Path(__file__).resolve().parents[2]
    if a.mode == "live":
        from scripts.charter_evolution_arc import load_env
        load_env(root)
    data = pathlib.Path(a.data) if pathlib.Path(a.data).is_absolute() else root / a.data
    questions = load_questions(data, a.seed)[: a.limit]
    out = pathlib.Path(a.out) if pathlib.Path(a.out).is_absolute() else root / a.out
    out.mkdir(parents=True, exist_ok=True)
    model = FakeModel() if a.mode == "fake" else LiveModel(
        a.model, a.max_tokens, a.effort, a.temperature, a.top_p, a.endpoint, a.api_key_env,
        json.loads(a.extra_body_json) if a.extra_body_json else None, json.loads(a.provider_json) if a.provider_json else None)
    calls: list[dict] = []; t_start = time.time(); stop = threading.Event()

    def checkpoint() -> None:
        with LOCK:
            snap = list(calls)
        (out / "calls_partial.jsonl").write_text("".join(json.dumps(c) + "\n" for c in snap))
        print(f"[{time.strftime('%H:%M:%S')}] {len(snap)} call records, {sum(c['call_failed'] for c in snap)} failed, "
              f"{round((time.time() - t_start) / 60)} min", flush=True)

    def ticker() -> None:
        while not stop.wait(60):
            checkpoint()
    threading.Thread(target=ticker, daemon=True).start()
    by = {q["qid"]: q for q in questions}
    jobs = [(q["qid"], k) for q in questions for k in range(a.attempts)]
    with ThreadPoolExecutor(a.concurrency) as ex:
        results = dict(ex.map(lambda j: (j, one_call(model, by[j[0]], stable_seed("gpqa-solo", a.seed, j[0], j[1]), j[1], calls)), jobs))
    stop.set(); checkpoint()
    per, summ = summarize(questions, results, a.attempts)
    counted = [c for c in calls if not c.get("is_retry_source")]; ok = [c for c in counted if not c["call_failed"]]
    summ = {"model": a.model, "mode": a.mode, "data_file": data.name, "attempts": a.attempts, "seed": a.seed, "effort": a.effort,
            "max_tokens": a.max_tokens, "temperature": a.temperature,
            **({k: v for k, v in (("endpoint", a.endpoint), ("extra_body_json", a.extra_body_json), ("provider_json", a.provider_json)) if v}),
            "calls": len(counted), "failed_after_retry": sum(c["call_failed"] for c in counted), "retried": len(calls) - len(counted),
            "unreadable_answers": sum(1 for c in ok if c.get("unreadable")),
            "length_outs": sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or "")),
            "mean_completion_tokens": round(sum(c["completion_tokens"] for c in ok) / len(ok)) if ok else None,
            "median_seconds_per_call": sorted(c["seconds"] for c in ok)[len(ok) // 2] if ok else None,
            "elapsed_minutes": round((time.time() - t_start) / 60, 1), **summ}
    (out / "per_question.json").write_text(json.dumps(per, indent=1))
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

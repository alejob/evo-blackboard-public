"""TASK-071 runner: evolve blackboard-usage rules on the collective window.

  --mode fake   G1 offline gate (deterministic fake model, no network, $0)
  --mode live   G2 smoke and the real runs (OpenRouter)
  --control random_parents   selection-ablation arm (task-matched by seed)

The board is always on. Every unit: round 1 blind (5 calls), then
`planned_board_rounds(rules, round-1 grids)` board rounds of 5 calls each --
zero if the rules say skip-when-unanimous and round 1 was unanimous. The skip
is a harness decision computed from logged grids, so reconciliation still
holds: expected calls == sum over units of 5 * (1 + planned rounds).

Frozen condition `board_rules_v1`. Never pooled with TASK-069.
"""
from __future__ import annotations

import argparse, json, pathlib, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from evo_blackboard.benchmarks.arc_agi import ArcTask, load_arc_tasks, plurality_vote, score_arc_response
from evo_blackboard.experiments.board_rules import (
    BOARD_PROTOCOL_VERSION, BoardRules, ConstructorInput, allele_frequencies,
    board_source_round, construct_next_generation, fitness, initial_population,
    max_calls_per_task, planned_board_rounds, render_board_prompt,
    render_round1_prompt, response_schema, select_visible_peers, wants_confidence,
    wants_rationale, worker_effort)
from evo_blackboard.experiments.charter_evolution import price_bookkeeping  # noqa: F401 (v1 helper kept importable)
from scripts.charter_evolution_arc import FakeModel, load_env

LOCK = threading.Lock()
WORKERS = 5
DEFAULT_MODEL = "openai/gpt-5.6-luna"
DEFAULT_EFFORT = "medium"


class LiveModel:
    def __init__(self, model_tag: str, max_tokens: int) -> None:
        from evo_blackboard.agents.local_model import OpenAICompatibleAPIClient
        self.client = OpenAICompatibleAPIClient(
            endpoint="https://openrouter.ai/api/v1/chat/completions",
            timeout=900, api_key_env="OPENROUTER_API_KEY")
        self.model_tag, self.max_tokens = model_tag, max_tokens

    def complete(self, task: ArcTask, prompt: str, seed: int, schema: dict, effort: str):
        c = self.client.complete_response(
            prompt, model_tag=self.model_tag, temperature=0.0, top_p=1.0, seed=seed,
            num_predict=self.max_tokens, response_format=schema, reasoning_effort=effort)
        return c.text, c.prompt_tokens or 0, c.completion_tokens or 0


def _extract(text: str, key: str):
    try:
        v = json.loads(text.strip()).get(key)
        return v if isinstance(v, str) else None
    except (ValueError, AttributeError):
        return None


def run_unit(model, task: ArcTask, rules: BoardRules, *, seed_base: int, base_effort: str,
             calls_log: list[dict], live: bool, revision_effort: str | None = None,
             arm: str | None = None, retries: int = 1,
             force_rounds: int | None = None) -> dict[str, Any]:
    """`force_rounds=0` runs round 1 only (the blind-ensemble held-out arm);
    otherwise the rules decide via planned_board_rounds."""
    schema = response_schema(task, rules)

    def one_call(prompt: str, seed: int, phase: str, slot: int, effort: str,
                 attempt: int = 0) -> dict:
        # Amendment A2: a transport failure is retried once with a fresh seed.
        # Failures scored as wrong answers penalise multi-round and long-output
        # rules by construction (more calls, more exposure); a retry removes
        # most of that bias. The failed record stays in the log flagged
        # is_retry_source=True and is excluded from reconciliation.
        rec = {"problem_id": task.problem_id, "rules": rules.as_dict(), "phase": phase,
               "slot": slot, "seed": seed, "attempt": attempt, "arm": arm}
        try:
            if live:
                text, p, c = model.complete(task, prompt, seed, schema, effort)
            else:
                text, p, c = model.complete(task, prompt, seed, wants_rationale(rules))
        except Exception as exc:  # noqa: BLE001
            rec.update(call_failed=True, error=f"{type(exc).__name__}: {exc}"[:200], grid=None,
                       exact=False, parse_errors=["call failed"], prompt_tokens=0, completion_tokens=0)
            if attempt < retries:
                rec["is_retry_source"] = True
                with LOCK:
                    calls_log.append(rec)
                return one_call(prompt, seed + 50_000 * (attempt + 1), phase, slot, effort, attempt + 1)
        else:
            s = score_arc_response(task, text)
            rec.update(call_failed=False, grid=s.grid,
                       exact=bool(s.verification_result.is_semantically_correct),
                       parse_errors=s.validation_report.errors,
                       rationale=_extract(text, "rationale") if wants_rationale(rules) else None,
                       confidence=_extract(text, "confidence") if wants_confidence(rules) else None,
                       prompt_tokens=p, completion_tokens=c)
        with LOCK:
            calls_log.append(rec)
        return rec

    r1_prompt = render_round1_prompt(task, rules)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        r1 = list(pool.map(lambda s: one_call(r1_prompt, seed_base + s, "blind", s, base_effort),
                           range(WORKERS)))
    history = [r1]
    rounds = (force_rounds if force_rounds is not None
              else planned_board_rounds(rules, [c["grid"] for c in r1]))
    for br in range(1, rounds + 1):
        src = history[board_source_round(rules, br + 1) - 1]
        props = [{"slot": c["slot"], "grid": c["grid"], "rationale": c.get("rationale"),
                  "confidence": c.get("confidence")} for c in src]
        eff = worker_effort(rules, "board", base_effort, revision_effort)

        def one_board(slot: int, _br=br, _props=props, _eff=eff):
            rng = random.Random(seed_base + 7919 * _br + slot)
            prompt = render_board_prompt(task, select_visible_peers(_props, slot, rules, rng), rules)
            return one_call(prompt, seed_base + 100 * _br + slot, f"board{_br}", slot, _eff)

        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            history.append(list(pool.map(one_board, range(WORKERS))))

    final = history[-1]
    grid, meta = plurality_vote([c["grid"] for c in final])
    return {
        "problem_id": task.problem_id, "rules": rules.as_dict(),
        "collective_correct": grid == task.test_output, "vote_meta": meta,
        "rounds_planned": rounds, "rounds_run": len(history) - 1,
        "skipped_unanimous": rounds == 0 and rules.revise_when == "only_if_disagreement",
        "r1_exact": [c["exact"] for c in r1], "final_exact": [c["exact"] for c in final],
        "expected_calls": WORKERS * (1 + rounds),
        "calls": sum(len(h) for h in history),
        "failed_calls": sum(1 for h in history for c in h if c["call_failed"]),
        "retried_calls": sum(1 for c in calls_log if c.get("is_retry_source")
                             and c["problem_id"] == task.problem_id and c["rules"] == rules.as_dict()),
        "parse_errors": sum(1 for h in history for c in h if not c["call_failed"] and c["parse_errors"]),
        "tokens": sum(c["prompt_tokens"] + c["completion_tokens"] for h in history for c in h),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--generations", type=int, default=8)
    ap.add_argument("--population", type=int, default=12)
    ap.add_argument("--tasks-per-gen", type=int, default=8)
    ap.add_argument("--replicate-seed", type=int, default=51001)
    ap.add_argument("--control", choices=["random_parents"], default=None)
    ap.add_argument("--split", default="runs/task071/split.json")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default=DEFAULT_EFFORT)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--unit-concurrency", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = pathlib.Path(__file__).resolve().parents[1]
    load_env(root)
    arm = args.control or "selection"
    out = root / (args.out or f"runs/task071/{args.mode}_{arm}_seed{args.replicate_seed}")
    out.mkdir(parents=True, exist_ok=True)
    split = json.loads((root / args.split).read_text())
    pool_ids = split["evolution_pool"]
    by_id = {t.problem_id: t for t in load_arc_tasks("evaluation")}
    model = FakeModel() if args.mode == "fake" else LiveModel(args.model, args.max_tokens)
    genomes = initial_population(args.replicate_seed, args.population)
    gens_path, calls_path = out / "generations.jsonl", out / "calls.jsonl"
    gens_path.write_text(""); calls_path.write_text("")
    (out / "manifest.json").write_text(json.dumps({
        "protocol_version": BOARD_PROTOCOL_VERSION, "mode": args.mode, "arm": arm,
        "model": args.model, "effort": args.effort, "population": args.population,
        "generations": args.generations, "tasks_per_gen": args.tasks_per_gen,
        "replicate_seed": args.replicate_seed, "split": args.split,
        "split_seed": split.get("split_seed"), "workers": WORKERS}, indent=2))
    started = time.time()

    for gen in range(args.generations):
        gen_rng = random.Random(args.replicate_seed + 31 * gen)
        sample_ids = gen_rng.sample(pool_ids, min(args.tasks_per_gen, len(pool_ids)))
        sample = [by_id[i] for i in sample_ids]
        rules = [BoardRules.from_dict(g) for g in genomes]
        calls_log: list[dict] = []
        jobs = [(ci, r, ti, t) for ci, r in enumerate(rules) for ti, t in enumerate(sample)]

        def run_job(job):
            ci, r, ti, t = job
            seed_base = (args.replicate_seed * 1000 + gen) * 100_000 + ci * 1000 + ti * 40
            return ci, run_unit(model, t, r, seed_base=seed_base, base_effort=args.effort,
                                calls_log=calls_log, live=args.mode == "live")

        with ThreadPoolExecutor(max_workers=args.unit_concurrency) as pool:
            results = list(pool.map(run_job, jobs))

        per: dict[int, list[dict]] = {i: [] for i in range(len(rules))}
        for ci, u in results:
            per[ci].append(u)
        expected = sum(u["expected_calls"] for _, u in results)
        logged = sum(1 for c in calls_log if not c.get("is_retry_source"))
        retried = sum(1 for c in calls_log if c.get("is_retry_source"))
        reconciled = expected == logged
        fits, rows = [], []
        for ci, r in enumerate(rules):
            us = per[ci]
            me = sum(u["collective_correct"] for u in us) / len(us)
            mt = sum(u["tokens"] for u in us) / len(us)
            f = fitness(me, mt); fits.append(f)
            rows.append({"rules": r.as_dict(), "mean_exact": round(me, 4),
                         "mean_tokens_per_task": round(mt, 1), "fitness": round(f, 4),
                         "skipped_units": sum(u["skipped_unanimous"] for u in us),
                         "failed_calls": sum(u["failed_calls"] for u in us),
                         "parse_errors": sum(u["parse_errors"] for u in us)})
        order = sorted(range(len(fits)), key=lambda i: fits[i], reverse=True)
        ranks = [0] * len(fits)
        for pos, i in enumerate(order):
            ranks[i] = pos
        next_genomes = construct_next_generation(
            ConstructorInput(genomes, ranks), seed=args.replicate_seed + 97 * (gen + 1),
            control=args.control)
        rec = {"generation": gen, "task_sample": sample_ids, "rules": rows,
               "mean_fitness": round(sum(fits) / len(fits), 4), "max_fitness": round(max(fits), 4),
               "fitness_spread": round(max(fits) - min(fits), 4),
               "mean_exact": round(sum(r["mean_exact"] for r in rows) / len(rows), 4),
               "allele_frequencies": allele_frequencies(genomes),
               "reconciliation": {"expected_calls": expected, "logged_calls": logged,
                                  "retried_calls": retried, "ok": reconciled}}
        with gens_path.open("a") as h:
            h.write(json.dumps(rec) + "\n")
        with calls_path.open("a") as h:
            for c in calls_log:
                h.write(json.dumps(c) + "\n")
        flag = "" if reconciled else "  !! RECONCILIATION FAILURE — DO NOT INTERPRET"
        print(f"gen {gen}  mean_fit={rec['mean_fitness']:.3f} max={rec['max_fitness']:.3f} "
              f"spread={rec['fitness_spread']:.3f} acc={rec['mean_exact']:.3f} calls={logged} "
              f"{(time.time()-started)/60:.1f}m{flag}", flush=True)
        if not reconciled:
            print("stopping: reconciliation failed", flush=True); break
        genomes = next_genomes

    tot = sum(json.loads(l)["prompt_tokens"] + json.loads(l)["completion_tokens"]
              for l in calls_path.read_text().splitlines() if l.strip())
    summary = {"protocol_version": BOARD_PROTOCOL_VERSION, "arm": arm, "mode": args.mode,
               "replicate_seed": args.replicate_seed, "generations_completed": gen + 1 if reconciled else gen,
               "total_tokens": tot, "elapsed_seconds": round(time.time() - started, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

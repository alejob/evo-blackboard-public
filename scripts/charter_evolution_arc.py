"""TASK-069 runner: evolve communication charters on the ARC window.

Modes:
  --mode fake   G1 gate. Full GA loop with a deterministic offline model
                (no network, no spend). Exercises rendering, the constructor,
                fitness, bookkeeping, and the reconciliation guard.
  --mode live   G2 smoke and the real thing, via OpenRouter.

Arms:
  (default)               selection on fitness ranks
  --control random_parents  selection-ablation control (P3: flat fitness)

Registered constants were set in an internal task note (not included in the public release).
Provenance: designed by Fable, approved by Kevin, run by Opus.
"""
from __future__ import annotations

import argparse, hashlib, json, os, pathlib, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from evo_blackboard.benchmarks.arc_agi import (
    ArcTask, arc_structured_output_schema, load_arc_tasks, plurality_vote,
    score_arc_response)
from evo_blackboard.experiments.charter_evolution import (
    CHARTER_PROTOCOL_VERSION, Charter, ConstructorInput, board_source_round,
    calls_per_task, canonical_phenotype, charter_fitness,
    construct_next_generation, effective_board_rounds, initial_population,
    price_bookkeeping, render_charter_board_prompt,
    render_charter_round1_prompt, select_visible_peers, worker_effort)

LOCK = threading.Lock()
WORKERS = 5
HELD_OUT_COUNT = 20
SPLIT_SEED = 20260901          # registered: split of the 53-task inventory
DEFAULT_MODEL = "openai/gpt-5.6-luna"
DEFAULT_EFFORT = "medium"


def load_env(root: pathlib.Path) -> None:
    env = root / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def split_inventory(root: pathlib.Path, inventory: str) -> tuple[list[str], list[str]]:
    ids = sorted(json.loads((root / inventory).read_text())["problem_ids"])
    rng = random.Random(SPLIT_SEED)
    held_out = sorted(rng.sample(ids, HELD_OUT_COUNT))
    pool = [i for i in ids if i not in set(held_out)]
    return pool, held_out


def rationale_schema(task: ArcTask) -> dict[str, Any]:
    schema = arc_structured_output_schema(task)
    schema["properties"]["rationale"] = {"type": "string"}
    schema["required"] = list(schema["properties"])
    return schema


def extract_rationale(text: str) -> str | None:
    try:
        payload = json.loads(text.strip())
        value = payload.get("rationale")
        return value if isinstance(value, str) else None
    except (ValueError, AttributeError):
        return None


# --------------------------------------------------------------------------
# model call layer (fake mode is deterministic and free)
# --------------------------------------------------------------------------

class FakeModel:
    """Deterministic offline model for the G1 gate.

    Per (task, seed): correct with a task-specific probability drawn from the
    task id, else a single-cell corruption whose location depends on seed%3 so
    wrong answers can COLLIDE across workers (realistic pluralities). Board
    prompts raise the success probability slightly, so selection has a
    gradient to climb in fake mode without any claim of realism.
    """

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, task: ArcTask, prompt: str, seed: int,
                 want_rationale: bool) -> tuple[str, int, int]:
        self.calls += 1
        digest = hashlib.sha256(task.problem_id.encode()).digest()
        base_p = 0.2 + (digest[0] / 255) * 0.6          # in (0.2, 0.8)
        if "Proposal" in prompt:
            base_p = min(0.95, base_p + 0.15)
        rng = random.Random((seed * 2654435761) % (2**31))
        if rng.random() < base_p:
            grid = task.test_output
        else:
            grid = [list(row) for row in task.test_output]
            variant = seed % 3
            grid[0][0] = (grid[0][0] + 1 + variant) % 10
        payload: dict[str, Any] = {"output": grid}
        if want_rationale:
            payload["rationale"] = f"fake rationale {seed % 7}"
        return json.dumps(payload), 500, 50


class LiveModel:
    def __init__(self, model_tag: str, max_tokens: int) -> None:
        from evo_blackboard.agents.local_model import OpenAICompatibleAPIClient
        self.client = OpenAICompatibleAPIClient(
            endpoint="https://openrouter.ai/api/v1/chat/completions",
            timeout=900, api_key_env="OPENROUTER_API_KEY")
        self.model_tag = model_tag
        self.max_tokens = max_tokens

    def complete(self, task: ArcTask, prompt: str, seed: int,
                 want_rationale: bool, effort: str,
                 ) -> tuple[str, int, int]:
        schema = rationale_schema(task) if want_rationale else arc_structured_output_schema(task)
        completion = self.client.complete_response(
            prompt, model_tag=self.model_tag, temperature=0.0, top_p=1.0,
            seed=seed, num_predict=self.max_tokens, response_format=schema,
            reasoning_effort=effort)
        return completion.text, completion.prompt_tokens or 0, completion.completion_tokens or 0


# --------------------------------------------------------------------------
# one charter x one task
# --------------------------------------------------------------------------

def run_charter_task(
    model, task: ArcTask, charter: Charter, *, seed_base: int,
    base_effort: str, calls_log: list[dict], live: bool) -> dict[str, Any]:
    want_rationale = charter.post_content == "proposal_plus_rationale"
    rounds = effective_board_rounds(charter)

    def one_call(prompt: str, seed: int, phase: str, slot: int, effort: str) -> dict[str, Any]:
        record = {"problem_id": task.problem_id, "charter": charter.as_dict(),
                  "phase": phase, "slot": slot, "seed": seed}
        try:
            if live:
                text, p_tok, c_tok = model.complete(task, prompt, seed, want_rationale, effort)
            else:
                text, p_tok, c_tok = model.complete(task, prompt, seed, want_rationale)
        except Exception as exc:  # noqa: BLE001 - one bad call must not end the run
            record.update(call_failed=True, error=f"{type(exc).__name__}: {exc}"[:200],
                          grid=None, exact=False, parse_errors=["call failed"],
                          prompt_tokens=0, completion_tokens=0)
        else:
            scored = score_arc_response(task, text)
            record.update(
                call_failed=False, grid=scored.grid,
                exact=bool(scored.verification_result.is_semantically_correct),
                parse_errors=scored.validation_report.errors,
                rationale=extract_rationale(text) if want_rationale else None,
                prompt_tokens=p_tok, completion_tokens=c_tok)
        with LOCK:
            calls_log.append(record)
        return record

    # round 1: always blind
    r1_prompt = render_charter_round1_prompt(task, charter)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        r1 = list(pool.map(
            lambda slot: one_call(r1_prompt, seed_base + slot, "blind", slot, base_effort),
            range(WORKERS)))
    rounds_history: list[list[dict[str, Any]]] = [r1]

    for board_round in range(1, rounds + 1):
        source = rounds_history[board_source_round(charter, board_round + 1) - 1]
        proposals = [{"slot": c["slot"], "grid": c["grid"],
                      "rationale": c.get("rationale")} for c in source]
        effort = worker_effort(charter, "board", base_effort)

        def one_board(slot: int, _round=board_round, _props=proposals, _eff=effort):
            rng = random.Random(seed_base + 7919 * _round + slot)
            visible = select_visible_peers(_props, slot, charter, rng)
            prompt = render_charter_board_prompt(task, visible, charter)
            return one_call(prompt, seed_base + 100 * _round + slot,
                            f"board{_round}", slot, _eff)

        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            rounds_history.append(list(pool.map(one_board, range(WORKERS))))

    final = rounds_history[-1]
    final_grid, meta = plurality_vote([c["grid"] for c in final])
    tokens = sum((c["prompt_tokens"] or 0) + (c["completion_tokens"] or 0)
                 for rnd in rounds_history for c in rnd)
    return {
        "problem_id": task.problem_id,
        "charter": charter.as_dict(),
        "collective_correct": final_grid == task.test_output,
        "vote_meta": meta,
        "rounds_run": len(rounds_history) - 1,
        "r1_solo_exact": [c["exact"] for c in r1],
        "final_exact": [c["exact"] for c in final],
        "failed_calls": sum(1 for rnd in rounds_history for c in rnd if c["call_failed"]),
        "parse_errors": sum(1 for rnd in rounds_history for c in rnd
                            if not c["call_failed"] and c["parse_errors"]),
        "calls": sum(len(rnd) for rnd in rounds_history),
        "tokens": tokens,
    }


# --------------------------------------------------------------------------
# the generation loop
# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--generations", type=int, default=10)
    ap.add_argument("--population", type=int, default=12)
    ap.add_argument("--tasks-per-gen", type=int, default=10)
    ap.add_argument("--replicate-seed", type=int, default=41001)
    ap.add_argument("--control", choices=["random_parents"], default=None)
    ap.add_argument("--inventory", default="runs/task066_arc_calibration/window_inventory.json")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default=DEFAULT_EFFORT)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--unit-concurrency", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = pathlib.Path(__file__).resolve().parents[1]
    load_env(root)
    arm = args.control or "selection"
    out_name = args.out or (
        f"runs/task069_charter_evolution/{args.mode}_{arm}_seed{args.replicate_seed}")
    out_dir = root / out_name
    out_dir.mkdir(parents=True, exist_ok=True)

    pool_ids, held_out = split_inventory(root, args.inventory)
    tasks_by_id = {t.problem_id: t for t in load_arc_tasks("evaluation")}
    (out_dir / "split.json").write_text(json.dumps(
        {"split_seed": SPLIT_SEED, "eval_pool": pool_ids, "held_out": held_out}, indent=2))

    model = (FakeModel() if args.mode == "fake"
             else LiveModel(args.model, args.max_tokens))
    genomes = initial_population(args.replicate_seed, args.population)
    started = time.time()
    gens_path = out_dir / "generations.jsonl"
    calls_path = out_dir / "calls.jsonl"
    gens_path.write_text("")
    calls_path.write_text("")

    manifest = {
        "protocol_version": CHARTER_PROTOCOL_VERSION,
        "mode": args.mode, "arm": arm, "model": args.model, "effort": args.effort,
        "population": args.population, "generations": args.generations,
        "tasks_per_gen": args.tasks_per_gen, "replicate_seed": args.replicate_seed,
        "split_seed": SPLIT_SEED, "workers": WORKERS,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    fitness_history = []
    for gen in range(args.generations):
        gen_rng = random.Random(args.replicate_seed + 31 * gen)
        sample_ids = gen_rng.sample(pool_ids, min(args.tasks_per_gen, len(pool_ids)))
        sample = [tasks_by_id[i] for i in sample_ids]
        calls_log: list[dict] = []
        charters = [Charter.from_dict(g) for g in genomes]

        jobs = [(ci, charter, ti, task)
                for ci, charter in enumerate(charters)
                for ti, task in enumerate(sample)]

        def run_job(job):
            ci, charter, ti, task = job
            seed_base = (args.replicate_seed * 1000 + gen) * 100_000 + ci * 1000 + ti * 40
            return ci, run_charter_task(
                model, task, charter, seed_base=seed_base,
                base_effort=args.effort, calls_log=calls_log,
                live=args.mode == "live")

        with ThreadPoolExecutor(max_workers=args.unit_concurrency) as pool:
            results = list(pool.map(run_job, jobs))

        per_charter: dict[int, list[dict]] = {i: [] for i in range(len(charters))}
        for ci, unit in results:
            per_charter[ci].append(unit)

        # reconciliation guard: every budgeted call must be logged
        expected = sum(calls_per_task(c) for c in charters) * len(sample)
        logged = len(calls_log)
        reconciled = expected == logged

        fitnesses, charter_rows = [], []
        for ci, charter in enumerate(charters):
            units = per_charter[ci]
            mean_exact = sum(u["collective_correct"] for u in units) / len(units)
            mean_tokens = sum(u["tokens"] for u in units) / len(units)
            fit = charter_fitness(mean_exact, mean_tokens)
            fitnesses.append(fit)
            charter_rows.append({
                "charter": charter.as_dict(),
                "phenotype": canonical_phenotype(charter),
                "mean_exact": round(mean_exact, 4),
                "mean_tokens_per_task": round(mean_tokens, 1),
                "fitness": round(fit, 4),
                "failed_calls": sum(u["failed_calls"] for u in units),
                "parse_errors": sum(u["parse_errors"] for u in units),
            })

        ranks_sorted = sorted(range(len(fitnesses)),
                              key=lambda i: fitnesses[i], reverse=True)
        ranks = [0] * len(fitnesses)
        for position, index in enumerate(ranks_sorted):
            ranks[index] = position

        next_genomes = construct_next_generation(
            ConstructorInput(genomes=genomes, ranks=ranks),
            seed=args.replicate_seed + 97 * (gen + 1), control=args.control)

        gen_record = {
            "generation": gen, "task_sample": sample_ids,
            "charters": charter_rows,
            "mean_fitness": round(sum(fitnesses) / len(fitnesses), 4),
            "max_fitness": round(max(fitnesses), 4),
            "fitness_spread": round(max(fitnesses) - min(fitnesses), 4),
            "reconciliation": {"expected_calls": expected, "logged_calls": logged,
                               "ok": reconciled},
            "price": price_bookkeeping(genomes, fitnesses, next_genomes),
        }
        with gens_path.open("a") as handle:
            handle.write(json.dumps(gen_record) + "\n")
        with calls_path.open("a") as handle:
            for record in calls_log:
                handle.write(json.dumps(record) + "\n")
        fitness_history.append(gen_record["mean_fitness"])
        flag = "" if reconciled else "  !! RECONCILIATION FAILURE — DO NOT INTERPRET"
        print(f"gen {gen}  mean_fit={gen_record['mean_fitness']:.3f} "
              f"max={gen_record['max_fitness']:.3f} "
              f"spread={gen_record['fitness_spread']:.3f}  "
              f"calls={logged}  {(time.time()-started)/60:.1f}m{flag}", flush=True)
        if not reconciled:
            print("stopping: reconciliation failed", flush=True)
            break
        genomes = next_genomes

    total_tokens = 0
    for line in calls_path.read_text().splitlines():
        rec = json.loads(line)
        total_tokens += (rec.get("prompt_tokens") or 0) + (rec.get("completion_tokens") or 0)
    summary = {
        **manifest,
        "generations_completed": len(fitness_history),
        "mean_fitness_by_generation": fitness_history,
        "total_tokens": total_tokens,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

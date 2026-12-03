"""Exploratory A3 runner: evolve group structure under a fixed call budget.

One process runs BOTH arms of one replicate seed in lockstep (selection and the
random-parent control), because they share the generation's blind pools:

  per generation
    1. for every evolution task x replicate: draw ONE pool of BUDGET blind proposals
    2. evaluate every rule-set of both arms on every pool (common random numbers);
       a rule-set with p proposers reads the pool's first p proposals and spends
       BUDGET - p deliberator calls; pure sampling (p = BUDGET) costs nothing extra
    3. rank by POOLED accuracy over every evaluation that genotype has ever had in
       this arm (fitness memory), distinct genotypes first; the constructor sees
       genomes and ranks only
  --mode fake   offline, deterministic, no network
  --mode live   OpenRouter; transport failures retried once and flagged
"""
from __future__ import annotations
from copy import deepcopy
import math

import argparse, hashlib, json, os, pathlib, random, sys, threading, time, zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from evo_blackboard.benchmarks.arc_agi import ArcTask, load_arc_tasks, score_arc_response
from evo_blackboard.experiments.group_structure import (
    BUDGET, PROTOCOL_VERSION, ConstructorInput, Structure, allele_frequencies,
    construct_next_generation, deliberator_schema, final_answer, genotype_key,
    initial_population, proposer_schema, render_deliberator_prompt, render_proposer_prompt,
    select_visible, visible_count)
from evo_blackboard.experiments.local_settings import (
    add_local_settings_arguments, check_local_sampling, local_model_options, validate_local_settings)
from scripts.charter_evolution_arc import load_env

LOCK = threading.Lock()
DEFAULT_MODEL = "openai/gpt-5.6-luna"
DEFAULT_EFFORT = "medium"
ARMS = ("selection", "random_parents")
FAILED_CALL_ABORT_RATE = 0.10


class LiveModel:
    def __init__(self, model_tag: str, max_tokens: int, provider: dict | None = None,
                 temperature: float = 0.0, top_p: float = 1.0, endpoint: str | None = None,
                 api_key_env: str | None = None, extra_body: dict | None = None,
                 allow_temperature_zero: bool = False,
                 local_serving_manifest: str | pathlib.Path | None = None,
                 batch: dict | None = None) -> None:
        # temperature/top_p: opt-in (A16 screen) for open models, which honor them; OpenAI reasoning models sample
        # at their own fixed temperature. endpoint/api_key_env/extra_body: opt-in (A16) for a local OpenAI-compatible
        # server such as vLLM. batch: opt-in (A30) for OpenRouter's Batch API, e.g. {"provider": "anthropic"}: the
        # same requests, sent in batches at about half price and answered within 24 hours. The defaults are the
        # values every earlier run sent. EVO_HTTP_TIMEOUT (seconds), opt-in for local servers: how long one call may
        # take before the client gives up; a long thinking answer on a busy GPU can pass the default 900.
        from evo_blackboard.agents.local_model import OpenAICompatibleAPIClient
        self.local_serving = validate_local_settings(model=model_tag, endpoint=endpoint,
            temperature=temperature, top_p=top_p, allow_zero=allow_temperature_zero,
            extra_body=extra_body, serving_manifest=local_serving_manifest)
        timeout = float(os.environ.get("EVO_HTTP_TIMEOUT") or 900)
        if batch:
            from evo_blackboard.agents.batch_client import BatchAPIClient
            self.client = BatchAPIClient(
                endpoint=endpoint or "https://openrouter.ai/api/v1/chat/completions",
                timeout=timeout, api_key_env=api_key_env or "OPENROUTER_API_KEY", **batch)
        else:
            self.client = OpenAICompatibleAPIClient(
                endpoint=endpoint or "https://openrouter.ai/api/v1/chat/completions",
                timeout=timeout, api_key_env=api_key_env or "OPENROUTER_API_KEY")
        self.model_tag, self.max_tokens, self.provider = model_tag, max_tokens, provider
        self.temperature, self.top_p, self.extra_body = temperature, top_p, deepcopy(extra_body)

    def complete(self, task: ArcTask, prompt: str, seed: int, schema: dict, effort: str):
        extra = {"provider_routing": self.provider} if self.provider else {}
        if self.extra_body:
            extra["extra_body"] = self.extra_body
        c = self.client.complete_response(
            prompt, model_tag=self.model_tag, temperature=self.temperature, top_p=self.top_p, seed=seed,
            num_predict=self.max_tokens, response_format=schema, reasoning_effort=effort, **extra)
        return c.text, c.prompt_tokens or 0, c.completion_tokens or 0


def check_local_sampling(endpoint: str | None, temperature: float, allow_zero: bool) -> None:
    """A16 guard: a local open model at temperature 0 decodes greedily, so a group's independent answers become
    near-copies and neither voting nor a board has anything to aggregate. OpenAI reasoning models ignore the setting,
    which is why every earlier run could send 0. Applies only to runs with --endpoint; override deliberately with
    --allow-temperature-zero."""
    if endpoint and temperature == 0.0 and not allow_zero:
        raise SystemExit("refusing a local-server run at temperature 0: open models obey it and give near-identical "
                         "answers; pass --temperature 1.0 (the A16 setting), or --allow-temperature-zero to insist")


class FakeModel:
    """Deterministic offline stand-in. Deliberators do better the more proposals they
    can see, so the machinery has a gradient to climb. No claim of realism."""
    def complete(self, task: ArcTask, prompt: str, seed: int, schema: dict, effort: str):
        digest = hashlib.sha256(task.problem_id.encode()).digest()
        p = 0.15 + (digest[0] / 255) * 0.5
        p = min(0.95, p + 0.05 * prompt.count("## Proposal "))
        rng = random.Random((seed * 2654435761) % (2 ** 31))
        grid = [list(r) for r in task.test_output]
        if rng.random() >= p:
            grid[0][0] = (grid[0][0] + 1 + seed % 3) % 10
        payload: dict[str, Any] = {"output": grid}
        if "rationale" in schema.get("properties", {}) or "rationale" in json.dumps(schema):
            payload["rationale"] = f"fake rationale {seed % 7}"
        if "confidence" in json.dumps(schema):
            payload["confidence"] = ("low", "medium", "high")[seed % 3]
        return json.dumps(payload), 500, 50


def _field(text: str, key: str):
    try:
        v = json.loads(text.strip()).get(key)
        return v if isinstance(v, str) else None
    except (ValueError, AttributeError):
        return None


def stable_seed(*parts: Any) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


def one_call(model, task: ArcTask, prompt: str, schema: dict, effort: str, seed: int,
             meta: dict[str, Any], calls_log: list[dict], retries: int = 1, attempt: int = 0) -> dict:
    rec = {**meta, "problem_id": task.problem_id, "seed": seed, "attempt": attempt}
    try:
        text, p, c = model.complete(task, prompt, seed, schema, effort)
    except Exception as exc:  # noqa: BLE001 - one bad call must not end the run
        rec.update(call_failed=True, error=f"{type(exc).__name__}: {exc}"[:200], grid=None, exact=False,
                   parse_errors=["call failed"], rationale=None, confidence=None,
                   prompt_tokens=0, completion_tokens=0)
        if attempt < retries:
            rec["is_retry_source"] = True
            with LOCK:
                calls_log.append(rec)
            return one_call(model, task, prompt, schema, effort, seed + 50_021 * (attempt + 1),
                            meta, calls_log, retries, attempt + 1)
    else:
        s = score_arc_response(task, text)
        rec.update(call_failed=False, grid=s.grid,
                   exact=bool(s.verification_result.is_semantically_correct),
                   parse_errors=s.validation_report.errors, rationale=_field(text, "rationale"),
                   confidence=_field(text, "confidence"), prompt_tokens=p, completion_tokens=c)
    with LOCK:
        calls_log.append(rec)
    return rec


def run_phase(model, fn, jobs, concurrency: int, calls: list, defer_waves: bool = False) -> dict:
    """Run one phase's jobs and return {job: record}. Default: a thread pool of blocking calls, as always.
    Opt-in (--defer-waves, A30, Batch API with an answer cache): first queue every call of the phase from this one
    thread and wait for the batches, then run the usual pool, which now finds every answer in the cache. The calls are
    the same; what changes is that a whole phase goes out as one wave however large it is, without a thread per call."""
    client = getattr(model, "client", None)
    if defer_waves and hasattr(client, "wait_deferred") and getattr(client, "cache", None):
        from evo_blackboard.agents.batch_client import Deferred
        with LOCK: kept = len(calls)
        client.defer = True; queued = 0
        try:
            for j in jobs:
                try:
                    fn(j)
                except Deferred:
                    queued += 1
        finally:
            client.defer = False
        with LOCK: del calls[kept:]   # records of this pass (answers already in the cache) are made again below
        print(f"[{time.strftime('%H:%M:%S')}] queued {queued} of {len(jobs)} calls as one wave; waiting for the batches", flush=True)
        print(f"[{time.strftime('%H:%M:%S')}] wave back: {client.wait_deferred()}", flush=True)
    with ThreadPoolExecutor(concurrency) as ex:
        return dict(ex.map(fn, jobs))


def queue_pools_ahead(model, tasks: list[ArcTask], reps: int, *, seed: int, stages: list[str], effort: str,
                      pool_size: int = BUDGET) -> int:
    """Opt-in (--defer-waves, A30): queue the proposal pools of several generations as one wave. A pool depends only on
    the tasks, the seed and the generation, never on the population, so the pools of every generation can be asked for
    before the first generation is scored. The calls are draw_pools' own, argument for argument; draw_pools later finds
    each one in flight or in the cache and sends nothing. Returns the number of calls queued."""
    client = getattr(model, "client", None)
    if not (hasattr(client, "wait_deferred") and getattr(client, "cache", None)):
        return 0
    from evo_blackboard.agents.batch_client import Deferred
    client.defer = True; queued = 0; scratch: list[dict] = []
    try:
        for stage in stages:
            for t in tasks:
                for r in range(reps):
                    for slot in range(pool_size):
                        try:
                            one_call(model, t, render_proposer_prompt(t), proposer_schema(t), effort,
                                     stable_seed("pool", seed, stage, t.problem_id, r, slot),
                                     {"phase": "propose", "stage": stage, "rep": r, "slot": slot}, scratch)
                        except Deferred:
                            queued += 1
    finally:
        client.defer = False
    return queued


class ScaledStructure:
    """Opt-in (--agents N, A13): the genome is unchanged, and its proposer allele is read as tenths of the group,
    rounded half up, so at N = 25 the alleles 10, 8, 6, 5, 4, 2 give 25, 20, 15, 13, 10, 5 proposers and the rest
    deliberate. Duck-typed for final_answer, select_visible and the board renderers. N = 10 never builds one."""
    def __init__(self, s: Structure, agents: int) -> None:
        self.base, self.agents = s, agents
        self.proposers, self.read_scope, self.final_vote = s.proposers, s.read_scope, s.final_vote
        self.post_content, self.adopt_policy = s.post_content, s.adopt_policy
        self.n_proposers = int(math.floor(int(s.proposers) * agents / BUDGET + 0.5))
        self.n_deliberators = agents - self.n_proposers

    def as_dict(self) -> dict[str, str]:
        return self.base.as_dict()


def sized(s: Structure, agents: int):
    return s if agents == BUDGET else ScaledStructure(s, agents)


def bank_pool(bank: dict[str, list[dict]], task: ArcTask, size: int, *, seed: int, stage: str, rep: int) -> list[dict]:
    """Opt-in (--proposal-bank): one pool drawn from the model's answers already on file for this task, in place of
    `size` new calls. A seeded draw without replacement; the records have the fields a proposer call's record has,
    with no tokens, and say which banked answers they are."""
    answers = bank.get(task.problem_id) or []
    if len(answers) < size:
        raise SystemExit(f"{task.problem_id}: {len(answers)} banked answers, {size} needed for a pool")
    picks = random.Random(stable_seed("bankpool", seed, stage, task.problem_id, rep)).sample(answers, size)
    return [{"phase": "propose", "stage": stage, "rep": rep, "slot": slot, "problem_id": task.problem_id, "seed": q["seed"],
             "attempt": 0, "call_failed": False, "grid": q["grid"], "exact": bool(q["exact"]), "parse_errors": [],
             "rationale": q.get("rationale"), "confidence": q.get("confidence"), "prompt_tokens": 0, "completion_tokens": 0,
             "from_bank": q["source"]} for slot, q in enumerate(picks)]


def load_proposal_bank(folder: pathlib.Path) -> dict[str, list[dict]]:
    """bank.jsonl (or bank.jsonl.gz) as scripts/cerberos/bank.py writes it: one banked answer a line."""
    from scripts.cerberos.bank import bank_lines
    bank: dict[str, list[dict]] = defaultdict(list)
    with bank_lines(folder) as lines:
        for line in lines:
            q = json.loads(line); bank[q["problem_id"]].append(q)
    return bank


def draw_pools(model, tasks: list[ArcTask], reps: int, *, seed: int, stage: str, effort: str,
               calls_log: list[dict], concurrency: int, pool_size: int = BUDGET,
               defer_waves: bool = False, bank: dict[str, list[dict]] | None = None) -> dict[tuple[str, int], list[dict]]:
    if bank is not None:
        pools = {(t.problem_id, r): bank_pool(bank, t, pool_size, seed=seed, stage=stage, rep=r) for t in tasks for r in range(reps)}
        with LOCK:
            calls_log.extend(c for pool in pools.values() for c in pool)
        return pools
    jobs = [(t, r, slot) for t in tasks for r in range(reps) for slot in range(pool_size)]

    def run(job):
        t, r, slot = job
        return (t.problem_id, r, slot), one_call(
            model, t, render_proposer_prompt(t), proposer_schema(t), effort,
            stable_seed("pool", seed, stage, t.problem_id, r, slot),
            {"phase": "propose", "stage": stage, "rep": r, "slot": slot}, calls_log)

    done = run_phase(model, run, jobs, concurrency, calls_log, defer_waves)
    return {(t.problem_id, r): [done[(t.problem_id, r, s)] for s in range(pool_size)]
            for t in tasks for r in range(reps)}


def evaluate(model, tasks_by_id: dict[str, ArcTask], pools: dict[tuple[str, int], list[dict]],
             entries: list[tuple[str, int, dict[str, str]]], *, seed: int, stage: str, effort: str,
             calls_log: list[dict], concurrency: int, agents: int = BUDGET, defer_waves: bool = False) -> list[dict]:
    """entries: (arm, index, genome). Every entry is evaluated on every pool."""
    jobs = []
    for arm, ci, genome in entries:
        s = sized(Structure.from_dict(genome), agents)
        for (pid, r) in pools:
            for j in range(s.n_deliberators):
                jobs.append((arm, ci, pid, r, j))
    structures = {(arm, ci): sized(Structure.from_dict(g), agents) for arm, ci, g in entries}

    def run(job):
        arm, ci, pid, r, j = job
        s = structures[(arm, ci)]
        t = tasks_by_id[pid]
        props = [{"slot": c["slot"], "grid": c["grid"], "rationale": c.get("rationale"),
                  "confidence": c.get("confidence")} for c in pools[(pid, r)]]
        visible = select_visible(props, s, random.Random(stable_seed("vis", seed, stage, arm, ci, pid, r, j)))
        rec = one_call(model, t, render_deliberator_prompt(t, visible, s), deliberator_schema(t, s), effort,
                       stable_seed("delib", seed, stage, arm, ci, pid, r, j),
                       {"phase": "deliberate", "stage": stage, "arm": arm, "index": ci, "rep": r, "slot": j,
                        "genome": s.as_dict(), "visible_slots": [v["slot"] for v in visible]}, calls_log)
        return job, rec

    done = run_phase(model, run, jobs, concurrency, calls_log, defer_waves)
    rows = []
    for arm, ci, genome in entries:
        s = structures[(arm, ci)]
        for (pid, r), pool in pools.items():
            delib = [done[(arm, ci, pid, r, j)] for j in range(s.n_deliberators)]
            grid, meta = final_answer(s, [c["grid"] for c in pool], [c["grid"] for c in delib])
            rows.append({"stage": stage, "arm": arm, "index": ci, "genome": s.as_dict(),
                         "genotype": genotype_key(genome), "problem_id": pid, "rep": r,
                         "correct": grid == tasks_by_id[pid].test_output, "vote_meta": meta,
                         "k_pool": sum(c["exact"] for c in pool[: s.n_proposers]),
                         "deliberator_calls": len(delib), "visible": visible_count(s) if delib else 0,
                         "failed_calls": sum(c["call_failed"] for c in delib),
                         "parse_errors": sum(1 for c in delib if not c["call_failed"] and c["parse_errors"]),
                         "tokens": sum(c["prompt_tokens"] + c["completion_tokens"] for c in delib)})
    return rows


def ranks_from_memory(genomes: list[dict[str, str]], memory: dict[str, list[bool]]) -> tuple[list[int], list[dict]]:
    """Pooled accuracy over every evaluation of the genotype in this arm; distinct genotypes
    are ranked first so four copies of one leader cannot fill the elite slots."""
    stats = []
    for i, g in enumerate(genomes):
        m = memory[genotype_key(g)]
        stats.append({"index": i, "genotype": genotype_key(g), "pooled_n": len(m),
                      "pooled_accuracy": sum(m) / len(m) if m else 0.0})
    order = sorted(stats, key=lambda s: (-s["pooled_accuracy"], -s["pooled_n"], s["index"]))
    seen, first, rest = set(), [], []
    for s in order:
        (rest if s["genotype"] in seen else first).append(s)
        seen.add(s["genotype"])
    ranks = [0] * len(genomes)
    for position, s in enumerate(first + rest):
        ranks[s["index"]] = position
    return ranks, stats


def ranks_current_generation(genomes: list[dict[str, str]], memory: dict[str, list[bool]],
                             gen_rows: list[dict]) -> tuple[list[int], list[dict]]:
    """Opt-in (--ranking current_generation, A11): every member ranked by its genotype's accuracy on THIS
    generation's shared pools only (all copies of the genotype pooled), so every genotype is compared on the same
    tasks; ties go to the genotype with more evaluations in memory (the incumbent), then index. Pooled memory is
    still recorded but not used for ranking, which removes the cross-generation pool-difficulty advantage of new
    genotypes that are scored on a single generation."""
    cur: dict[str, list[bool]] = {}
    for r in gen_rows:
        cur.setdefault(r["genotype"], []).append(bool(r["correct"]))
    stats = []
    for i, g in enumerate(genomes):
        k = genotype_key(g); m = memory[k]; c = cur.get(k, [])
        stats.append({"index": i, "genotype": k, "pooled_n": len(m), "pooled_accuracy": sum(m) / len(m) if m else 0.0,
                      "current_accuracy": sum(c) / len(c) if c else 0.0})
    order = sorted(stats, key=lambda s: (-s["current_accuracy"], -s["pooled_n"], s["index"]))
    ranks = [0] * len(genomes)
    for position, s in enumerate(order):
        ranks[s["index"]] = position
    return ranks, stats


def ranks_fitness_only(genomes: list[dict[str, str]], memory: dict[str, list[bool]]) -> tuple[list[int], list[dict]]:
    """Opt-in (--ranking fitness_only, A7/A10): every member ranked by its genotype's pooled accuracy, ties by number
    of evaluations, then index. No distinct-genotype preference, so copies of one leader can fill the elite slots
    and a single canonical genotype (pure voting) is not limited to one slot."""
    stats = []
    for i, g in enumerate(genomes):
        m = memory[genotype_key(g)]
        stats.append({"index": i, "genotype": genotype_key(g), "pooled_n": len(m),
                      "pooled_accuracy": sum(m) / len(m) if m else 0.0})
    order = sorted(stats, key=lambda s: (-s["pooled_accuracy"], -s["pooled_n"], s["index"]))
    ranks = [0] * len(genomes)
    for position, s in enumerate(order):
        ranks[s["index"]] = position
    return ranks, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--replicate-seed", type=int, required=True)
    ap.add_argument("--generations", type=int, default=8)
    ap.add_argument("--population", type=int, default=12)
    ap.add_argument("--reps-per-task", type=int, default=2)
    ap.add_argument("--split", default="runs/a2_replicates/split_12.json")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default=DEFAULT_EFFORT)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--call-concurrency", type=int, default=40)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--provider-json", default=None,
                    help='OpenRouter provider preferences as JSON, e.g. {"order":["deepinfra"],"allow_fallbacks":false}')
    ap.add_argument("--endpoint", default=None, help="A16 opt-in: an OpenAI-compatible chat-completions URL (default OpenRouter)")
    ap.add_argument("--api-key-env", default=None, help="A16 opt-in: environment variable holding the key (default OPENROUTER_API_KEY)")
    ap.add_argument("--extra-body-json", default=None, help="A16 opt-in: extra request fields as JSON; null removes a field")
    ap.add_argument("--temperature", type=float, default=0.0, help="A16 opt-in: sampling temperature (default 0.0, as every earlier run)")
    add_local_settings_arguments(ap)
    ap.add_argument("--batch-json", default=None,
                    help='A30 opt-in: send calls through OpenRouter\'s Batch API, e.g. {"provider":"anthropic"} (default: synchronous calls)')
    ap.add_argument("--proposal-bank", default=None,
                    help="opt-in: a folder written by scripts/cerberos/bank.py; pools are drawn from the model's answers "
                         "on file instead of new calls, so only the deliberators are called")
    ap.add_argument("--defer-waves", action="store_true",
                    help="A30 opt-in (Batch API with a cache): queue every generation's pools at the start and each phase as one wave (default: off)")
    ap.add_argument("--initial", choices=["default", "voters"], default="default",
                    help="generation-0 population; voters = all pure-voting groups (A7)")
    ap.add_argument("--ranking", choices=["distinct_first", "fitness_only", "current_generation"], default="distinct_first",
                    help="elite ranking; default = distinct genotypes first (unchanged)")
    ap.add_argument("--data-root", default=None, help="e.g. data/arc_agi_2 (ARC-AGI-2 evaluation items)")
    ap.add_argument("--agents", type=int, default=BUDGET, help="calls per group per task (default 10, unchanged)")
    args = ap.parse_args()
    local, local_serving = local_model_options(args)

    root = pathlib.Path(__file__).resolve().parents[1]
    load_env(root)
    out = root / args.out
    out.mkdir(parents=True, exist_ok=True)
    pool_ids = json.loads((root / args.split).read_text())["evolution_pool"]
    by_id = {t.problem_id: t for t in load_arc_tasks("evaluation", data_root=(root / args.data_root) if args.data_root else None)}
    tasks = [by_id[i] for i in pool_ids]
    provider = json.loads(args.provider_json) if args.provider_json else None
    if args.batch_json:
        local["batch"] = json.loads(args.batch_json)
    model = FakeModel() if args.mode == "fake" else LiveModel(args.model, args.max_tokens, provider, args.temperature, 1.0, **local)
    paths = {k: out / f"{k}.jsonl" for k in ("generations", "calls", "evals", "pools")}
    manifest = {"protocol_version": PROTOCOL_VERSION, "mode": args.mode, "model": args.model,
                "effort": args.effort, "budget_calls": args.agents, "population": args.population,
                "generations": args.generations, "reps_per_task": args.reps_per_task,
                "tasks": pool_ids, "replicate_seed": args.replicate_seed, "arms": list(ARMS),
                "fitness": "pooled accuracy over all evaluations of the genotype in the arm; no token penalty"}
    if local_serving:
        manifest["local_serving"] = local_serving
    if args.allow_temperature_zero:
        manifest["allow_temperature_zero"] = True
    if args.initial != "default":
        manifest["initial"] = args.initial
    if args.ranking != "distinct_first":
        manifest["ranking"] = args.ranking
    if args.data_root:
        manifest["data_root"] = args.data_root
    if args.agents != BUDGET:
        manifest["agents"] = args.agents
    rank_fn = ranks_fitness_only if args.ranking == "fitness_only" else ranks_from_memory
    if args.provider_json:
        manifest["provider"] = json.loads(args.provider_json)
    if args.temperature != 0.0:
        manifest["temperature"] = args.temperature
    for k in ("endpoint", "api_key_env"):
        if getattr(args, k):
            manifest[k] = getattr(args, k)
    if args.extra_body_json:
        manifest["extra_body"] = json.loads(args.extra_body_json)
    if args.batch_json:
        manifest["batch"] = json.loads(args.batch_json)
    bank = None
    if args.proposal_bank:
        bank = load_proposal_bank(root / args.proposal_bank)
        manifest["proposal_bank"] = {"folder": args.proposal_bank, "answers_on_these_tasks": {t.problem_id: len(bank.get(t.problem_id, [])) for t in tasks}}
    if args.defer_waves:
        manifest["defer_waves"] = True
    populations = {arm: initial_population(args.replicate_seed, args.population, start=args.initial) for arm in ARMS}
    memory: dict[str, dict[str, list[bool]]] = {arm: defaultdict(list) for arm in ARMS}
    start_gen = 0
    if args.resume and paths["generations"].exists():
        for line in paths["generations"].read_text().splitlines():
            rec = json.loads(line)
            start_gen = rec["generation"] + 1
            populations = {arm: rec["arms"][arm]["next_genomes"] for arm in ARMS}
        for line in paths["evals"].read_text().splitlines():
            e = json.loads(line)
            if e["generation"] < start_gen:
                memory[e["arm"]][e["genotype"]].append(bool(e["correct"]))
        # drop any partial generation's rows so logs stay reconcilable
        for k in ("calls", "evals", "pools"):
            kept = [l for l in paths[k].read_text().splitlines() if json.loads(l)["generation"] < start_gen]
            paths[k].write_text("".join(x + "\n" for x in kept))
        print(f"resuming at generation {start_gen}", flush=True)
    else:
        for p in paths.values():
            p.write_text("")
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    started = time.time()
    if args.defer_waves and args.mode == "live" and bank is None:
        n = queue_pools_ahead(model, tasks, args.reps_per_task, seed=args.replicate_seed, effort=args.effort,
                              stages=[f"g{g}" for g in range(start_gen, args.generations)], pool_size=args.agents)
        print(f"queued {n} pool calls for generations {start_gen} to {args.generations - 1} as one wave", flush=True)

    for gen in range(start_gen, args.generations):
        calls_log: list[dict] = []
        stage = f"g{gen}"
        pools = draw_pools(model, tasks, args.reps_per_task, seed=args.replicate_seed, stage=stage,
                           effort=args.effort, calls_log=calls_log, concurrency=args.call_concurrency, pool_size=args.agents,
                           defer_waves=args.defer_waves, bank=bank)
        entries = [(arm, i, g) for arm in ARMS for i, g in enumerate(populations[arm])]
        rows = evaluate(model, by_id, pools, entries, seed=args.replicate_seed, stage=stage,
                        effort=args.effort, calls_log=calls_log, concurrency=args.call_concurrency, agents=args.agents,
                        defer_waves=args.defer_waves)
        counted = [c for c in calls_log if not c.get("is_retry_source")]
        expected = len(pools) * args.agents + sum(r["deliberator_calls"] for r in rows)
        failed = sum(c["call_failed"] for c in counted)
        reconciled = expected == len(counted)
        gen_rec: dict[str, Any] = {"generation": gen, "pools": len(pools),
            "reconciliation": {"expected_calls": expected, "logged_calls": len(counted), "ok": reconciled,
                               "failed_calls": failed, "retried_calls": len(calls_log) - len(counted)},
            "pool_blind_worker_accuracy": round(sum(c["exact"] for p in pools.values() for c in p) / (len(pools) * args.agents), 4),
            "arms": {}}
        for arm in ARMS:
            arm_rows = [r for r in rows if r["arm"] == arm]
            for r in arm_rows:
                memory[arm][r["genotype"]].append(bool(r["correct"]))
            ranks, stats = (ranks_current_generation(populations[arm], memory[arm], arm_rows)
                            if args.ranking == "current_generation" else rank_fn(populations[arm], memory[arm]))
            per = []
            for i, g in enumerate(populations[arm]):
                mine = [r for r in arm_rows if r["index"] == i]
                per.append({"genome": g, "genotype": genotype_key(g), "rank": ranks[i],
                            "gen_accuracy": round(sum(r["correct"] for r in mine) / len(mine), 4),
                            "gen_n": len(mine), "pooled_accuracy": round(stats[i]["pooled_accuracy"], 4),
                            "pooled_n": stats[i]["pooled_n"],
                            "mean_tokens": round(sum(r["tokens"] for r in mine) / len(mine), 1)})
            nxt = (construct_next_generation(ConstructorInput(populations[arm], ranks),
                                             seed=stable_seed("constructor", args.replicate_seed, arm, gen),
                                             control=None if arm == "selection" else "random_parents")
                   if gen + 1 < args.generations else populations[arm])
            gen_rec["arms"][arm] = {"mean_accuracy": round(sum(r["correct"] for r in arm_rows) / len(arm_rows), 4),
                                    "rules": per, "allele_frequencies": allele_frequencies(populations[arm]),
                                    "next_genomes": nxt}
        gen_rec["gap_selection_minus_control"] = round(
            gen_rec["arms"]["selection"]["mean_accuracy"] - gen_rec["arms"]["random_parents"]["mean_accuracy"], 4)
        with paths["generations"].open("a") as h:
            h.write(json.dumps(gen_rec) + "\n")
        for key, items in (("calls", calls_log), ("evals", rows),
                           ("pools", [{"problem_id": pid, "rep": r, "proposals": p} for (pid, r), p in pools.items()])):
            with paths[key].open("a") as h:
                for it in items:
                    h.write(json.dumps({"generation": gen, **it}) + "\n")
        flag = "" if reconciled else "  !! RECONCILIATION FAILURE"
        print(f"gen {gen}  sel={gen_rec['arms']['selection']['mean_accuracy']:.3f} "
              f"ctl={gen_rec['arms']['random_parents']['mean_accuracy']:.3f} gap={gen_rec['gap_selection_minus_control']:+.3f} "
              f"blind={gen_rec['pool_blind_worker_accuracy']:.3f} calls={len(counted)} failed={failed} "
              f"{(time.time() - started) / 60:.1f}m{flag}", flush=True)
        if not reconciled:
            print("stopping: reconciliation failed", flush=True); break
        if failed / max(1, len(counted)) > FAILED_CALL_ABORT_RATE:
            print("stopping: RUN NOT INTERPRETABLE (failed-call rate above 10 percent)", flush=True); break
        populations = {arm: gen_rec["arms"][arm]["next_genomes"] for arm in ARMS}

    tokens = cost_in = cost_out = 0
    for line in paths["calls"].read_text().splitlines():
        c = json.loads(line); cost_in += c.get("prompt_tokens") or 0; cost_out += c.get("completion_tokens") or 0
    summary = {**manifest, "generations_completed": sum(1 for _ in paths["generations"].read_text().splitlines()),
               "prompt_tokens": cost_in, "completion_tokens": cost_out,
               "cost_usd_at_luna_list_price": round(cost_in / 1e6 * 0.20 + cost_out / 1e6 * 1.20, 2),
               "elapsed_seconds": round(time.time() - started, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

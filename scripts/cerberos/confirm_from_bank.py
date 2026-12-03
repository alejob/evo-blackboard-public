"""Confirmation pools drawn from a model's answer bank: the plain board with reasons and confidence, on pools of
banked answers, so that only the deliberators are called.

A10's cell rule reads each candidate task's board premium over voting from at least 5 pools (curve plus confirmation
pools), and the curves give 3. A10 and A30 ran the confirmation pools with fresh proposals; this draws them from the
bank (scripts/cerberos/bank.py) instead. For each task and each of --reps pools: --agents answers drawn at random
from the task's banked answers, without replacement within the pool (seeded); voting is the plurality of all of them;
the first 5 are posted to the plain board (scripts/a23/common.plain_board: 5 deliberators who see every posted answer
with its reasons and confidence and alone vote; the same structure as curve_n's `half_all_prc`).
Rows carry curve_n's keys (k_all, voting, half_all_prc), so scripts/a30/cells.atlas reads them with KEYS_CURVE_N.

  python scripts/cerberos/confirm_from_bank.py --mode live --bank <bank folder> --split scripts/a39/confirm_arc1.json \
      --benchmark arc1 --model <served model name> --endpoint http://<proxy>:9000/v1/chat/completions \
      --api-key-env LOCAL_KEY --temperature 1.0 --extra-body-json '<as in the curves>' --out runs/a39/confirm10_arc1
  --mode fake runs it offline with FakeModel."""
from __future__ import annotations

import argparse, json, pathlib, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import plurality_vote
from scripts.a19.common import LOCK, DurableLog, prepare_out
from scripts.a23.common import GatedModel, plain_board
from scripts.cerberos import bank as bank_mod
from scripts.group_structure_evolution import FakeModel, LiveModel, check_local_sampling, stable_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
N_POSTED = 5


def draw(bank: dict, pid: str, size: int, seed: int, rep: int) -> list[dict]:
    answers = bank.get(pid) or []
    if len(answers) < size:
        raise SystemExit(f"{pid}: {len(answers)} banked answers, {size} needed for a pool")
    return random.Random(stable_seed("bankconfirm", seed, pid, rep)).sample(answers, size)


def pool_row(model, task, answers: list[dict], *, tag: int, rep: int, effort: str, calls: list, parallel: bool) -> dict:
    grids = [q["grid"] for q in answers]
    posted = [{"grid": q["grid"], "rationale": q.get("rationale"), "confidence": q.get("confidence"), "exact": bool(q["exact"])} for q in answers[:N_POSTED]]
    r = plain_board(model, task, posted, (tag, task.problem_id, rep), {"part": "bank_confirm", "rep": rep}, effort, calls, parallel=parallel)
    return {"problem_id": task.problem_id, "rep": rep, "agents": len(answers), "k_all": sum(bool(q["exact"]) for q in answers),
            "voting": plurality_vote(grids)[0] == task.test_output, "half_all_prc": bool(r["board_correct"]),
            "board_failed_calls": r["failed"], "tokens": r["tokens"], "answers": [[q["source"], q["seed"]] for q in answers]}


def run(model, bank: dict, tasks: list, *, reps: int, agents: int, seed: int, tag: int, effort: str = "medium", workers: int = 1,
        calls: list | None = None, rows_log: list | None = None) -> list[dict]:
    calls = [] if calls is None else calls; rows_log = [] if rows_log is None else rows_log
    jobs = [(t, rep) for t in tasks for rep in range(reps)]

    def one(job):
        t, rep = job
        row = pool_row(model, t, draw(bank, t.problem_id, agents, seed, rep), tag=tag, rep=rep, effort=effort, calls=calls, parallel=workers > 1)
        with LOCK:
            rows_log.append(row)
        return row
    if workers > 1:
        with ThreadPoolExecutor(workers) as ex:
            return list(ex.map(one, jobs))
    return [one(j) for j in jobs]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--bank", required=True); ap.add_argument("--split", required=True)
    ap.add_argument("--benchmark", choices=["arc1", "arc2"], required=True)
    ap.add_argument("--reps", type=int, default=10); ap.add_argument("--agents", type=int, default=10)
    ap.add_argument("--seed", type=int, default=139001); ap.add_argument("--tag", type=int, default=139000)
    ap.add_argument("--model", default=None); ap.add_argument("--endpoint", default=None); ap.add_argument("--api-key-env", default="LOCAL_KEY")
    ap.add_argument("--extra-body-json", default=None); ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--allow-temperature-zero", action="store_true")
    ap.add_argument("--effort", default="medium"); ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--call-cap", type=int, default=64); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = prepare_out(ROOT, a.out)
    from scripts.a32.common import arc_tasks
    bank, _ = bank_mod.read(ROOT / a.bank)
    ids = json.loads((ROOT / a.split).read_text())["evolution_pool"]
    arc = arc_tasks()[a.benchmark]
    tasks = [arc[p] for p in ids]
    if a.mode == "live":
        if not (a.model and a.endpoint):
            raise SystemExit("--mode live needs --model and --endpoint")
        check_local_sampling(a.endpoint, a.temperature, a.allow_temperature_zero)
        model = GatedModel(LiveModel(a.model, a.max_tokens, None, a.temperature, 1.0, endpoint=a.endpoint, api_key_env=a.api_key_env,
                                     extra_body=json.loads(a.extra_body_json) if a.extra_body_json else None), a.call_cap)
    else:
        model = FakeModel()
    calls = DurableLog(out / "calls_partial.jsonl"); rows_log = DurableLog(out / "rows_partial.jsonl"); t0 = time.time(); stop = threading.Event()

    def ticker() -> None:
        while not stop.wait(60):
            with LOCK:
                print(f"[{time.strftime('%H:%M:%S')}] {len(rows_log)} of {len(tasks) * a.reps} pools, {len(calls)} call records", flush=True)
    threading.Thread(target=ticker, daemon=True).start()
    print(f"bank confirmation: {len(tasks)} tasks x {a.reps} pools of {a.agents}, mode {a.mode}", flush=True)
    rows = run(model, bank, tasks, reps=a.reps, agents=a.agents, seed=a.seed, tag=a.tag, effort=a.effort,
               workers=a.call_cap if a.mode == "live" else 1, calls=calls, rows_log=rows_log)
    stop.set()
    rows.sort(key=lambda r: (r["problem_id"], r["rep"]))
    counted = [c for c in calls if not c.get("is_retry_source")]
    summ = {"mode": a.mode, "model": a.model, "bank": a.bank, "split": a.split, "benchmark": a.benchmark, "tasks": len(tasks), "reps": a.reps,
            "agents": a.agents, "seed": a.seed, "tag": a.tag, "pools": len(rows), "calls": len(counted),
            "failed_after_retry": sum(c["call_failed"] for c in counted), "retried": len(calls) - len(counted),
            "voting": round(sum(r["voting"] for r in rows) / len(rows), 4), "half_all_prc": round(sum(r["half_all_prc"] for r in rows) / len(rows), 4),
            "elapsed_minutes": round((time.time() - t0) / 60, 1)}
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))
    for log in (calls, rows_log):
        log.close()


if __name__ == "__main__":
    main()

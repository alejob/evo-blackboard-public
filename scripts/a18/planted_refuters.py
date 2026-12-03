"""A18 part 1: refuters on the planted boards (registered in docs/exploratory_a18_refuters_2026-10-02.md).

The boards are A17's exactly: same tasks, versions, k, seeds and posted proposals (rebuilt with A17's code and seed and
checked against A17's committed rows). A17 had 5 deliberators per board. Here the same five non-proposer calls are split
into R refuters and 5 - R deciders (default 2 + 3). Refuters run first; each decider then sees every proposal with
every refuter's verdict attached. The board's answer is the deciders' plurality."""
from __future__ import annotations
import argparse, json, pathlib, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks, plurality_vote
from scripts.a12.curve_n import Sized
from scripts.a17.planted_board import CELLS, N_POSTED, ROOT, build_board, eligible, load_proposals
from scripts.a18.common import decider_job, refuter_job
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import LOCK, FakeModel, LiveModel, stable_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True); ap.add_argument("--model", default="openai/gpt-6-luna")
    ap.add_argument("--versions", nargs="+", choices=["A", "C"], default=["A", "C"])
    ap.add_argument("--boards", type=int, default=3); ap.add_argument("--refuters", type=int, default=2)
    ap.add_argument("--seed", type=int, default=117001, help="A17's seed, so the boards are A17's boards")
    ap.add_argument("--effort", default="medium"); ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--price-in", type=float, default=0.10); ap.add_argument("--price-out", type=float, default=0.50)
    ap.add_argument("--limit-tasks", type=int, default=None); ap.add_argument("--a17-rows", default="docs/a17_data/rows.jsonl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not 1 <= a.refuters <= N_POSTED - 1:
        raise SystemExit("--refuters must be between 1 and 4")
    load_env(ROOT); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    src = {t: s for f, s in CELLS for t in json.loads((ROOT / f"scripts/a10/{f}.json").read_text())["evolution_pool"]}
    a1 = {t.problem_id: t for t in load_arc_tasks("evaluation")}
    a2 = {t.problem_id: t for t in load_arc_tasks("evaluation", data_root=ROOT / "data/arc_agi_2")}
    tasks = {p: (a1 if s == "arc1" else a2)[p] for p, s in src.items()}
    ids = sorted(tasks)[: a.limit_tasks] if a.limit_tasks else sorted(tasks)
    props = load_proposals(set(ids))
    a17 = {(r["version"], r["problem_id"], r["k"], r["board"]): r for r in map(json.loads, open(ROOT / a.a17_rows))}
    boards = []
    for v in a.versions:
        for p in [p for p in ids if eligible(props[p], v)]:
            for k in range(N_POSTED + 1):
                for b in range(a.boards):
                    posted = build_board(props[p], v, k, random.Random(stable_seed("a17board", a.seed, v, p, k, b)))
                    ref = a17.get((v, p, k, b))
                    assert ref is not None and ref["posted_from"] == [[q["source"], q["seed"]] for q in posted], (v, p, k, b)
                    boards.append({"version": v, "problem_id": p, "source": src[p], "k": k, "board": b, "posted": posted})
    s = Sized(N_POSTED, 2 * N_POSTED, "all", "deliberators", "proposal_rationale_confidence", "free")
    R, D = a.refuters, N_POSTED - a.refuters
    model = FakeModel() if a.mode == "fake" else LiveModel(a.model, a.max_tokens, None)
    calls: list[dict] = []; t_start = time.time(); stop = threading.Event()

    def checkpoint():
        with LOCK: snap = list(calls)
        (out / "calls_partial.jsonl").write_text("".join(json.dumps(c) + "\n" for c in snap))
        print(f"[{time.strftime('%H:%M:%S')}] {len(snap)} call records, {sum(c['call_failed'] for c in snap)} failed, "
              f"{round((time.time() - t_start) / 60)} min", flush=True)

    def ticker():
        while not stop.wait(60): checkpoint()
    threading.Thread(target=ticker, daemon=True).start()

    def posted_of(bd):
        return [{"slot": n, "grid": q["grid"], "rationale": q["rationale"], "confidence": q["confidence"]} for n, q in enumerate(bd["posted"])]

    def seed_parts(bd):
        return (a.seed, R, bd["version"], bd["problem_id"], bd["k"], bd["board"])

    def refute(job):
        i, r = job; bd = boards[i]
        meta = {"phase": f"refute_{bd['version']}", "k": bd["k"], "board": bd["board"]}
        return job, refuter_job(model, tasks[bd["problem_id"]], posted_of(bd), r, seed_parts(bd), a.effort, meta, calls)

    with ThreadPoolExecutor(a.concurrency) as ex:
        ref = dict(ex.map(refute, [(i, r) for i in range(len(boards)) for r in range(R)]))

    def decide(job):
        i, j = job; bd = boards[i]
        checks = [[ref[(i, r)][slot] for r in range(R)] for slot in range(N_POSTED)]
        meta = {"phase": f"decide_{bd['version']}", "k": bd["k"], "board": bd["board"]}
        return job, decider_job(model, tasks[bd["problem_id"]], posted_of(bd), checks, s, j, seed_parts(bd), a.effort, meta, calls)

    with ThreadPoolExecutor(a.concurrency) as ex:
        dec = dict(ex.map(decide, [(i, j) for i in range(len(boards)) for j in range(D)]))
    stop.set(); checkpoint()
    rows = []
    for i, bd in enumerate(boards):
        truth = tasks[bd["problem_id"]].test_output
        d = [dec[(i, j)]["grid"] for j in range(D)]
        posted_grids = [q["grid"] for q in bd["posted"]]
        rows.append({"version": bd["version"], "problem_id": bd["problem_id"], "source": bd["source"], "k": bd["k"], "board": bd["board"],
                     "refuters": R, "deciders": D, "posted_exact": [q["exact"] for q in bd["posted"]],
                     "vote_correct": plurality_vote(posted_grids)[0] == truth, "board_correct": plurality_vote(d)[0] == truth,
                     "deciders_correct": [g == truth for g in d], "deciders_failed": [dec[(i, j)]["call_failed"] for j in range(D)],
                     "verdict_fits": [[(ref[(i, r)][slot] or {}).get("fits") for r in range(R)] for slot in range(N_POSTED)]})
    counted = [c for c in calls if not c.get("is_retry_source")]
    length_outs = sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or ""))
    base = sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out
    refs = [c for c in counted if c.get("role") == "refuter"]
    summ = {"model": a.model, "versions": a.versions, "refuters": R, "deciders": D, "boards": len(rows), "seed": a.seed,
            "calls": len(counted), "refuter_calls": len(refs), "refuter_unreadable": sum(1 for c in refs if not c.get("verdicts")),
            "refuter_incomplete": sum(1 for c in refs if c.get("verdicts") and len(c["verdicts"]) < N_POSTED),
            "failed_after_retry": sum(c["call_failed"] for c in counted), "retried": len(calls) - len(counted), "length_outs": length_outs,
            "cost_usd_incl_length_outs": round(base + length_outs * a.max_tokens / 1e6 * a.price_out, 2),
            "elapsed_minutes": round((time.time() - t_start) / 60, 1)}
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

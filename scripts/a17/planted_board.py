"""A17: planted-board test of the board's mechanism (registered in docs/exploratory_a17_planted_board_2026-10-01.md).

For each hill-region task (the 64 tasks of Figure 4) and each k = 0..5, build boards of five posted proposals with
exactly k correct answers, drawn from the model's own earlier proposer-format answers on that task (grid, reasons,
confidence; Luna 6's A10, A12 and A14 call logs). Five deliberators read the board with the designated board's prompt
(read all, reasons and confidence shown, deliberators decide) and answer; the board's answer is their plurality.
Versions:
  A  wrong slots drawn uniformly from the task's wrong proposals, so wrong answers keep their natural clustering;
  C  wrong slots all carry the task's most common wrong answer (a false consensus);
  B  (optional) as A, with answers only (no reasons or confidence).
Per board the script records the posted answers, the plurality of the posted answers (what a vote on the same board
would choose), each deliberator's answer and the board's answer. Call records are checkpointed every minute; cost is
reported at list price including billed length-outs."""
from __future__ import annotations
import argparse, collections, json, pathlib, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks, plurality_vote
from evo_blackboard.experiments.group_structure import deliberator_schema, render_deliberator_prompt, select_visible
from scripts.a12.curve_n import Sized
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import LOCK, FakeModel, LiveModel, one_call, stable_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
CELLS = (("confirm_arc1", "arc1"), ("confirm_arc1_mid", "arc1"), ("confirm_arc2", "arc2"))
SOURCES = ["runs/probes/a10_curve_arc1_luna6", "runs/probes/a10_curve_arc1_mid_luna6", "runs/probes/a10_curve_arc2_luna6",
           "runs/probes/a10_confirm_arc1_luna6", "runs/probes/a10_confirm_arc1_mid_luna6", "runs/probes/a10_confirm_arc2_luna6",
           "runs/a12/curve25_arc1", "runs/a12/curve25_arc1_mid", "runs/a12/curve25_arc2",
           "runs/a12/rest25_arc1", "runs/a12/rest25_arc1_mid", "runs/a12/rest25_arc2",
           "runs/a14/map50_confirm_arc1", "runs/a14/map50_confirm_arc1_mid", "runs/a14/map50_confirm_arc2",
           "runs/a14/map50_rest_arc1", "runs/a14/map50_rest_arc1_mid", "runs/a14/map50_rest_arc2",
           "runs/a14/second50_hill", "runs/a14/second50_noreward"]
N_POSTED, N_DELIB = 5, 5


def load_proposals(ids: set[str]) -> dict[str, list[dict]]:
    """Every successful proposer-format answer on file for these tasks (same model, prompt and effort)."""
    out: dict[str, list[dict]] = collections.defaultdict(list)
    for src in SOURCES:
        for line in open(ROOT / src / "calls.jsonl"):
            c = json.loads(line)
            if c.get("phase") != "propose" or c["problem_id"] not in ids or c["call_failed"] or c.get("is_retry_source"):
                continue
            if c.get("grid") is None:
                continue
            out[c["problem_id"]].append({"grid": c["grid"], "rationale": c.get("rationale"), "confidence": c.get("confidence"),
                                         "exact": bool(c["exact"]), "source": src, "seed": c["seed"]})
    return out


def eligible(props: list[dict], version: str) -> bool:
    right = [p for p in props if p["exact"]]; wrong = [p for p in props if not p["exact"]]
    if version == "C":
        top = collections.Counter(json.dumps(p["grid"]) for p in wrong).most_common(1)
        return len(right) >= N_POSTED and bool(top) and top[0][1] >= N_POSTED
    return len(right) >= N_POSTED and len(wrong) >= N_POSTED


def build_board(props: list[dict], version: str, k: int, rng: random.Random) -> list[dict]:
    right = [p for p in props if p["exact"]]; wrong = [p for p in props if not p["exact"]]
    if version == "C":
        top = collections.Counter(json.dumps(p["grid"]) for p in wrong).most_common(1)[0][0]
        wrong = [p for p in wrong if json.dumps(p["grid"]) == top]
    posted = rng.sample(right, k) + rng.sample(wrong, N_POSTED - k)
    rng.shuffle(posted)
    return posted


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True); ap.add_argument("--model", default="openai/gpt-6-luna")
    ap.add_argument("--versions", nargs="+", choices=["A", "B", "C"], default=["A", "C"])
    ap.add_argument("--boards", type=int, default=3, help="boards per task and k (default 3)")
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=32768); ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--price-in", type=float, default=0.10); ap.add_argument("--price-out", type=float, default=0.50)
    ap.add_argument("--limit-tasks", type=int, default=None, help="fake testing only: first N tasks")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    load_env(ROOT); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    src = {t: s for f, s in CELLS for t in json.loads((ROOT / f"scripts/a10/{f}.json").read_text())["evolution_pool"]}
    a1 = {t.problem_id: t for t in load_arc_tasks("evaluation")}
    a2 = {t.problem_id: t for t in load_arc_tasks("evaluation", data_root=ROOT / "data/arc_agi_2")}
    tasks = {p: (a1 if s == "arc1" else a2)[p] for p, s in src.items()}
    ids = sorted(tasks)[: a.limit_tasks] if a.limit_tasks else sorted(tasks)
    props = load_proposals(set(ids))
    structures = {"A": Sized(N_POSTED, N_POSTED + N_DELIB, "all", "deliberators", "proposal_rationale_confidence", "free"),
                  "C": Sized(N_POSTED, N_POSTED + N_DELIB, "all", "deliberators", "proposal_rationale_confidence", "free"),
                  "B": Sized(N_POSTED, N_POSTED + N_DELIB, "all", "deliberators", "proposal", "free")}
    boards, skipped = [], {}
    for v in a.versions:
        keep = [p for p in ids if eligible(props[p], "C" if v == "C" else "A")]
        skipped[v] = sorted(set(ids) - set(keep))
        for p in keep:
            for k in range(N_POSTED + 1):
                for b in range(a.boards):
                    rng = random.Random(stable_seed("a17board", a.seed, v, p, k, b))
                    posted = build_board(props[p], "C" if v == "C" else "A", k, rng)
                    boards.append({"version": v, "problem_id": p, "source": src[p], "k": k, "board": b, "posted": posted})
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

    def deliberate(job):
        i, j = job; bd = boards[i]; t = tasks[bd["problem_id"]]; s = structures[bd["version"]]
        posted = [{"slot": n, "grid": q["grid"], "rationale": q["rationale"], "confidence": q["confidence"]} for n, q in enumerate(bd["posted"])]
        visible = select_visible(posted, s, random.Random(stable_seed("a17vis", a.seed, bd["version"], bd["problem_id"], bd["k"], bd["board"], j)))
        t0 = time.time()
        r = one_call(model, t, render_deliberator_prompt(t, visible, s), deliberator_schema(t, s), a.effort,
                     stable_seed("a17del", a.seed, bd["version"], bd["problem_id"], bd["k"], bd["board"], j),
                     {"phase": f"planted_{bd['version']}", "k": bd["k"], "board": bd["board"], "slot": j}, calls)
        r["seconds"] = round(time.time() - t0, 2)
        return job, r

    jobs = [(i, j) for i in range(len(boards)) for j in range(N_DELIB)]
    with ThreadPoolExecutor(a.concurrency) as ex:
        res = dict(ex.map(deliberate, jobs))
    stop.set(); checkpoint()
    rows = []
    for i, bd in enumerate(boards):
        truth = tasks[bd["problem_id"]].test_output
        d = [res[(i, j)]["grid"] for j in range(N_DELIB)]
        posted_grids = [q["grid"] for q in bd["posted"]]
        rows.append({"version": bd["version"], "problem_id": bd["problem_id"], "source": bd["source"], "k": bd["k"], "board": bd["board"],
                     "posted_exact": [q["exact"] for q in bd["posted"]], "posted_from": [[q["source"], q["seed"]] for q in bd["posted"]],
                     "vote_correct": plurality_vote(posted_grids)[0] == truth, "board_correct": plurality_vote(d)[0] == truth,
                     "deliberators_correct": [g == truth for g in d], "deliberators_failed": [res[(i, j)]["call_failed"] for j in range(N_DELIB)],
                     "distinct_posted": len({json.dumps(g) for g in posted_grids})})
        assert sum(rows[-1]["posted_exact"]) == bd["k"]
    counted = [c for c in calls if not c.get("is_retry_source")]
    length_outs = sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or ""))
    base = sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out
    summ = {"model": a.model, "versions": a.versions, "boards_per_task_k": a.boards, "seed": a.seed, "boards": len(rows),
            "tasks": {v: len({r["problem_id"] for r in rows if r["version"] == v}) for v in a.versions}, "skipped_tasks": skipped,
            "calls": len(counted), "failed_after_retry": sum(c["call_failed"] for c in counted), "retried": len(calls) - len(counted),
            "length_outs": length_outs, "cost_usd_incl_length_outs": round(base + length_outs * a.max_tokens / 1e6 * a.price_out, 2),
            "elapsed_minutes": round((time.time() - t_start) / 60, 1)}
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

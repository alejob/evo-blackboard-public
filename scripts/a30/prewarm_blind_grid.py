"""A30 (amendment 3): send a reward-curve list's blind-grid calls now, into the list's answer cache.

scripts/a12/curve_n.py asks for its blind-grid answers last, after the deliberation wave has come back, although they
depend on nothing. With batches taking hours, that costs a whole extra wait. This script makes exactly those calls
(the same prompt, schema, seed rule and model settings as curve_n.py's third phase) through the same batch client and
the same cache folder. When curve_n.py reaches its third phase it finds every answer in the cache and sends nothing.
No call is added, removed or changed; only the time at which the calls are sent.

    python scripts/a30/prewarm_blind_grid.py --name curve10_arc1 --split scripts/a10/curve_arc1.json [--data-root data/arc_agi_2]"""
from __future__ import annotations
import argparse, json, math, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.agents.batch_client import Deferred
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks
from evo_blackboard.experiments.board_rules import hand_written_board, render_round1_prompt, response_schema
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import LiveModel, stable_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--split", required=True); ap.add_argument("--data-root", default=None)
    ap.add_argument("--model", default="anthropic/claude-haiku-5.5"); ap.add_argument("--agents", type=int, default=10)
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--seed", type=int, default=130301)
    ap.add_argument("--effort", default="medium"); ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--extra-body-json", default='{"top_p":null,"seed":null}')
    a = ap.parse_args()
    load_env(ROOT)
    by = {t.problem_id: t for t in load_arc_tasks("evaluation", data_root=(ROOT / a.data_root) if a.data_root else None)}
    ids = json.loads((ROOT / a.split).read_text())["evolution_pool"]
    N = a.agents; n_grid = N - math.ceil(N / 2)
    run = f"runs/a30/{a.name}"
    # the same client settings as scripts/a30/run_and_watch.py gives curve_n.py, and the same cache and ledger
    model = LiveModel(a.model, a.max_tokens, None, a.temperature, 1.0, extra_body=json.loads(a.extra_body_json),
                      batch={"provider": "anthropic", "max_requests": 1000, "ledger": f"{run}/batch_ledger.jsonl", "cache": f"{run}/cache"})
    model.client.defer = True   # queue each call and move on: one thread, however many calls
    hw = hand_written_board()
    jobs = [(pid, r, k) for pid in ids for r in range(a.reps) for k in range(n_grid)]
    t0 = time.time(); queued = cached = 0
    for pid, r, k in jobs:   # curve_n.py's third phase, call for call: the arguments one_call passes to the model
        t = by[pid]
        try:
            model.complete(t, render_round1_prompt(t, hw), stable_seed("a12bg", a.seed, N, pid, r, k), response_schema(t, hw), a.effort)
            cached += 1
        except Deferred:
            queued += 1
    print(f"{a.name}: {len(jobs)} blind-grid calls for {run}/cache: {queued} queued, {cached} already there", flush=True)
    counts = model.client.wait_deferred()
    # a call that failed here is simply not in the cache: curve_n.py will send it itself, with its usual retry
    print(f"{a.name}: done, {counts}, {round((time.time() - t0) / 60)} min", flush=True)


if __name__ == "__main__":
    main()

"""A8 stage 1: provider calibration and the missing DeepSeek gene effects, on the A8 cell, both models.
Shared blind pools per (task, rep); arms (all deliberators decide unless noted):
  pure_sampling_10            10 blind voters (free)
  5+5_all                     5 propose, 5 deliberate, read all, grids
  5+5_two                     same, each deliberator reads two proposals        (read-scope effect)
  5+5_all_verify              same as 5+5_all with adopt_policy verify_first     (verify effect)
  8+2_all                     8 propose, 2 deliberate (re-aggregated also with everyone voting)
  no_peer_5                   5 deliberators given the board prompt with NO proposals (prompting effect)
  blind_grid_5                5 blind solvers asked for a grid only (proposers are asked for grid + reasons +
                              confidence; this separates the answer-format effect from the board)
Records per-call latency so provider throughput can be read off. Nothing is pooled with A5."""
from __future__ import annotations
import argparse, json, pathlib, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks, plurality_vote
from evo_blackboard.experiments.board_rules import hand_written_board, render_round1_prompt, response_schema
from evo_blackboard.experiments.group_structure import (Structure, deliberator_schema, proposer_schema,
    render_deliberator_prompt, render_proposer_prompt, select_visible)
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import LOCK, FakeModel, LiveModel, one_call, stable_seed

ARMS = {"5+5_all": Structure("5", "all", "deliberators", "proposal", "free"),
        "5+5_two": Structure("5", "two", "deliberators", "proposal", "free"),
        "5+5_all_verify": Structure("5", "all", "deliberators", "proposal", "verify_first"),
        "8+2_all": Structure("8", "all", "deliberators", "proposal", "free"),
        "no_peer_5": Structure("5", "all", "deliberators", "proposal", "free"),
        # A10 (Luna 6 reward curve): deliberators also see each proposal's rationale and confidence. Select with --arms.
        "5+5_all_prc": Structure("5", "all", "deliberators", "proposal_rationale_confidence", "free")}

class TransportRetry:
    """A response with no choices is a provider failure (no model output), not the model abstaining. Retry it with
    backoff, like the client already does for 429/5xx, and count every event. Any other failure, including a
    length-out, passes straight through to one_call unchanged."""
    def __init__(self, inner, tries: int = 4) -> None:
        self.inner, self.tries, self.events = inner, tries, []
    def complete(self, task, prompt, seed, schema, effort):
        for i in range(self.tries + 1):
            t0 = time.time()
            try:
                return self.inner.complete(task, prompt, seed, schema, effort)
            except Exception as exc:  # noqa: BLE001
                if "did not include choices" not in str(exc) or i == self.tries:
                    raise
                with LOCK: self.events.append({"problem_id": task.problem_id, "try": i, "seconds": round(time.time() - t0, 1), "error": str(exc)[:300]})
                time.sleep(10 * 2 ** i)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--provider-json", default=None); ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=32768); ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=98001); ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--split", default="scripts/a8/split_a8_hill.json"); ap.add_argument("--out", required=True)
    ap.add_argument("--price-in", type=float, default=0.14); ap.add_argument("--price-out", type=float, default=0.42)
    ap.add_argument("--arms", nargs="*", default=None, help="subset of deliberation arms (default: all)")
    ap.add_argument("--data-root", default=None, help="e.g. data/arc_agi_2 (never pooled with ARC-AGI-1)")
    ap.add_argument("--skip-blind-grid", action="store_true", help="omit the grid-only control arm (default: run it)")
    a = ap.parse_args()
    root = pathlib.Path(__file__).resolve().parents[2]; load_env(root)
    out = root / a.out; out.mkdir(parents=True, exist_ok=True)
    by = {t.problem_id: t for t in load_arc_tasks("evaluation", data_root=(root / a.data_root) if a.data_root else None)}
    ids = json.loads((root / a.split).read_text())["evolution_pool"]
    arms = {k: v for k, v in ARMS.items() if (k in a.arms if a.arms is not None else k != "5+5_all_prc")}
    prov = json.loads(a.provider_json) if a.provider_json else None
    model = TransportRetry(FakeModel() if a.mode == "fake" else LiveModel(a.model, a.max_tokens, prov))
    calls: list[dict] = []
    t_start = time.time(); stop = threading.Event()
    def checkpoint():  # operational only: a crash after hours of paid calls must not lose the records
        with LOCK: snap = list(calls)
        (out / "calls_partial.jsonl").write_text("".join(json.dumps(c) + "\n" for c in snap))
        print(f"[{time.strftime('%H:%M:%S')}] {len(snap)} call records, {sum(c['call_failed'] for c in snap)} failed, "
              f"{round((time.time() - t_start) / 60)} min", flush=True)
    def ticker():
        while not stop.wait(60): checkpoint()
    threading.Thread(target=ticker, daemon=True).start()
    def timed(fn):
        t0 = time.time(); r = fn(); r["seconds"] = round(time.time() - t0, 2); return r
    pj = [(pid, r, s) for pid in ids for r in range(a.reps) for s in range(10)]
    def propose(j):
        pid, r, s = j; t = by[pid]
        return j, timed(lambda: one_call(model, t, render_proposer_prompt(t), proposer_schema(t), a.effort,
                                          stable_seed("a8cal", a.seed, pid, r, s), {"phase": "propose", "rep": r, "slot": s}, calls))
    with ThreadPoolExecutor(a.concurrency) as ex: props = dict(ex.map(propose, pj))
    dj = []
    for pid in ids:
        for r in range(a.reps):
            for arm, st_ in arms.items():
                for k in range(st_.n_deliberators): dj.append((pid, r, arm, k))
    def deliberate(j):
        pid, r, arm, k = j; t = by[pid]; s = arms[arm]
        posted = [{"slot": i, **{f: props[(pid, r, i)].get(f) for f in ("grid", "rationale", "confidence")}} for i in range(s.n_proposers)]
        visible = [] if arm == "no_peer_5" else select_visible(posted, s, random.Random(stable_seed("a8vis", a.seed, arm, pid, r, k)))
        return j, timed(lambda: one_call(model, t, render_deliberator_prompt(t, visible, s), deliberator_schema(t, s), a.effort,
                                          stable_seed("a8del", a.seed, arm, pid, r, k), {"phase": arm, "rep": r, "slot": k}, calls))
    with ThreadPoolExecutor(a.concurrency) as ex: dels = dict(ex.map(deliberate, dj))
    hw = hand_written_board()
    bj = [] if a.skip_blind_grid else [(pid, r, k) for pid in ids for r in range(a.reps) for k in range(5)]
    def blind_grid(j):
        pid, r, k = j; t = by[pid]
        return j, timed(lambda: one_call(model, t, render_round1_prompt(t, hw), response_schema(t, hw), a.effort,
                                          stable_seed("a8bg", a.seed, pid, r, k), {"phase": "blind_grid_5", "rep": r, "slot": k}, calls))
    with ThreadPoolExecutor(a.concurrency) as ex: bgs = dict(ex.map(blind_grid, bj))
    stop.set(); checkpoint()
    rows = []
    for pid in ids:
        truth = by[pid].test_output
        for r in range(a.reps):
            pr = [props[(pid, r, s)]["grid"] for s in range(10)]
            row = {"problem_id": pid, "rep": r, "k10": sum(g == truth for g in pr), "pure_sampling_10": plurality_vote(pr)[0] == truth}
            for arm, s in arms.items():
                d = [dels[(pid, r, arm, k)]["grid"] for k in range(s.n_deliberators)]
                row[arm] = plurality_vote(d)[0] == truth
                if arm in ("5+5_all", "8+2_all", "5+5_all_prc"): row[arm + "|everyone"] = plurality_vote(d + pr[: s.n_proposers])[0] == truth
            if not a.skip_blind_grid:
                bg = [bgs[(pid, r, k)]["grid"] for k in range(5)]
                row["blind_grid_5"] = plurality_vote(bg)[0] == truth
            row["solo_rate_proposer_format"] = sum(g == truth for g in pr) / 10
            if not a.skip_blind_grid:
                row["solo_rate_grid_format"] = sum(g == truth for g in bg) / 5
            rows.append(row)
    counted = [c for c in calls if not c.get("is_retry_source")]
    secs = sorted(c.get("seconds", 0) for c in counted)
    keys = [k for k in rows[0] if k not in ("problem_id", "rep", "k10")]  # includes both solo rates
    summ = {"model": a.model, "provider": prov, "pools": len(rows), "calls": len(counted),
            "failed_after_retry": sum(c["call_failed"] for c in counted), "retried": len(calls) - len(counted),
            "parse_errors": sum(1 for c in counted if not c["call_failed"] and c["parse_errors"]),
            "accuracy": {k: round(sum(r[k] for r in rows) / len(rows), 3) for k in keys},
            "median_call_seconds": secs[len(secs) // 2] if secs else None, "p90_call_seconds": secs[int(.9 * len(secs))] if secs else None,
            "cost_usd": round(sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out, 2),
            # a length-out is billed at the full cap but its failed record carries zero tokens; charge it here
            "length_outs": sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or "")),
            "other_failures": sorted({(c.get("error") or "")[:120] for c in calls if c["call_failed"] and "'length'" not in (c.get("error") or "")})}
    summ["transport_retries"] = len(model.events); summ["transport_retry_sample"] = model.events[:8]
    (out / "transport_retries.json").write_text(json.dumps(model.events, indent=1))
    summ["cost_usd_incl_length_outs"] = round(summ["cost_usd"] + summ["length_outs"] * a.max_tokens / 1e6 * a.price_out, 2)
    (out / "rows.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))

if __name__ == "__main__":
    main()

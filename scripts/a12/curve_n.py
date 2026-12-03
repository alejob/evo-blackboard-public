"""A12: the reward curve at N agents per group (default 25), arm for arm the same as the 10-agent curve (A10), so the
two can be compared on the same tasks and pools. With N = 25:
  voting            N blind proposals, plurality                      (10-agent: pure_sampling_10)
  half_all          13 propose, 12 deliberate, read all, grid          (5+5_all)
  half_two          same, each deliberator reads two proposals        (5+5_two)
  half_all_verify   same as half_all with verify-first adoption        (5+5_all_verify)
  half_all_prc      same as half_all, proposals shown with reasons and confidence (5+5_all_prc)
  eighty_all        20 propose, 5 deliberate, read all                 (8+2_all)
  no_peer           12 deliberators given the board prompt with no proposals (no_peer_5)
  blind_grid        12 blind solvers asked for a grid only             (blind_grid_5)
'|everyone' re-aggregates half_all, half_all_prc and eighty_all with the proposers' votes, as in A10.
Shared blind pools per (task, rep): every arm uses the first p proposals of the same pool of N. Call records are
checkpointed every minute; cost includes billed length-outs. The shared Structure class is not changed; a stand-in
with an explicit group size is used, because the shared class fixes the budget at 10.
Opt-in (--extra-voters M, A14): M more blind proposals per pool (slots N to N+M-1, same prompt and seed rule), used
only by extra voting columns voting@k (plurality over the first k proposals, k = N, N+5, ..., N+M), so a voting
group matched to a board's tokens can be read off afterwards. Every other arm still uses the first N. With the
default M = 0 nothing changes: same calls, same rows, same summary.
Opt-in (--arms NAME ..., --skip-blind-grid; A14 second look): run only the named board arms (voting always runs) and
optionally no blind-grid calls. Defaults (every arm, blind grid on) change nothing."""
from __future__ import annotations
import argparse, json, math, pathlib, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks, plurality_vote
from evo_blackboard.experiments.board_rules import hand_written_board, render_round1_prompt, response_schema
from evo_blackboard.experiments.group_structure import (deliberator_schema, proposer_schema, render_deliberator_prompt,
                                                        render_proposer_prompt, select_visible)
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import LOCK, FakeModel, LiveModel, check_local_sampling, one_call, stable_seed, run_phase
from evo_blackboard.experiments.local_settings import add_local_settings_arguments, local_model_options


class Sized:
    """Duck-typed stand-in for Structure with an explicit group size (only the attributes the renderers use)."""
    def __init__(self, n_proposers, size, read_scope, final_vote, post_content, adopt_policy):
        self.proposers, self.n_proposers, self.n_deliberators = str(n_proposers), n_proposers, size - n_proposers
        self.read_scope, self.final_vote, self.post_content, self.adopt_policy = read_scope, final_vote, post_content, adopt_policy


def arms_for(n):
    half, eighty = math.ceil(n / 2), round(0.8 * n)
    return {"half_all": Sized(half, n, "all", "deliberators", "proposal", "free"),
            "half_two": Sized(half, n, "two", "deliberators", "proposal", "free"),
            "half_all_verify": Sized(half, n, "all", "deliberators", "proposal", "verify_first"),
            "half_all_prc": Sized(half, n, "all", "deliberators", "proposal_rationale_confidence", "free"),
            "eighty_all": Sized(eighty, n, "all", "deliberators", "proposal", "free"),
            "no_peer": Sized(half, n, "all", "deliberators", "proposal", "free")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True); ap.add_argument("--model", default="openai/gpt-6-luna")
    ap.add_argument("--agents", type=int, default=25); ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=32768); ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--split", required=True); ap.add_argument("--data-root", default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--price-in", type=float, default=0.10); ap.add_argument("--price-out", type=float, default=0.50)
    ap.add_argument("--extra-voters", type=int, default=0, help="A14: extra blind proposals per pool for voting@k columns (default 0, unchanged)")
    ap.add_argument("--arms", nargs="+", default=None, help="A14 second look: run only these board arms (default: every arm)")
    ap.add_argument("--skip-blind-grid", action="store_true", help="A14 second look: no blind-grid calls (default: run them)")
    ap.add_argument("--provider-json", default=None, help="A16 opt-in: OpenRouter provider preferences as JSON (default none)")
    ap.add_argument("--temperature", type=float, default=0.0, help="A16 opt-in: sampling temperature (default 0.0, as every earlier run)")
    ap.add_argument("--endpoint", default=None, help="A16 opt-in: an OpenAI-compatible chat-completions URL (default OpenRouter)")
    ap.add_argument("--api-key-env", default=None, help="A16 opt-in: environment variable holding the key (default OPENROUTER_API_KEY)")
    ap.add_argument("--extra-body-json", default=None, help="A16 opt-in: extra request fields as JSON; null removes a field")
    add_local_settings_arguments(ap)
    ap.add_argument("--batch-json", default=None, help='A30 opt-in: send calls through OpenRouter\'s Batch API, e.g. {"provider":"anthropic"} (default: synchronous calls)')
    ap.add_argument("--defer-waves", action="store_true", help="A30 opt-in (Batch API with a cache): queue each phase as one wave from one thread (default: off)")
    a = ap.parse_args()
    local, local_serving = local_model_options(a)
    if a.extra_voters < 0:
        raise SystemExit("--extra-voters must be >= 0")
    root = pathlib.Path(__file__).resolve().parents[2]; load_env(root)
    out = root / a.out; out.mkdir(parents=True, exist_ok=True)
    by = {t.problem_id: t for t in load_arc_tasks("evaluation", data_root=(root / a.data_root) if a.data_root else None)}
    ids = json.loads((root / a.split).read_text())["evolution_pool"]
    missing = [i for i in ids if i not in by]
    if missing:
        raise SystemExit(f"{len(missing)} task ids not in the loaded set (wrong --data-root?): {missing[:3]}")
    N = a.agents; arms = arms_for(N); n_grid = 0 if a.skip_blind_grid else N - math.ceil(N / 2)
    if a.arms is not None:
        unknown = [x for x in a.arms if x not in arms]
        if unknown:
            raise SystemExit(f"unknown arms {unknown}; choose from {list(arms)}")
        arms = {k: v for k, v in arms.items() if k in a.arms}
    if a.batch_json:
        local["batch"] = json.loads(a.batch_json)
    prov = json.loads(a.provider_json) if a.provider_json else None
    model = FakeModel() if a.mode == "fake" else LiveModel(a.model, a.max_tokens, prov, a.temperature, 1.0, **local)
    calls: list[dict] = []; t_start = time.time(); stop = threading.Event()
    def checkpoint():
        with LOCK: snap = list(calls)
        (out / "calls_partial.jsonl").write_text("".join(json.dumps(c) + "\n" for c in snap))
        print(f"[{time.strftime('%H:%M:%S')}] {len(snap)} call records, {sum(c['call_failed'] for c in snap)} failed, "
              f"{round((time.time() - t_start) / 60)} min", flush=True)
    def ticker():
        while not stop.wait(60): checkpoint()
    threading.Thread(target=ticker, daemon=True).start()
    def timed(fn):
        t0 = time.time(); r = fn(); r["seconds"] = round(time.time() - t0, 2); return r
    M = a.extra_voters
    pj = [(pid, r, s) for pid in ids for r in range(a.reps) for s in range(N + M)]
    def propose(j):
        pid, r, s = j; t = by[pid]
        return j, timed(lambda: one_call(model, t, render_proposer_prompt(t), proposer_schema(t), a.effort,
                                          stable_seed("a12cal", a.seed, N, pid, r, s), {"phase": "propose", "rep": r, "slot": s}, calls))
    props = run_phase(model, propose, pj, a.concurrency, calls, a.defer_waves)
    dj = [(pid, r, arm, k) for pid in ids for r in range(a.reps) for arm, s_ in arms.items() for k in range(s_.n_deliberators)]
    def deliberate(j):
        pid, r, arm, k = j; t = by[pid]; s = arms[arm]
        posted = [{"slot": i, **{f: props[(pid, r, i)].get(f) for f in ("grid", "rationale", "confidence")}} for i in range(s.n_proposers)]
        visible = [] if arm == "no_peer" else select_visible(posted, s, random.Random(stable_seed("a12vis", a.seed, N, arm, pid, r, k)))
        return j, timed(lambda: one_call(model, t, render_deliberator_prompt(t, visible, s), deliberator_schema(t, s), a.effort,
                                          stable_seed("a12del", a.seed, N, arm, pid, r, k), {"phase": arm, "rep": r, "slot": k}, calls))
    dels = run_phase(model, deliberate, dj, a.concurrency, calls, a.defer_waves)
    hw = hand_written_board()
    bj = [(pid, r, k) for pid in ids for r in range(a.reps) for k in range(n_grid)]
    def blind_grid(j):
        pid, r, k = j; t = by[pid]
        return j, timed(lambda: one_call(model, t, render_round1_prompt(t, hw), response_schema(t, hw), a.effort,
                                          stable_seed("a12bg", a.seed, N, pid, r, k), {"phase": "blind_grid", "rep": r, "slot": k}, calls))
    bgs = run_phase(model, blind_grid, bj, a.concurrency, calls, a.defer_waves)
    stop.set(); checkpoint()
    rows = []
    for pid in ids:
        truth = by[pid].test_output
        for r in range(a.reps):
            pr = [props[(pid, r, s)]["grid"] for s in range(N)]
            row = {"problem_id": pid, "rep": r, "agents": N, "k_all": sum(g == truth for g in pr), "voting": plurality_vote(pr)[0] == truth}
            for arm, s in arms.items():
                d = [dels[(pid, r, arm, k)]["grid"] for k in range(s.n_deliberators)]
                row[arm] = plurality_vote(d)[0] == truth
                if arm in ("half_all", "half_all_prc", "eighty_all"):
                    row[arm + "|everyone"] = plurality_vote(d + pr[: s.n_proposers])[0] == truth
            if n_grid:
                bg = [bgs[(pid, r, k)]["grid"] for k in range(n_grid)]
                row["blind_grid"] = plurality_vote(bg)[0] == truth
            row["solo_rate"] = sum(g == truth for g in pr) / N
            if M:
                allp = [props[(pid, r, s)]["grid"] for s in range(N + M)]
                for k in sorted(set(range(N, N + M + 1, 5)) | {N + M}):
                    row[f"voting@{k}"] = plurality_vote(allp[:k])[0] == truth
            rows.append(row)
    counted = [c for c in calls if not c.get("is_retry_source")]
    length_outs = sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or ""))
    base = sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out
    keys = [k for k in rows[0] if k not in ("problem_id", "rep", "agents", "k_all")]
    summ = {"model": a.model, "agents": N, **({"extra_voters": M} if M else {}),
            **({"arms_run": sorted(arms)} if a.arms is not None else {}), **({"skip_blind_grid": True} if a.skip_blind_grid else {}),
            **({k: v for k, v in (("provider", prov), ("endpoint", a.endpoint), ("extra_body_json", a.extra_body_json),
                                  ("batch_json", a.batch_json), ("defer_waves", a.defer_waves)) if v}),
            **({"temperature": a.temperature} if a.temperature != 0.0 else {}),
            **({"local_serving": local_serving} if local_serving else {}),
            **({"allow_temperature_zero": True} if a.allow_temperature_zero else {}),
            "arms": {k: [v.n_proposers, v.n_deliberators, v.read_scope, v.post_content, v.adopt_policy] for k, v in arms.items()},
            "pools": len(rows), "calls": len(counted), "failed_after_retry": sum(c["call_failed"] for c in counted),
            "retried": len(calls) - len(counted), "length_outs": length_outs,
            "other_failures": sorted({(c.get("error") or "")[:120] for c in calls if c["call_failed"] and "'length'" not in (c.get("error") or "")}),
            "accuracy": {k: round(sum(r[k] for r in rows) / len(rows), 3) for k in keys},
            "cost_usd_incl_length_outs": round(base + length_outs * a.max_tokens / 1e6 * a.price_out, 2)}
    (out / "rows.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

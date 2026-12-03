"""TASK-071 held-out evaluation (registered estimand P4 and the secondaries).

Arms (all on the SAME 15 held-out tasks, same per-unit seeds, INTERLEAVED in
time so a provider drift cannot masquerade as an arm effect):

  blind_ensemble        five workers, no board (5 calls)          -- anchors the ladder
  hand_written_board    the TASK-068/069 always-look rule (10 calls)
  hand_written_high_rev the same rule with HIGH effort on the revision round
                        -- the compute-matched baseline (amendment A2)
  hand_written_verify   the hand-written rule with adopt_policy=verify_first
                        -- direct test of the P1 mechanism
  champion_seed<S>      per selection seed: the rule-set with the highest POOLED
                        fitness over that seed's last three generations
  ablate_<gene>         the pooled winner with one distinguishing gene reverted
                        to the hand-written allele (only genes that differ)

Per-unit records keep every worker's round-1 and final grid so the analysis
can build the switch matrix (rescued / abandoned / copied-a-peer) per arm.
"""
from __future__ import annotations

import argparse, json, pathlib, sys, threading, time, zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from evo_blackboard.benchmarks.arc_agi import load_arc_tasks, plurality_vote
from evo_blackboard.experiments.board_rules import (
    BOARD_GENES, GENE_ORDER, BoardRules, hand_written_board)
from scripts.board_rules_evolution import LiveModel, run_unit
from scripts.charter_evolution_arc import FakeModel, load_env

LOCK = threading.Lock()


def pooled_champion(gen_path: pathlib.Path, last: int = 3) -> tuple[dict, float]:
    """Strict generation-aware legacy nomination; no eligibility fallback.

    New confirmatory runs must use board_rules_study's common validation phase.
    This helper fixes the historical utility without rewriting saved results.
    """
    from evo_blackboard.evolution.board_rules_selection import nominate

    records = [json.loads(line) for line in gen_path.read_text().splitlines() if line.strip()]
    winner = nominate(records, last=last, seed=0)[0]
    return winner["rules"], winner["pooled_fitness"]


def build_arms(root: pathlib.Path, selection_runs: list[str]) -> dict[str, dict]:
    hw = hand_written_board()
    arms: dict[str, dict] = {
        "blind_ensemble": {"rules": hw, "blind": True},
        "hand_written_board": {"rules": hw},
        "hand_written_high_rev": {"rules": hw, "revision_effort": "high"},
        "hand_written_verify": {"rules": BoardRules.from_dict({**hw.as_dict(), "adopt_policy": "verify_first"})},
    }
    champions = {}
    for run in selection_runs:
        seed = run.rstrip("/").split("seed")[-1]
        genome, pooled = pooled_champion(root / run / "generations.jsonl")
        champions[seed] = (genome, pooled)
        arms[f"champion_seed{seed}"] = {"rules": BoardRules.from_dict(genome), "pooled_fitness": pooled}
    if champions:
        top_seed = max(champions, key=lambda s: champions[s][1])
        winner = champions[top_seed][0]
        for g in GENE_ORDER:
            if winner[g] != getattr(hw, g):
                reverted = dict(winner); reverted[g] = getattr(hw, g)
                arms[f"ablate_{g}"] = {"rules": BoardRules.from_dict(reverted), "ablates_from": top_seed}
    return arms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--split", default="runs/task071/split.json")
    ap.add_argument("--selection-runs", nargs="*", default=[],
                    help="run dirs whose generations.jsonl define champions")
    ap.add_argument("--replicates", type=int, default=15)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--model", default="openai/gpt-5.6-luna")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--out", default="runs/task071/heldout_eval")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    root = pathlib.Path(__file__).resolve().parents[1]
    load_env(root)
    out = root / args.out
    out.mkdir(parents=True, exist_ok=True)
    held = json.loads((root / args.split).read_text())["held_out"]
    by_id = {t.problem_id: t for t in load_arc_tasks("evaluation")}
    tasks = [by_id[i] for i in held]
    arms = build_arms(root, args.selection_runs)
    (out / "arms.json").write_text(json.dumps(
        {k: {**{kk: vv for kk, vv in v.items() if kk != "rules"}, "rules": v["rules"].as_dict()}
         for k, v in arms.items()}, indent=2))
    model = FakeModel() if args.mode == "fake" else LiveModel(args.model, args.max_tokens)
    units_path = out / "units.jsonl"
    calls_path = out / "calls.jsonl"
    done = set()
    if args.resume and units_path.exists():
        for l in units_path.read_text().splitlines():
            if l.strip():
                u = json.loads(l); done.add((u["arm"], u["problem_id"], u["replicate"]))
    else:
        units_path.write_text(""); calls_path.write_text("")

    # INTERLEAVED: (task, rep) outer, arm inner -> every arm is spread across the run
    jobs = [(name, t, r) for t in tasks for r in range(args.replicates) for name in arms
            if (name, t.problem_id, r) not in done]
    print(f"{len(arms)} arms x {len(tasks)} held-out tasks x {args.replicates} reps = {len(jobs)} units",
          flush=True)
    started, n = time.time(), 0

    def run(job):
        nonlocal n
        name, t, r = job
        spec = arms[name]
        seed_base = 3_000_000 + (zlib.crc32(t.problem_id.encode()) % 10_000) * 100 + r * 20
        calls: list[dict] = []
        if spec.get("blind"):
            # a blind ensemble is the hand-written rule with zero board rounds
            u = run_unit(model, t, spec["rules"], seed_base=seed_base, base_effort=args.effort,
                         calls_log=calls, live=args.mode == "live", arm=name, force_rounds=0)
        else:
            u = run_unit(model, t, spec["rules"], seed_base=seed_base, base_effort=args.effort,
                         calls_log=calls, live=args.mode == "live",
                         revision_effort=spec.get("revision_effort"), arm=name)
        # per-slot grids for the switch matrix
        r1 = [c for c in calls if c["phase"] == "blind" and not c.get("is_retry_source")]
        fin_phase = max((c["phase"] for c in calls if not c.get("is_retry_source")), key=lambda p: (p != "blind", p))
        fin = [c for c in calls if c["phase"] == fin_phase and not c.get("is_retry_source")]
        u.update(arm=name, replicate=r, truth=t.test_output,
                 r1_grids=[c["grid"] for c in sorted(r1, key=lambda c: c["slot"])],
                 final_grids=[c["grid"] for c in sorted(fin, key=lambda c: c["slot"])])
        with LOCK:
            n += 1
            with units_path.open("a") as h:
                h.write(json.dumps(u) + "\n")
            with calls_path.open("a") as h:
                for c in calls:
                    h.write(json.dumps(c) + "\n")
            if n % 25 == 0:
                print(f"  {n}/{len(jobs)} units  {(time.time()-started)/60:.1f}m", flush=True)
        return u

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        list(pool.map(run, jobs))

    rows = [json.loads(l) for l in units_path.read_text().splitlines() if l.strip()]
    summ = {}
    for name in arms:
        us = [u for u in rows if u["arm"] == name]
        if not us:
            continue
        summ[name] = {"n": len(us), "accuracy": round(sum(u["collective_correct"] for u in us) / len(us), 4),
                      "mean_tokens": round(sum(u["tokens"] for u in us) / len(us), 1),
                      "failed_calls": sum(u["failed_calls"] for u in us),
                      "retried_calls": sum(u.get("retried_calls", 0) for u in us),
                      "parse_errors": sum(u["parse_errors"] for u in us),
                      "rules": arms[name]["rules"].as_dict()}
    summ["_meta"] = {"held_out": held, "replicates": args.replicates, "effort": args.effort,
                     "model": args.model, "elapsed_seconds": round(time.time() - started, 1)}
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps({k: v for k, v in summ.items() if k != "_meta"}, indent=1))


if __name__ == "__main__":
    main()

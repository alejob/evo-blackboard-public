"""A32 replay (offline, no calls): A28's three-role evolution replayed on Claude Haiku 5.5's banked pools, to give the
thresholds, power and price of a three-role evolution on Haiku before one is proposed.

The bank (docs/a32_data/pool_bank.jsonl, written by `replay.py bank`): Haiku's 864 natural 10-agent pools (A30's
reward curve, 158 tasks x 3 pools, and its confirmation pools, 39 tasks x 10). For each pool: voting among the 10, the
plain 5 + 5 board (reasons and confidence; A30), the triggered advocate board (A32's advocate and 4 deciders where 3 or
more of the 5 posted answers agree, the plain board elsewhere), and the tokens the plain board's 5 deliberator calls and
the advocate board's 5 calls used. Environments: docs/a32_data/haiku_task_classes.json (A25's rule and A28's
environments on Haiku's own answers, fixed before A32 ran).

The replay is A28's, unchanged (scripts/a28/power_and_price.replay and scripts/a28/common.evolve2: population 12,
every group a pure voter at generation 0, the top 4 kept, mutation 0.1 per gene, a random-parent control in lockstep).
Each generation's boards: a task drawn uniformly from the environment, then one of its banked pools.
Modes: bank (as measured); null_board (B and A take V's outcome on an independently drawn pool of the same task);
null_adv (A takes B's outcome on an independently drawn pool of the same task); half (each of B and A takes V's outcome
on the same pool with probability 0.5).
Primaries, as in A28 (two, so each threshold is its null's 97.5th percentile):
  P1, the board evolves where it pays: N-seed mean of S_board(E1) - S_board(E2); null null_board.
  P2, the adversary evolves on top of it where it pays: N-seed mean of S_adv(E1) - S_adv(E2), S_adv the advocate's mean
      share among the selection arm's board groups; null null_adv.
Price: the calls each replayed population needs (the plain board where B is present, or A is present and the pool has
no consensus; the advocate board on consensus pools where A is present; voting needs none), from the banked tokens at
the batch price, and the upper bound with every institution run on every board.

Usage (from the repository root):
  python scripts/a32/replay.py bank                      (needs runs/a30 and runs/a32; writes the bank file)
  python scripts/a32/replay.py design [--envs Trap Easy] [--seeds 24] [--boards 36] [--generations 12] [--reps 2000]
                                      [--assurance 1000] [--out FILE]"""
from __future__ import annotations
import argparse, collections, json, pathlib, random, statistics as st, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import scripts.a28.power_and_price as pp
from scripts.a28.common import S_advocate_given_board, S_board

ROOT = pathlib.Path(__file__).resolve().parents[2]
BANK = ROOT / "docs/a32_data/pool_bank.jsonl"
CLASSES = ROOT / "docs/a32_data/haiku_task_classes.json"
PRICE_IN, PRICE_OUT = 0.05, 0.25      # Haiku 5.5, batch, dollars per million tokens
SETS = {"curve": "curve10", "confirm": "confirm10"}
LISTS = ("arc1", "arc1_mid", "arc2")


def write_bank(runs30: str = "runs/a30", run32: str = "runs/a32/bank") -> list[dict]:
    env = json.loads(CLASSES.read_text())["env"]
    tok: dict = collections.defaultdict(lambda: [0, 0, 0])
    for set_name, prefix in SETS.items():
        for lst in LISTS:
            for l in open(ROOT / runs30 / f"{prefix}_{lst}" / "calls.jsonl"):
                c = json.loads(l)
                if c.get("phase") == "half_all_prc" and not c.get("is_retry_source"):
                    t = tok[(set_name, c["problem_id"], c["rep"])]
                    t[0] += c.get("prompt_tokens") or 0; t[1] += c.get("completion_tokens") or 0; t[2] += 1
    out = []
    for l in open(ROOT / run32 / "rows.jsonl"):
        r = json.loads(l); k = (r["set"], r["problem_id"], r["rep"])
        if tok[k][2] != 5:
            raise SystemExit(f"{k}: {tok[k][2]} plain-board calls on file, 5 expected")
        cons = r["lead_count"] >= 3; d = int(bool(r["DA"]["board_correct"]))
        out.append({"set": r["set"], "problem_id": r["problem_id"], "rep": r["rep"], "source": r["source"], "env": env[r["problem_id"]],
                    "consensus": cons, "lead_correct": bool(r["lead_correct"]), "V": int(r["V"]), "B": int(r["B"]), "D": d,
                    "A": d if cons else int(r["B"]), "tokens_B": tok[k][:2],
                    "tokens_A": [r["DA"]["tokens"]["prompt"], r["DA"]["tokens"]["completion"]]})
    BANK.write_text("".join(json.dumps(u) + "\n" for u in out))
    return out


def load_bank() -> dict[str, list[dict]]:
    by = collections.defaultdict(list)
    for l in open(BANK):
        u = json.loads(l)
        by[u["problem_id"]].append({"task": u["problem_id"], "env": u["env"], "V": u["V"], "B": u["B"], "A": u["A"], "consensus": u["consensus"],
                                    "cost_B": (u["tokens_B"][0] * PRICE_IN + u["tokens_B"][1] * PRICE_OUT) / 1e6,
                                    "cost_A": (u["tokens_A"][0] * PRICE_IN + u["tokens_A"][1] * PRICE_OUT) / 1e6})
    return by


def design(envs: tuple[str, str], seeds: int, boards: int, generations: int, reps: int, sim_seed: int = 20261011, set_seed: int = 20261012) -> dict:
    by_task = load_bank()
    tasks = {e: sorted(p for p, us in by_task.items() if us[0]["env"] == e) for e in envs}
    pp.BOARDS = boards
    rng = random.Random(sim_seed)
    sims = {(m, e): [pp.replay(by_task, tasks[e], m, rng, generations) for _ in range(reps)]
            for m in ("bank", "half", "null_board", "null_adv") for e in envs}
    r2 = random.Random(set_seed)
    e1, e2 = envs

    def sets(stat, mode):
        out = []
        for _ in range(reps):
            pr = [(stat(sims[(mode, e1)][i][0]), stat(sims[(mode, e2)][j][0]))
                  for i, j in zip(r2.sample(range(reps), seeds), r2.sample(range(reps), seeds))]
            pr = [(x, y) for x, y in pr if x is not None and y is not None]
            out.append(st.mean(x - y for x, y in pr))
        return out
    res = {"note": __doc__.split("\n")[0], "environments": list(envs), "tasks": {e: len(tasks[e]) for e in envs}, "seeds": seeds,
           "boards_per_generation": boards, "generations": generations, "replays_per_cell": reps,
           "bank_means_task_weighted": {e: {ph: round(st.mean(st.mean(u[ph] for u in by_task[t]) for t in tasks[e]), 3) for ph in ("V", "B", "A")}
                                        for e in envs}}
    for name, stat, null in (("P1_board", S_board, "null_board"), ("P2_advocate_given_board", S_advocate_given_board, "null_adv")):
        nul = sorted(sets(stat, null)); T = nul[int(0.975 * len(nul))]
        bk, hf = sets(stat, "bank"), sets(stat, "half")
        res[name] = {"contrast": f"{e1} - {e2}", "T_null_97_5": round(T, 4), "power_bank": round(sum(x > T for x in bk) / reps, 3),
                     "power_half": round(sum(x > T for x in hf) / reps, 3),
                     "mean_contrast": {"null": round(st.mean(nul), 4), "bank": round(st.mean(bk), 4), "half": round(st.mean(hf), 4)}}
    res["predicted_mean_S"] = {}
    for m in ("bank", "half"):
        for e in envs:
            hs = [h for h, _ in sims[(m, e)]]
            adv = [x for x in (S_advocate_given_board(h) for h in hs) if x is not None]
            res["predicted_mean_S"][f"{m}/{e}"] = {"board": round(st.mean(S_board(h) for h in hs), 3),
                                                   "advocate_given_board": round(st.mean(adv), 3) if adv else None,
                                                   "final_board": round(st.mean(h[-1]["share"]["selection"]["board"] for h in hs), 3),
                                                   "final_A": round(st.mean(h[-1]["share"]["selection"]["A"] for h in hs), 3)}
    per_env = {e: [c for _, c in sims[("bank", e)]] for e in envs}
    rp = random.Random(set_seed + 1); tot = sorted(sum(sum(rp.choice(per_env[e]) for _ in range(seeds)) for e in envs) for _ in range(reps))
    worst = {e: generations * boards * st.mean(st.mean(u["cost_B"] + (u["cost_A"] if u["consensus"] else 0) for u in by_task[t]) for t in tasks[e])
             for e in envs}
    res["price_usd_batch"] = {"mean_per_population": {e: round(st.mean(v), 2) for e, v in per_env.items()},
                              "total": {"mean": round(st.mean(tot), 1), "p95": round(tot[int(0.95 * len(tot))], 1)},
                              "upper_bound_every_institution_on_every_board": round(seeds * sum(worst.values()), 1)}
    return res


def assurance(envs: tuple[str, str], seeds: int, boards: int, generations: int, T1: float, T2: float, worlds: int = 1000, seed: int = 20261013) -> dict:
    """The chance the two primaries are met when the banked effect is itself uncertain: in each of `worlds` draws the
    tasks of each environment are resampled with replacement (the task-clustered bootstrap of the bank), one whole
    experiment (`seeds` populations per environment) is replayed on that world in bank mode, and its two contrasts are
    compared with the thresholds fixed on the real bank."""
    by_task = load_bank()
    tasks = {e: sorted(p for p, us in by_task.items() if us[0]["env"] == e) for e in envs}
    pp.BOARDS = boards
    rng = random.Random(seed); e1, e2 = envs; hit1 = hit2 = both = 0; adv_pos = 0; c1s = []; c2s = []
    for _ in range(worlds):
        world = {e: [rng.choice(tasks[e]) for _ in tasks[e]] for e in envs}
        h = {e: [pp.replay(by_task, world[e], "bank", rng, generations)[0] for _ in range(seeds)] for e in envs}
        c1 = st.mean(S_board(a) - S_board(b) for a, b in zip(h[e1], h[e2]))
        pr = [(S_advocate_given_board(a), S_advocate_given_board(b)) for a, b in zip(h[e1], h[e2])]
        pr = [(x, y) for x, y in pr if x is not None and y is not None]
        c2 = st.mean(x - y for x, y in pr) if pr else 0.0
        gain = st.mean(st.mean(u["A"] - u["B"] for u in by_task[t]) for t in world[e1])
        adv_pos += gain > 0; hit1 += c1 > T1; hit2 += c2 > T2; both += (c1 > T1 and c2 > T2); c1s.append(c1); c2s.append(c2)
    c1s.sort(); c2s.sort()
    q = lambda xs, f: round(xs[int(f * len(xs))], 4)
    return {"worlds": worlds, "P1_met": round(hit1 / worlds, 3), "P2_met": round(hit2 / worlds, 3), "both_met": round(both / worlds, 3),
            "worlds_with_advocate_gain_above_0_in_" + e1: round(adv_pos / worlds, 3),
            "P1_contrast_q05_q50_q95": [q(c1s, .05), q(c1s, .5), q(c1s, .95)], "P2_contrast_q05_q50_q95": [q(c2s, .05), q(c2s, .5), q(c2s, .95)]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["bank", "design"])
    ap.add_argument("--assurance", type=int, default=0, help="design: also replay this many task-resampled worlds")
    ap.add_argument("--envs", nargs=2, default=["Trap", "Easy"]); ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--boards", type=int, default=36); ap.add_argument("--generations", type=int, default=12)
    ap.add_argument("--reps", type=int, default=2000); ap.add_argument("--out", default=None)
    ap.add_argument("--sim-seed", type=int, default=20261011); ap.add_argument("--set-seed", type=int, default=20261012)
    a = ap.parse_args()
    if a.step == "bank":
        out = write_bank()
        print(len(out), "pools written to", BANK.relative_to(ROOT))
        return
    res = design(tuple(a.envs), a.seeds, a.boards, a.generations, a.reps, a.sim_seed, a.set_seed)
    if a.assurance:
        res["assurance_task_resampled"] = assurance(tuple(a.envs), a.seeds, a.boards, a.generations, res["P1_board"]["T_null_97_5"],
                                                    res["P2_advocate_given_board"]["T_null_97_5"], a.assurance)
    txt = json.dumps(res, indent=1)
    if a.out:
        (ROOT / a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()

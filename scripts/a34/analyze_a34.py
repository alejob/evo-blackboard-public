"""A34 analysis (registration: docs/exploratory_a34_variety_within_model_2026-10-11.md; fake-tested before it was run
on the data). Does an institution pay more on boards whose answers differ more?

Data: docs/a34_data/board_features_{luna,haiku}.jsonl (scripts/a34/features.py): every board of the live three-role
runs (A28, GPT-6 Luna; A33, Claude Haiku 5.5) with its outcomes (V voting among ten, B the plain board, A the triggered
advocate board, where each ran) and what the board looked like beforehand. Variety = the number of different answers
among the five posted (1 to 5); it does not use which answers are right.

Within a task every board is a random draw of ten of the model's banked answers, so boards of the same task differ in
variety by chance. The estimate is the pooled within-task slope: sum over tasks and boards of (x - task mean of x)
(y - task mean of y), over the same sum of squares of x. Differences between tasks (difficulty, how the model's answers
spread on that task) do not enter it. Intervals: task-clustered bootstrap, 10,000 draws, seed 20261011.

Primaries, per model:
  H1  board minus voting (boards where the plain board ran): slope on variety; supported if the interval is above 0.
  H2  advocate board minus plain board (boards where 3 or more posted answers agree and both ran; variety 1 to 3):
      slope on variety; supported if the interval is above 0.
Secondary (descriptive): the same by environment; the two sides of each difference; variety among the ten; the slopes
separately for boards with and without the right answer among the five posted; the payoffs at each level of variety;
and, on Trap, each model's payoff recomputed at the other model's mix of variety levels.
Usage: analyze_a34.py [--out FILE] [--draws 10000]"""
from __future__ import annotations
import argparse, collections, json, pathlib, random

ROOT = pathlib.Path(__file__).resolve().parents[2]
SEED, DRAWS = 20261011, 10000
MODELS = ("luna", "haiku")


def fe_slope(rows: list[dict], x, y, draws: int = DRAWS) -> dict | None:
    per: dict = collections.defaultdict(list)
    for r in rows:
        per[r["problem_id"]].append((float(x(r)), float(y(r))))
    stats = []
    for v in per.values():
        mx = sum(a for a, _ in v) / len(v); my = sum(b for _, b in v) / len(v)
        stats.append((sum((a - mx) * (b - my) for a, b in v), sum((a - mx) ** 2 for a, _ in v)))
    sxx = sum(s[1] for s in stats)
    if not stats or sxx == 0:
        return None
    rng = random.Random(SEED); n = len(stats); d = []
    for _ in range(draws):
        num = den = 0.0
        for _ in range(n):
            s = stats[rng.randrange(n)]; num += s[0]; den += s[1]
        if den > 0:
            d.append(num / den)
    d.sort()
    lo, hi = d[int(0.025 * len(d))], d[int(0.975 * len(d)) - 1]
    return {"slope": round(sum(s[0] for s in stats) / sxx, 4), "lo": round(lo, 4), "hi": round(hi, 4), "supported": lo > 0,
            "boards": len(rows), "tasks": n, "tasks_with_variation": sum(s[1] > 0 for s in stats)}


def mean_boot(rows: list[dict], y, draws: int = DRAWS) -> list | None:
    per: dict = collections.defaultdict(list)
    for r in rows:
        per[r["problem_id"]].append(float(y(r)))
    ts = sorted(per)
    if not ts:
        return None
    sums = [sum(per[t]) for t in ts]; cnts = [len(per[t]) for t in ts]; rng = random.Random(SEED); d = []
    for _ in range(draws):
        idx = [rng.randrange(len(ts)) for _ in ts]
        d.append(sum(sums[i] for i in idx) / sum(cnts[i] for i in idx))
    d.sort()
    return [round(sum(sums) / sum(cnts), 4), round(d[int(0.025 * draws)], 4), round(d[int(0.975 * draws) - 1], 4)]


def levels(rows: list[dict], y, draws: int) -> dict:
    out = {}
    for k in sorted({r["distinct5"] for r in rows}):
        S = [r for r in rows if r["distinct5"] == k]
        out[str(k)] = {"boards": len(S), "tasks": len({r["problem_id"] for r in S}), "share": round(len(S) / len(rows), 4), "payoff": mean_boot(S, y, draws)}
    return out


def standardized(target: list[dict], weights_from: list[dict], y, draws: int) -> dict:
    """The target model's mean payoff if its boards had the other model's mix of variety levels (levels the target
    lacks are left out and the weights rescaled; `weight_covered` says how much of the other model's mix that is)."""
    w = collections.Counter(r["distinct5"] for r in weights_from); have = {r["distinct5"] for r in target}
    lv = sorted(k for k in w if k in have); tot = sum(w[k] for k in lv)
    per: dict = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0]))
    for r in target:
        c = per[r["problem_id"]][r["distinct5"]]; c[0] += float(y(r)); c[1] += 1
    ts = sorted(per)

    def value(sample) -> float | None:
        out = 0.0
        for k in lv:
            s = sum(per[t][k][0] for t in sample if k in per[t]); n = sum(per[t][k][1] for t in sample if k in per[t])
            if n == 0:
                return None
            out += w[k] / tot * s / n
        return out
    rng = random.Random(SEED); d = [v for v in (value([ts[rng.randrange(len(ts))] for _ in ts]) for _ in range(draws)) if v is not None]
    d.sort()
    return {"value": round(value(ts), 4), "lo": round(d[int(0.025 * len(d))], 4), "hi": round(d[int(0.975 * len(d)) - 1], 4),
            "weight_covered": round(tot / sum(w.values()), 4), "levels": lv}


def b_minus_v(r): return r["B"] - r["V"]
def a_minus_b(r): return r["A"] - r["B"]
def variety(r): return r["distinct5"]


def one_model(F: list[dict], draws: int) -> dict:
    R1 = [r for r in F if r["B"] is not None]
    R2 = [r for r in F if r["consensus"] and r["A"] is not None and r["B"] is not None]
    res = {"boards": len(F), "tasks": len({r["problem_id"] for r in F}),
           "H1_board_minus_voting": {"all": fe_slope(R1, variety, b_minus_v, draws)},
           "H2_advocate_minus_board": {"all": fe_slope(R2, variety, a_minus_b, draws)},
           "sides": {"voting_on_variety_all_boards": fe_slope(F, variety, lambda r: r["V"], draws),
                     "board_on_variety": fe_slope(R1, variety, lambda r: r["B"], draws),
                     "plain_board_on_variety_consensus": fe_slope(R2, variety, lambda r: r["B"], draws),
                     "advocate_board_on_variety_consensus": fe_slope(R2, variety, lambda r: r["A"], draws)},
           "H1_variety_among_ten": fe_slope(R1, lambda r: r["distinct10"], b_minus_v, draws), "by_reach": {}, "levels": {}}
    for e in ("Trap", "Easy"):
        res["H1_board_minus_voting"][e] = fe_slope([r for r in R1 if r["env"] == e], variety, b_minus_v, draws)
        res["H2_advocate_minus_board"][e] = fe_slope([r for r in R2 if r["env"] == e], variety, a_minus_b, draws)
        res["levels"][e] = {"board_minus_voting": levels([r for r in R1 if r["env"] == e], b_minus_v, draws),
                            "advocate_minus_board": levels([r for r in R2 if r["env"] == e], a_minus_b, draws)}
    for name, keep in (("right_answer_posted", lambda r: r["right5"] > 0), ("right_answer_not_posted", lambda r: r["right5"] == 0)):
        res["by_reach"][name] = {"H1": fe_slope([r for r in R1 if keep(r)], variety, b_minus_v, draws),
                                 "H2": fe_slope([r for r in R2 if keep(r)], variety, a_minus_b, draws)}
    return res


def analyze(F: dict[str, list[dict]], draws: int = DRAWS) -> dict:
    res: dict = {"note": __doc__.split("\n")[0]}
    for m in MODELS:
        res[m] = one_model(F[m], draws)
    cross: dict = {}
    for name, y, keep in (("board_minus_voting", b_minus_v, lambda r: r["B"] is not None),
                          ("advocate_minus_board", a_minus_b, lambda r: r["consensus"] and r["A"] is not None and r["B"] is not None)):
        T = {m: [r for r in F[m] if r["env"] == "Trap" and keep(r)] for m in MODELS}
        cross[name] = {"luna_actual": mean_boot(T["luna"], y, draws), "haiku_actual": mean_boot(T["haiku"], y, draws),
                       "haiku_at_lunas_variety": standardized(T["haiku"], T["luna"], y, draws),
                       "luna_at_haikus_variety": standardized(T["luna"], T["haiku"], y, draws),
                       "mean_variety": {m: round(sum(r["distinct5"] for r in T[m]) / len(T[m]), 3) for m in MODELS if T[m]}}
    res["trap_at_the_other_models_variety"] = cross
    return res


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=None); ap.add_argument("--draws", type=int, default=DRAWS)
    a = ap.parse_args()
    F = {m: [json.loads(line) for line in open(ROOT / f"docs/a34_data/board_features_{m}.jsonl")] for m in MODELS}
    txt = json.dumps(analyze(F, a.draws), indent=1)
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True); (ROOT / a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()

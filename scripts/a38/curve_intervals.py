"""A38 (descriptive): the reasons-and-confidence board against voting on the same pools, with task-clustered
intervals, for Gemma 4 31B (Cerberos, 10 and 25 agents), Claude Haiku 5.5 (10 and 25 agents) and GPT-6 Luna
(10 agents), on the same three task lists. Computed after all three models' curves were published; nothing here
was registered in advance.

Per pool: board (`half_all_prc`; Luna's A10 key `5+5_all_prc`) minus voting among all N (`voting`; Luna's
`pure_sampling_10`), both 0/1, on the same N blind proposals. Estimate: the mean over pools; interval: task-clustered
bootstrap (tasks resampled with replacement within each set), 10,000 draws, seed 20261020.
Sets: each curve list, the two ARC-AGI-1 lists together, and all 158 tasks; and each model's own middle band, the
tasks whose in-run single-agent rate on that curve is between .05 and .50.
Usage: python scripts/a38/curve_intervals.py [--out docs/a38_data/intervals.json]"""
from __future__ import annotations
import argparse, collections, json, pathlib, random

ROOT = pathlib.Path(__file__).resolve().parents[2]
LISTS = ("arc1", "arc1_mid", "arc2")
GEMMA = "runs/a16/cerberos/kevin_handoff_20261020/curve{n}_{lst}/rows.jsonl"
HAIKU = "docs/a30_data/curve{n}_{lst}/rows.jsonl"
LUNA10 = "docs/a10_data/curve_rows/curve_{lst}_rows.jsonl"
DRAWS, SEED = 10000, 20261020


def rows(path: str) -> list[dict]:
    return [json.loads(line) for line in open(ROOT / path) if line.strip()]


def pools(model: str, n: int, lst: str) -> list[dict]:
    """[{task, d (board minus voting), V, B, solo}] for one curve list."""
    if model == "luna":
        rs = rows(LUNA10.format(lst=lst)); vk, bk, kk = "pure_sampling_10", "5+5_all_prc", "k10"
    else:
        rs = rows((GEMMA if model == "gemma" else HAIKU).format(n=n, lst=lst)); vk, bk, kk = "voting", "half_all_prc", "k_all"
    return [{"task": r["problem_id"], "V": int(bool(r[vk])), "B": int(bool(r[bk])), "d": int(bool(r[bk])) - int(bool(r[vk])),
             "k": r[kk], "n": n} for r in rs]


def boot(ps: list[dict], key: str = "d") -> list | None:
    per = collections.defaultdict(list)
    for p in ps:
        per[p["task"]].append(p[key])
    ts = sorted(per)
    if not ts:
        return None
    s = [sum(per[t]) for t in ts]; c = [len(per[t]) for t in ts]; rng = random.Random(SEED); d = []
    for _ in range(DRAWS):
        idx = [rng.randrange(len(ts)) for _ in ts]
        d.append(sum(s[i] for i in idx) / sum(c[i] for i in idx))
    d.sort()
    return [round(sum(s) / sum(c), 4), round(d[int(0.025 * DRAWS)], 4), round(d[int(0.975 * DRAWS) - 1], 4)]


def middle(ps: list[dict]) -> list[dict]:
    per = collections.defaultdict(list)
    for p in ps:
        per[p["task"]].append(p["k"] / p["n"])
    keep = {t for t, xs in per.items() if 0.05 <= sum(xs) / len(xs) <= 0.50}
    return [p for p in ps if p["task"] in keep]


def block(ps: list[dict]) -> dict:
    return {"tasks": len({p["task"] for p in ps}), "pools": len(ps), "voting": round(sum(p["V"] for p in ps) / len(ps), 4),
            "board": round(sum(p["B"] for p in ps) / len(ps), 4), "board_minus_voting": boot(ps)}


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="docs/a38_data/intervals.json")
    a = ap.parse_args()
    res: dict = {"note": __doc__.split("\n")[0]}
    for model, sizes in (("gemma", (10, 25)), ("haiku", (10, 25)), ("luna", (10,))):
        for n in sizes:
            by = {lst: pools(model, n, lst) for lst in LISTS}
            sets = {**by, "arc1_both": by["arc1"] + by["arc1_mid"], "all": by["arc1"] + by["arc1_mid"] + by["arc2"]}
            out = {name: block(ps) for name, ps in sets.items()}
            out["middle_band"] = {name: block(middle(ps)) for name, ps in (("arc1_both", sets["arc1_both"]), ("arc2", by["arc2"]), ("all", sets["all"]))}
            res[f"{model}_{n}"] = out
    (ROOT / a.out).write_text(json.dumps(res, indent=1))
    f = lambda x: f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"   # noqa: E731
    for key, out in res.items():
        if key == "note":
            continue
        print(key)
        for name in ("arc1", "arc1_mid", "arc2", "all"):
            b = out[name]; print(f"   {name:9} {b['tasks']:3} tasks {b['pools']:3} pools  voting {100 * b['voting']:5.1f}  board {100 * b['board']:5.1f}  board-voting {f(b['board_minus_voting'])}")
        for name, b in out["middle_band"].items():
            print(f"   middle band {name:9} {b['tasks']:3} tasks {b['pools']:3} pools  voting {100 * b['voting']:5.1f}  board {100 * b['board']:5.1f}  board-voting {f(b['board_minus_voting'])}")


if __name__ == "__main__":
    main()

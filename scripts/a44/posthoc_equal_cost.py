"""A44 check added after the results (2026-10-27; not registered, so it can motivate a registered test but not stand as
one). The second round's judges wrote fewer output tokens than the extra judges, so at equal calls review was cheaper.
This asks whether review beats more judges at equal cost: the second round's vote against the vote of the five judges
plus k of the five extra judges, averaged over every k-subset (order kept, so ties go to the earliest judge as
everywhere; failed calls abstain), for k = 0 to 5 (k = 0 is the five's vote, k = 5 the registered ten). Cost is the
second round's output tokens per split board, and its price at the run's tier, in extra judges' worth.
Task-clustered bootstrap as the registered analysis (A40's code, 10,000 resamples, seed 20261026).

    python scripts/a44/posthoc_equal_cost.py --out docs/a44_data/posthoc_equal_cost.json"""
from __future__ import annotations
import argparse, collections, itertools, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evo_blackboard.benchmarks.arc_agi import plurality_vote  # noqa: E402
from scripts.a40.analyze_a40 import clustered  # noqa: E402
from scripts.a43.analyze_a43 import _mean  # noqa: E402
from scripts.a44.resend_sleep import final_records  # noqa: E402
from scripts.a44.second_round import N, key, setup, split  # noqa: E402

PRICE = {"luna": (0.05, 0.25), "haiku": (0.5, 2.5)}   # per million tokens, prompt and output; only the ratio matters


def one(ms: str, draws: int) -> dict:
    units, tasks, posted2 = setup(ms)
    fin = final_records([json.loads(l) for l in open(ROOT / "runs/a44" / ms / "calls.jsonl") if l.strip()])
    rows = [json.loads(l) for l in open(ROOT / "runs/a44" / ms / "rows.jsonl") if l.strip()]
    assert len(rows) == len(units)
    tok = collections.defaultdict(lambda: [0, 0])
    for u, r in zip(units, rows):
        ans = tasks[u["problem_id"]].test_output; g1 = [p["grid"] for p in posted2[key(u)]]
        if split(posted2[key(u)]):
            gx = [fin[(u["part"], u["problem_id"], u["board"], "extra_judge", j)].get("grid") for j in range(N)]
            r["_k"] = {k: _mean(plurality_vote(g1 + list(s))[0] == ans for s in itertools.combinations(gx, k)) for k in range(N + 1)}
            for role in ("second_round", "extra_judge"):
                for j in range(N):
                    c = fin[(u["part"], u["problem_id"], u["board"], role, j)]
                    tok[role][0] += c.get("prompt_tokens") or 0; tok[role][1] += c.get("completion_tokens") or 0
        else:
            r["_k"] = {k: float(r["first_correct"]) for k in range(N + 1)}
        assert r["_k"][0] == r["first_correct"] and r["_k"][N] == r["ten_correct"]
    pi, po = PRICE[ms]
    cost = {role: (p * pi + c * po) for role, (p, c) in tok.items()}
    out = {"second_round_in_extra_judges": {"output_tokens": round(N * tok["second_round"][1] / tok["extra_judge"][1], 2),
                                            "price": round(N * cost["second_round"] / cost["extra_judge"], 2)}, "parts": {}}
    for part in sorted({u["part"] for u in units}):
        rr = [r for r in rows if r["part"] == part]
        out["parts"][part] = {"boards": len(rr), "five_plus_k": {k: _mean(r["_k"][k] for r in rr) for k in range(N + 1)},
                              "second_round": _mean(r["second_correct"] for r in rr),
                              "second_minus_five_plus_k": {k: clustered(rr, lambda r, k=k: r["second_correct"] - r["_k"][k], draws) for k in range(N + 1)}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=10_000); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {ms: one(ms, a.draws) for ms in ("luna", "haiku")}
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

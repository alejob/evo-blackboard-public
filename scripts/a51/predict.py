"""A51, the prediction (registration: docs/exploratory_a51_owned_hardware_2026-11-05.md): what step 2 should find, computed
from step 1's measured speeds and token counts alone, before any step-2 call. The sizing addendum fixes its output.

The model. Each GPU writes theta(m) tokens a second in all when m requests run, split evenly among them (a batching
server); at most M run at once and the rest wait, first come first served. theta(m): step 1's points (mean running,
throughput) at 1, 5 and 10 in flight, then October's at 16 in flight (215.5 tokens a second with 13.8 running), linear
in between and flat beyond; M = 14, October's largest mean running count. Prefill is left out.
Token counts. Each proposer, deliberator and conversation first round draws from step 1's answered calls (the curves'
proposer format on the 40-task screen; A40's Gemma judges averaged 8,306 output tokens, close to these). A later round k
draws the same and scales it by A50's ratio of round-k to round-1 output tokens, Luna's and Haiku's averaged.
The race at load L: N pools, L in flight, the board on GPU A and the conversation on GPU B, A49's rules (the
deliberators start when all 5 proposers are back; the conversation stops at its first round ending after T_B, at most 16
rounds). The conversation alone: 16 in flight on one GPU, each running the rounds it had answered by T_B at load 1.
Outputs, averaged over R repetitions: mean T_B and T_P; the conversation's mean matched round and mean time to rounds 1,
2 and 3; each GPU's tokens a second; tasks per GPU-hour by the analysis's steady-window rule ((N - L) pools over the
time from the L-th launch to the last); and the conversation alone's tasks per GPU-hour over the board's at load 6.
Without step 1's data (--illustrative) it uses a curve through October's two unsaturated points and a spread of
answer lengths around October's mean (8,700 tokens): an illustration only, never the registered prediction.

Sizing (--budget G, the GPU-hours Alejandro makes available for step 2): N is the largest multiple of 5, at most 107,
whose predicted step-2 GPU-hours (two GPUs for each race load for its whole run, one for the conversation alone, plus a
2-problem smoke test at load 1) fit G; under 30, there is no step 2.

    python scripts/a51/predict.py --budget <G> [--reps 100]      (the addendum: sizing, then the prediction at that N)
    python scripts/a51/predict.py --illustrative [--problems N]   (October's curve, before step 1)"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import random
import statistics

ROOT = pathlib.Path(__file__).resolve().parents[2]
LOADS = (1, 3, 6)
MAX_ROUNDS, CONVERSATIONS_IN_FLIGHT, M = 16, 16, 14
SMOKE, MIN_PROBLEMS = 2, 30
OCTOBER_16 = (13.78125, 215.4708976035436)
SEED = 20261105


def a50_round_ratios() -> list[float]:
    """ratio[k] for k = 1..16: mean round-k output tokens / mean round-1 output tokens in A50, Luna's and Haiku's averaged."""
    per = []
    for ms in ("luna", "haiku"):
        rows = [json.loads(x) for x in (ROOT / f"docs/a50_data/{ms}_rows.jsonl").read_text().splitlines() if x.strip()]
        r1 = statistics.mean(r["c_round_completion"][0] for r in rows)
        per.append([statistics.mean(v) / r1 if (v := [r["c_round_completion"][k] for r in rows if len(r["c_round_completion"]) > k]) else None
                    for k in range(MAX_ROUNDS)])
    return [statistics.mean(x for x in col if x is not None) for col in zip(*per)]


def make_theta(points: list[tuple[float, float]]):
    pts = sorted([(0.0, 0.0)] + points)

    def theta(m: int) -> float:
        m = min(m, M)
        for (m0, t0), (m1, t1) in zip(pts, pts[1:]):
            if m <= m1:
                return t0 + (t1 - t0) * (m - m0) / (m1 - m0) if m1 > m0 else t1
        return pts[-1][1]
    return theta


class GPU:
    """Processor sharing: the running requests share theta(m); the rest wait in line."""
    def __init__(self, theta) -> None:
        self.theta = theta; self.running: list[list] = []; self.waiting: collections.deque = collections.deque(); self.written = 0.0

    def submit(self, tokens: float, done) -> None:
        self.waiting.append([float(tokens), done]); self.admit()

    def admit(self) -> None:
        while self.waiting and len(self.running) < M:
            self.running.append(self.waiting.popleft())

    def rate(self) -> float:
        return self.theta(len(self.running)) / len(self.running) if self.running else 0.0

    def next_dt(self) -> float:
        return min(j[0] for j in self.running) / self.rate() if self.running else math.inf

    def advance(self, dt: float) -> None:
        r = self.rate()
        for j in self.running:
            j[0] -= r * dt; self.written += r * dt

    def pop_done(self) -> list:
        done = [j for j in self.running if j[0] <= 1e-6]
        self.running = [j for j in self.running if j[0] > 1e-6]; self.admit()
        return [j[1] for j in done]


def run_events(gpus: list[GPU]) -> float:
    t = 0.0
    while True:
        dt = min(g.next_dt() for g in gpus)
        if dt == math.inf:
            return t
        for g in gpus:
            g.advance(dt)
        t += dt
        for g in gpus:
            for cb in g.pop_done():
                cb(t)


def steady_rate(launches: list[float], width: int) -> float | None:
    """Tasks per hour: the pools launched after the first `width`, over the time from the width-th launch to the last."""
    ls = sorted(launches)
    if len(ls) <= width or ls[-1] <= ls[width - 1]:
        return None
    return (len(ls) - width) / (ls[-1] - ls[width - 1]) * 3600


def race(load: int, n: int, theta, draw, ratio, rng: random.Random) -> dict:
    a, b = GPU(theta), GPU(theta); pools: list[dict] = []; launches: list[float] = []

    def start(t: float) -> None:
        p = {"t0": t, "props": 5, "dels": 5, "TP": None, "TB": None, "rounds": [], "conv_done": False, "done": False}
        pools.append(p); launches.append(t)
        for _ in range(5):
            a.submit(draw(rng), lambda t, p=p: proposer(p, t))
        b.submit(draw(rng), lambda t, p=p: rnd(p, 1, t))

    def proposer(p, t):
        p["props"] -= 1
        if p["props"] == 0:
            p["TP"] = t - p["t0"]
            for _ in range(5):
                a.submit(draw(rng), lambda t, p=p: deliberator(p, t))

    def deliberator(p, t):
        p["dels"] -= 1
        if p["dels"] == 0:
            p["TB"] = t - p["t0"]; finish(p, t)

    def rnd(p, k, t):
        p["rounds"].append(t - p["t0"])
        if (p["TB"] is not None and t - p["t0"] > p["TB"]) or k == MAX_ROUNDS:
            p["conv_done"] = True; finish(p, t)
        else:
            b.submit(draw(rng) * ratio[k], lambda t, p=p, k=k + 1: rnd(p, k, t))

    def finish(p, t):
        if p["TB"] is not None and p["conv_done"] and not p["done"]:
            p["done"] = True
            if len(pools) < n:
                start(t)
    for _ in range(min(load, n)):
        start(0.0)
    makespan = run_events([a, b])
    matched = [sum(e <= p["TB"] for e in p["rounds"]) for p in pools]
    return {"T_B": statistics.mean(p["TB"] for p in pools), "T_P": statistics.mean(p["TP"] for p in pools),
            "matched_round": statistics.mean(matched), "matched_rounds": matched,
            "c_time_to_round": {k: statistics.mean(p["rounds"][k - 1] for p in pools if len(p["rounds"]) >= k) for k in (1, 2, 3)
                                if any(len(p["rounds"]) >= k for p in pools)},
            "board_gpu_tokens_per_s": a.written / makespan, "conversation_gpu_tokens_per_s": b.written / makespan,
            "pools_per_hour": steady_rate(launches, min(load, n)), "makespan_h": makespan / 3600}


def alone(rounds: list[int], theta, draw, ratio, rng: random.Random) -> dict:
    g = GPU(theta); launches: list[float] = []; queue = collections.deque(rounds); ends: list[float] = []

    def start(t: float) -> None:
        k_max = queue.popleft(); t0 = t; launches.append(t)
        g.submit(draw(rng), lambda t: rnd(1, k_max, t0, t))

    def rnd(k, k_max, t0, t):
        if k == k_max:
            ends.append(t - t0)
            if queue:
                start(t)
        else:
            g.submit(draw(rng) * ratio[k], lambda t: rnd(k + 1, k_max, t0, t))
    for _ in range(min(CONVERSATIONS_IN_FLIGHT, len(rounds))):
        start(0.0)
    makespan = run_events([g])
    return {"T_C": statistics.mean(ends), "gpu_tokens_per_s": g.written / makespan,
            "pools_per_hour": steady_rate(launches, min(CONVERSATIONS_IN_FLIGHT, len(rounds))), "makespan_h": makespan / 3600}


def predict(points: list[tuple[float, float]], tokens: list[int], n: int, reps: int, ratio: list[float] | None = None) -> dict:
    theta = make_theta(points); ratio = ratio or a50_round_ratios()
    draw = lambda rng: rng.choice(tokens)  # noqa: E731
    rng = random.Random(SEED); acc: dict = collections.defaultdict(list)
    for _ in range(reps):
        k1 = None
        for load in LOADS:
            r = race(load, n, theta, draw, ratio, rng)
            if load == 1:
                k1 = [max(1, k) for k in r["matched_rounds"]]
            acc[load].append(r)
        acc["alone"].append(alone(k1, theta, draw, ratio, rng))
    mean = lambda xs: statistics.mean(x for x in xs if x is not None) if any(x is not None for x in xs) else None  # noqa: E731
    out = {"loads": {}, "inputs": {"theta_points": points, "M": M, "answer_tokens_mean": statistics.mean(tokens), "problems": n, "reps": reps,
                                   "round_ratios": [round(x, 4) for x in ratio], "seed": SEED}}
    for load in LOADS:
        rs = acc[load]
        out["loads"][str(load)] = {"T_B_s": mean([r["T_B"] for r in rs]), "T_P_s": mean([r["T_P"] for r in rs]),
                                   "matched_round": mean([r["matched_round"] for r in rs]),
                                   "c_time_to_round_s": {k: mean([r["c_time_to_round"].get(k) for r in rs]) for k in (1, 2, 3)},
                                   "board_gpu_tokens_per_s": mean([r["board_gpu_tokens_per_s"] for r in rs]),
                                   "conversation_gpu_tokens_per_s": mean([r["conversation_gpu_tokens_per_s"] for r in rs]),
                                   "pools_per_board_gpu_hour": mean([r["pools_per_hour"] for r in rs]),
                                   "gpu_hours": 2 * mean([r["makespan_h"] for r in rs])}
    al = acc["alone"]
    out["conversation_alone"] = {"T_C_s": mean([r["T_C"] for r in al]), "gpu_tokens_per_s": mean([r["gpu_tokens_per_s"] for r in al]),
                                 "pools_per_gpu_hour": mean([r["pools_per_hour"] for r in al]), "gpu_hours": mean([r["makespan_h"] for r in al])}
    smoke = 2 * out["loads"]["1"]["gpu_hours"] * SMOKE / n
    out["gpu_hours"] = {"smoke": smoke, "total": smoke + sum(r["gpu_hours"] for r in out["loads"].values()) + out["conversation_alone"]["gpu_hours"]}
    b1, b6 = out["loads"]["1"]["T_B_s"], out["loads"]["6"]["T_B_s"]
    out["headline"] = {"T_B_ratio_3_over_1": out["loads"]["3"]["T_B_s"] / b1, "T_B_ratio_6_over_1": b6 / b1,
                       "conversation_alone_over_board_at_6_tasks_per_gpu_hour":
                           out["conversation_alone"]["pools_per_gpu_hour"] / out["loads"]["6"]["pools_per_board_gpu_hour"]}
    return out


def size(points, tokens, budget: float, reps: int = 20) -> dict:
    """The registered rule: N = the largest multiple of 5, at most 107, whose predicted step-2 GPU-hours (smoke included)
    fit the budget; below 30, no step 2."""
    tried = {}
    for n in range(105, MIN_PROBLEMS - 1, -5):
        tried[n] = predict(points, tokens, n, reps)["gpu_hours"]["total"]
        if tried[n] <= budget:
            return {"budget_gpu_hours": budget, "problems": n, "predicted_gpu_hours": tried[n], "tried": tried}
    return {"budget_gpu_hours": budget, "problems": None, "predicted_gpu_hours": None, "tried": tried, "reading": "no step 2: under 30 problems fit"}


def inputs_from_step1(path: pathlib.Path, calls_path: pathlib.Path) -> tuple[list, list]:
    s = json.loads(path.read_text())
    points = [(r["running"], r["throughput"]) for r in s["levels"] if r["running"]] + [OCTOBER_16]
    calls = [json.loads(x) for x in calls_path.read_text().splitlines() if x.strip()]
    tokens = [c["tokens"] for c in calls if c.get("ok") and not c.get("length_out") and c.get("tokens")]
    return points, tokens


def illustrative_inputs() -> tuple[list, list]:
    """October's curve (603 m / (m + 25.3) through 145 at 8 and 215 at 14) and log-normal lengths around 8,700 tokens."""
    rng = random.Random(1)
    points = [(m, 603.0 * m / (m + 25.3)) for m in (1, 5, 10)] + [OCTOBER_16]
    tokens = [int(min(32768, max(500, rng.lognormvariate(math.log(8700) - 0.18, 0.6)))) for _ in range(2000)]
    return points, tokens


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--slowdown", default="docs/a51_data/slowdown.json")
    ap.add_argument("--calls", default="docs/a51_data/slowdown_calls.jsonl")
    ap.add_argument("--problems", type=int, default=40)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--illustrative", action="store_true")
    ap.add_argument("--budget", type=float, default=None, help="GPU-hours available for step 2: apply the sizing rule first")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    points, tokens = illustrative_inputs() if a.illustrative else inputs_from_step1(ROOT / a.slowdown, ROOT / a.calls)
    sizing = size(points, tokens, a.budget) if a.budget is not None else None
    if sizing and sizing["problems"] is None:
        print(json.dumps(sizing, indent=1)); return
    n = sizing["problems"] if sizing else a.problems
    res = {"illustrative": a.illustrative, "sizing": sizing, **predict(points, tokens, n, a.reps)}
    out = ROOT / (a.out or ("docs/a51_data/prediction_illustrative.json" if a.illustrative else "docs/a51_data/prediction.json"))
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1) + "\n")
    for load, r in res["loads"].items():
        print(f"load {load}: T_B {r['T_B_s'] / 60:5.1f} min (proposers {r['T_P_s'] / 60:5.1f}), conversation at round "
              f"{r['matched_round']:4.1f} by then; board GPU {r['board_gpu_tokens_per_s']:5.0f} tok/s, "
              f"{r['pools_per_board_gpu_hour'] or 0:4.1f} pools per board-GPU hour")
    c = res["conversation_alone"]
    print(f"conversation alone, 16 in flight: {c['pools_per_gpu_hour']:4.1f} pools per GPU hour, {c['gpu_tokens_per_s']:5.0f} tok/s; "
          f"headline {json.dumps({k: round(v, 3) for k, v in res['headline'].items()})}")
    print(f"{n} problems: predicted step-2 GPU-hours {res['gpu_hours']['total']:.1f} (smoke {res['gpu_hours']['smoke']:.1f})")


if __name__ == "__main__":
    main()

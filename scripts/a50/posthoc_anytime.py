"""Post hoc, not registered (2026-11-02): the board's answer as its judges finish, and stopping rules, on A47, A49, A50.

    python scripts/a50/posthoc_anytime.py

Reads only committed data (docs/a47_data, docs/a49_data, docs/a50_data) and writes docs/a50_data/posthoc_anytime.json.
Write-up: docs/exploratory_timing_stop_rules_posthoc_2026-11-02.md.

For each board, every judge (A47) or deliberator (A49, A50) has an end time, measured from the common launch t0, and
an answer. Rules for when the board answers:
  full    the registered answer: plurality of all five (ties to the lowest slot), at the last one's end.
  q3      the moment three finished votes agree. With five voters three is a guaranteed plurality, so the answer is
          the full board's answer (asserted); if three never agree, the board waits for all five.
  firstK  plurality (ties to the lowest slot) of the first K to finish, at the K-th end (K = 1..5).
  pvote   A49 and A50 only: the proposers' plurality at T_P, with no deliberation.
The one-context arm's answer at time t is its latest answered round ended by t, and wrong before its first answer
(A49's and A50's D rule; for A47, A46's last-turn rule applied at t). Before anything new is computed, the full rule's
answer and time and the one-context arm's answer at the board's finish are checked against the logged values on
every board. Intervals: task-clustered bootstrap, 4,000 draws, seed 20261102."""
from __future__ import annotations

import json
import pathlib
import random
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "docs"
DRAWS, SEED = 4000, 20261102
RULES = ["full", "q3", "first1", "first2", "first3", "first4", "first5"]


def jl(path: pathlib.Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def plurality(votes: list[tuple[int, str | None]]) -> str | None:
    """votes: (slot, answer key or None). Most frequent key; ties to the lowest slot; None abstains."""
    counts: dict[str, tuple[int, int]] = {}
    for slot, key in sorted(votes):
        if key is not None:
            n, first = counts.get(key, (0, slot))
            counts[key] = (n + 1, first)
    if not counts:
        return None
    best = max(n for n, _ in counts.values())
    return min((first, k) for k, (n, first) in counts.items() if n == best)[1]


def board_rules(voters: list[tuple[int, float, str | None]], right: str) -> dict[str, tuple[float, bool]]:
    """voters: (slot, end time, answer key). Returns {rule: (time, board right)}."""
    order = sorted(voters, key=lambda v: (v[1], v[0]))
    full = plurality([(s, k) for s, _, k in voters])
    out = {"full": (max(t for _, t, _ in voters), full is not None and full == right)}
    out["q3"] = out["full"]
    tally: dict[str, int] = defaultdict(int)
    for _, t, k in order:
        if k is None:
            continue
        tally[k] += 1
        if tally[k] == 3:
            assert k == full, "three agreeing votes of five must be the full plurality"
            out["q3"] = (t, k == right)
            break
    for n in range(1, 6):
        ans = plurality([(s, k) for s, _, k in order[:n]])
        out[f"first{n}"] = (order[n - 1][1], ans is not None and ans == right)
    return out


def conv_at(rounds: list[tuple[float, bool]], t: float) -> bool:
    """rounds: (end time, right) of answered rounds, in order. Whether the latest one ended by t was right."""
    done = [ok for end, ok in rounds if end <= t + 1e-9]
    return bool(done[-1]) if done else False


def key_of(rec: dict) -> str | None:
    if rec.get("call_failed") or rec.get("grid") is None:
        return None
    return "RIGHT" if rec.get("exact") else rec["grid"]


def last_attempts(records: list[dict], key) -> dict:
    out: dict = {}
    for r in records:
        k = key(r)
        if k not in out or r["attempt"] > out[k]["attempt"]:
            out[k] = r
    return out


def load_a47(ms: str) -> list[dict]:
    d = DATA / "a47_data"
    t0 = {(r["part"], r["problem_id"], r["board"]): r["t0_mono"] for r in jl(d / f"{ms}_launches.jsonl")}
    judges = last_attempts(jl(d / f"{ms}_judge_grids.jsonl"), lambda r: (r["part"], r["problem_id"], r["board"], r["slot"]))
    turn_end: dict = {}
    for a in jl(d / f"{ms}_attempts.jsonl"):
        if a["arm"] == "C" and a["ok"]:
            k = (a["problem_id"], a["board"], a["turn"])  # the committed attempts carry no part; A47 is natural only
            turn_end[k] = max(turn_end.get(k, 0.0), a["end_mono"])
    boards = []
    for r in jl(d / f"{ms}_rows.jsonl"):
        b = (r["part"], r["problem_id"], r["board"])
        voters = [(s, r["g_judge_end"][s], key_of(judges[b + (s,)])) for s in range(5)]
        rules = board_rules(voters, "RIGHT")
        assert rules["full"][1] == r["g_vote_correct"] and abs(rules["full"][0] - r["T_G"]) < 1e-3, b
        rounds = [(turn_end[(r["problem_id"], r["board"], n)] - t0[b], bool(ok)) for n, ok in enumerate(r["turns_correct"], 1)]
        assert not rounds or rounds[-1][1] == r["final_correct"], b
        assert all(x[0] <= y[0] for x, y in zip(rounds, rounds[1:])), b
        boards.append({"task": r["problem_id"], "rules": rules, "rounds": rounds, "T_C": r["T_C"]})
    return boards


def load_timed(study: str, ms: str) -> list[dict]:
    d = DATA / f"{study}_data"
    t0 = {(r["problem_id"], r["pool"]): r["t0_mono"] for r in jl(d / f"{ms}_launches.jsonl")}
    calls = last_attempts([c for c in jl(d / f"{ms}_calls.jsonl") if c["phase"] in ("solve", "half_all_prc")],
                          lambda c: (c["problem_id"], c["pool"], c["phase"], c["slot"]))
    ends: dict = {}
    for a in jl(d / f"{ms}_attempts.jsonl"):
        if a["arm"] in ("solver", "deliberator"):
            k = (a["problem_id"], a["pool"], a["arm"], a["slot"])
            ends[k] = max(ends.get(k, 0.0), a["end_mono"])
    boards = []
    for r in jl(d / f"{ms}_rows.jsonl"):
        b = (r["problem_id"], r["pool"])
        def voter(phase, arm, s):
            return (s, ends[b + (arm, s)] - t0[b], key_of(calls[b + (phase, s)]))
        rules = board_rules([voter("half_all_prc", "deliberator", s) for s in range(5)], "RIGHT")
        assert rules["full"][1] == r["b_correct"] and abs(rules["full"][0] - r["T_B"]) < 1e-3, b
        rules["pvote"] = (r["T_P"], plurality([(s, k) for s, _, k in (voter("solve", "solver", s) for s in range(5))]) == "RIGHT")
        rounds = list(zip(r["c_round_end"], r["c_round_correct"]))
        assert conv_at(rounds, r["T_B"]) == r["c_tb_correct"], b
        boards.append({"task": r["problem_id"], "rules": rules, "rounds": rounds,
                       "single": sum(r["deliberators_correct"]) / 5})
    return boards


def curve(boards: list[dict]) -> dict:
    out = {}
    for rule in RULES + ["pvote"]:
        if rule not in boards[0]["rules"]:
            continue
        n = len(boards)
        t = sum(b["rules"][rule][0] for b in boards) / n
        acc = 100 * sum(b["rules"][rule][1] for b in boards) / n
        conv = 100 * sum(conv_at(b["rounds"], b["rules"][rule][0]) for b in boards) / n
        out[rule] = {"mean_seconds": round(t, 2), "board_pct": round(acc, 2), "one_context_pct_then": round(conv, 2),
                     "D": round(acc - conv, 2)}
    return out


def stats(boards: list[dict]) -> dict:
    n = len(boards)
    full = sum(b["rules"]["full"][0] for b in boards)
    q3 = sum(b["rules"]["q3"][0] for b in boards)
    s = {"time_saved_share": 1 - q3 / full,
         "D_full": 100 * sum(b["rules"]["full"][1] - conv_at(b["rounds"], b["rules"]["full"][0]) for b in boards) / n,
         "D_q3": 100 * sum(b["rules"]["q3"][1] - conv_at(b["rounds"], b["rules"]["q3"][0]) for b in boards) / n}
    if "T_C" in boards[0]:
        s["R_full"] = sum(b["T_C"] for b in boards) / full
        s["R_q3"] = sum(b["T_C"] for b in boards) / q3
    return s


def bootstrap(boards: list[dict]) -> dict:
    by = defaultdict(list)
    for b in boards:
        by[b["task"]].append(b)
    tasks = sorted(by)
    rng = random.Random(SEED)
    draws = defaultdict(list)
    for _ in range(DRAWS):
        for k, v in stats([b for t in (rng.choice(tasks) for _ in tasks) for b in by[t]]).items():
            draws[k].append(v)
    return {k: [sorted(v)[int(0.025 * DRAWS)], sorted(v)[int(0.975 * DRAWS) - 1]] for k, v in draws.items()}


def describe(boards: list[dict]) -> dict:
    n = len(boards)
    early = sum(b["rules"]["q3"][0] < b["rules"]["full"][0] - 1e-9 for b in boards)
    return {"boards": n, "tasks": len({b["task"] for b in boards}),
            "q3_before_last_share": round(early / n, 4),
            "mean_seconds_full": round(sum(b["rules"]["full"][0] for b in boards) / n, 2),
            "mean_seconds_q3": round(sum(b["rules"]["q3"][0] for b in boards) / n, 2),
            "estimates": {k: round(v, 4) for k, v in stats(boards).items()},
            "intervals_95": {k: [round(x, 4) for x in v] for k, v in bootstrap(boards).items()},
            "by_rule": curve(boards)}


def main() -> None:
    report = {"note": "post hoc, not registered; see the module docstring", "draws": DRAWS, "seed": SEED}
    for ms in ("luna", "haiku"):
        a47 = load_a47(ms)
        rows = jl(DATA / "a47_data" / f"{ms}_rows.jsonl")
        failed = [r["g_retried"] > 0 or r["c_retried"] > 0 or r["g_failed"] > 0 for r in rows]
        report[f"a47_{ms}"] = describe(a47)
        report[f"a47_{ms}"]["average_single_judge_pct"] = round(100 * sum(sum(r["g_judges_correct"]) for r in rows) / (5 * len(rows)), 2)
        clean = [b for b, f in zip(a47, failed) if not f]
        report[f"a47_{ms}"]["boards_with_a_failed_attempt"] = sum(failed)
        report[f"a47_{ms}"]["clean_boards"] = {k: round(v, 4) for k, v in stats(clean).items()} if clean else None
        saved = [b["rules"]["full"][0] - b["rules"]["q3"][0] for b in a47]
        report[f"a47_{ms}"]["saving_share_from_failed_boards"] = round(sum(s for s, f in zip(saved, failed) if f) / sum(saved), 4)
        a49, a50 = load_timed("a49", ms), load_timed("a50", ms)
        for name, bs in ((f"a50_{ms}", a50), (f"a49_a50_{ms}", a49 + a50)):
            report[name] = describe(bs)
            report[name]["average_single_deliberator_pct"] = round(100 * sum(b["single"] for b in bs) / len(bs), 2)
            stage = sum(b["rules"]["full"][0] - b["rules"]["pvote"][0] for b in bs) / len(bs)
            report[name]["mean_seconds_deliberation_step"] = round(stage, 2)
    out = DATA / "a50_data" / "posthoc_anytime.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    for name, r in report.items():
        if not isinstance(r, dict):
            continue
        e, ci = r["estimates"], r["intervals_95"]
        line = (f"{name}: {r['boards']} boards; wait {r['mean_seconds_full']}s -> {r['mean_seconds_q3']}s at three agreeing "
                f"({100 * e['time_saved_share']:.1f}% [{100 * ci['time_saved_share'][0]:.1f}, {100 * ci['time_saved_share'][1]:.1f}]);"
                f" D full {e['D_full']:+.1f}, D q3 {e['D_q3']:+.1f} [{ci['D_q3'][0]:+.1f}, {ci['D_q3'][1]:+.1f}]")
        if "R_full" in e:
            line += f"; R {e['R_full']:.2f} -> {e['R_q3']:.2f} [{ci['R_q3'][0]:.2f}, {ci['R_q3'][1]:.2f}]"
        print(line)
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

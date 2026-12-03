"""A44 amendment (2026-10-27, written before any A44 result was looked at; Kevin: "you can resend the calls from the
sleep"). The Mac slept for about an hour during the Luna run (about 07:24 to 08:18 Chile time). All 96 calls in flight
timed out when it woke ("API completion endpoint timed out"). 92 were first attempts and were sent again by the usual
retry; the other 4 were already retries, so they were lost. It slept again from about 09:18 to 09:26, with the same
result: 94 timed out, 90 retried, 4 lost. This resends those 8 (LOST) with the same prompts and seeds of their own,
then rebuilds the run's rows and summary with them. The run's own files are kept as *_before_resend.

    python scripts/a44/resend_sleep.py --run runs/a44/luna --mode live --step send      # the lost calls not yet resent
    python scripts/a44/resend_sleep.py --run runs/a44/luna --mode live --step rebuild   # after the run has finished

rebuild fails closed unless the rows rebuilt from the run's own calls reproduce its rows.jsonl exactly."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a19.common import DurableLog  # noqa: E402
from scripts.a40.sequential import MODEL_SETS, seed_parts  # noqa: E402
from scripts.a41.long_judge import SETTINGS, build_model  # noqa: E402
from scripts.a43.deep_board import SETTING  # noqa: E402
from scripts.a44.second_round import N, TransientRetry, board_rows, extra_judge, key, second_judge, setup, split, summarize  # noqa: E402

LOST = [("natural", "7ed72f31_01", 6, "second_round", 0), ("natural", "7ed72f31_01", 4, "second_round", 2),
        ("natural", "845d6e51_00", 2, "extra_judge", 3), ("natural", "845d6e51_00", 2, "second_round", 4),
        # second sleep, about 09:18 to 09:26 Chile time: 94 calls in flight timed out, 90 retried as usual, these 4 lost
        ("natural", "d59b0160_00", 9, "extra_judge", 3), ("natural", "d35bdbdc_00", 9, "second_round", 2),
        ("natural", "dc2aa30b_00", 4, "second_round", 1), ("natural", "d017b73f_00", 8, "extra_judge", 1)]
RESEND_SEED = 7_000_003   # added to the call's own seed, so the resend is a new draw
TAG = "sleep_2026-10-27"


def ckey(c: dict) -> tuple:
    return (c["part"], c["problem_id"], c["board"], c["role"], c["slot"])


def final_records(calls: list[dict]) -> dict[tuple, dict]:
    out: dict[tuple, dict] = {}
    for c in calls:
        if not c.get("is_retry_source"):
            if ckey(c) in out:
                raise SystemExit(f"two final records for {ckey(c)}")
            out[ckey(c)] = c
    return out


def resend_files(run: pathlib.Path) -> list[pathlib.Path]:
    return sorted(run.glob("resend_calls*.jsonl"))


def resent_records(run: pathlib.Path) -> list[dict]:
    return [json.loads(l) for p in resend_files(run) for l in p.read_text().splitlines() if l.strip()]


def check_lost(calls: list[dict]) -> None:
    fin = final_records(calls)
    for k in LOST:
        c = fin.get(k)
        if c is None or not c["call_failed"] or "timed out" not in (c.get("error") or ""):
            raise SystemExit(f"{k} is not a timed-out failure in this run; refusing")


def recs_for(units: list[dict], posted2: dict, fin: dict) -> dict:
    recs = {}
    for i, u in enumerate(units):
        if split(posted2[key(u)]):
            for role in ("second_round", "extra_judge"):
                for j in range(N):
                    recs[(i, role, j)] = fin[(u["part"], u["problem_id"], u["board"], role, j)]
    if len(recs) != len(fin):
        raise SystemExit(f"{len(fin)} final records against {len(recs)} jobs")
    return recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--step", choices=["send", "rebuild"], required=True)
    ap.add_argument("--provider-json", default='{"order":["openai/flex"],"allow_fallbacks":false}'); ap.add_argument("--call-cap", type=int, default=8)
    ap.add_argument("--price-in", type=float, default=0.05); ap.add_argument("--price-out", type=float, default=0.25)
    a = ap.parse_args()
    ms = "luna"; setting = SETTING[ms]; effort = SETTINGS[ms][setting]["effort"]; a.setting = setting
    run = pathlib.Path(a.run)
    units, tasks, posted2 = setup(ms)
    index = {key(u): (i, u) for i, u in enumerate(units)}
    if a.step == "send":
        src = run / "calls.jsonl" if (run / "calls.jsonl").exists() else run / "calls_partial.jsonl"
        check_lost([json.loads(l) for l in open(src) if l.strip()])
        done = {ckey(c) for c in resent_records(run) if not c.get("is_retry_source")}
        pending = [k for k in LOST if k not in done]
        if not pending:
            raise SystemExit(f"{run} already holds every lost call; refusing to resend twice")
        model = build_model(a, ms, MODEL_SETS[ms])
        if a.mode == "live":
            model = TransientRetry(model)
        files = resend_files(run)   # DurableLog opens its file afresh, so each send gets a file of its own
        log = DurableLog(run / (f"resend_calls_{len(files) + 1}.jsonl" if files else "resend_calls.jsonl"))
        for part, pid, board, role, j in pending:
            i, u = index[(part, pid, str(board))]
            meta = {"part": part, "board": board, "resend": TAG}
            fn = second_judge if role == "second_round" else extra_judge
            posted = posted2[key(u)] if role == "second_round" else u["posted"]
            r = fn(model, tasks[pid], posted, seed_parts(u), j, effort, meta, log, seed_offset=RESEND_SEED)
            print(part, pid, board, role, j, "failed" if r["call_failed"] else "answered", flush=True)
        log.close()
        return
    calls = [json.loads(l) for l in open(run / "calls.jsonl") if l.strip()]
    old_rows = (run / "rows.jsonl").read_text(); old_summary = json.loads((run / "summary.json").read_text())
    if "".join(json.dumps(r) + "\n" for r in board_rows(ms, setting, units, tasks, posted2, recs_for(units, posted2, final_records(calls)))) != old_rows:
        raise SystemExit("rows rebuilt from the run's own calls differ from its rows.jsonl; refusing")
    check_lost(calls)
    resent = resent_records(run)
    if sorted(ckey(c) for c in resent if not c.get("is_retry_source")) != sorted(LOST) or any(c.get("resend") != TAG for c in resent):
        raise SystemExit(f"{run}'s resend files do not hold one final record for each lost call")
    lost = set(LOST)
    for c in calls:
        if not c.get("is_retry_source") and ckey(c) in lost:
            c["is_retry_source"] = True; c["superseded_by_resend"] = TAG
    calls += resent
    rows = board_rows(ms, setting, units, tasks, posted2, recs_for(units, posted2, final_records(calls)))
    keep = {k: old_summary[k] for k in ("provider_json", "elapsed_minutes") if k in old_summary}
    summ = {**summarize(ms, setting, effort, old_summary["mode"], rows, calls, a.price_in, a.price_out), **keep,
            "resent_after_sleep": {"calls": len(LOST), "answered": sum(not c["call_failed"] for c in resent if not c.get("is_retry_source")), "tag": TAG}}
    for name in ("rows.jsonl", "calls.jsonl", "summary.json"):
        p = run / name
        p.rename(run / name.replace(".", "_before_resend.", 1))
    (run / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (run / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

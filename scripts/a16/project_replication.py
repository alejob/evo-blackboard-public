"""A16: cost and time of replicating the Luna 6 program with another model, projected from what the program actually
used (local call logs under runs/, not committed) and from the second-model screen.

Per stage, Luna's own record: model calls (retries included), input and output tokens, list-price cost, and the
elapsed time of its slowest run. A second model's projection scales each stage by ratios measured on the SAME 40
ARC-AGI-1 tasks in the SAME proposer format (Luna: its 10-agent curve proposals on those tasks, 30 per task; the new
model: the screen), per answer slot, retries and billed length-outs included:
  input tokens x (model prompt per slot / Luna prompt per call), output x (model billed output per slot / Luna's),
  time x (model seconds per slot / Luna seconds per call), at the same calls in flight as Luna ran.
Assumptions stated with the output: deliberator calls scale like proposer calls; ARC-AGI-2 scales like ARC-AGI-1; the
provider allows Luna's concurrency (Crusoe refused Gemma at 4 to 8 in flight in the smoke test and screen).
Usage: project_replication.py --screen NAME=DIR:MODEL:PRICE_IN:PRICE_OUT ... [--out FILE]"""
from __future__ import annotations
import argparse, glob, json, pathlib, re, statistics as st

ROOT = pathlib.Path(__file__).resolve().parents[2]
LUNA = (0.10, 0.50)
STAGES = [  # stage, label, run folders (glob), kind
    ("calib", "calibration (solo, 229 tasks)", ["runs/probes/a10_solo_luna6"], "probe"),
    ("curve10", "reward curve, 10 agents (158 tasks x 3 pools)", ["runs/probes/a10_curve_arc1_luna6", "runs/probes/a10_curve_arc1_mid_luna6", "runs/probes/a10_curve_arc2_luna6"], "probe"),
    ("confirm10", "cell confirmation, 10 agents (64 tasks x 10 pools)", ["runs/probes/a10_confirm_arc1_luna6", "runs/probes/a10_confirm_arc1_mid_luna6", "runs/probes/a10_confirm_arc2_luna6"], "probe"),
    ("evo10", "evolution, 10 agents (A11, 16 runs)", ["runs/a11/*_seed*"], "evo"),
    ("curve25", "reward curve, 25 agents (A12)", ["runs/a12/curve25_*", "runs/a12/rest25_*"], "probe"),
    ("evo25", "evolution, 25 agents (A13, 16 runs)", ["runs/a13/*_seed*"], "evo"),
    ("map50", "reward map, 50 agents (A14, incl. second look)", ["runs/a14/map50_*", "runs/a14/second50_*"], "probe"),
    ("evo50", "evolution, 50 agents (A15, 16 runs)", ["runs/a15/*_seed*"], "evo"),
]
PACKAGES = [("10 agents", ["calib", "curve10", "confirm10", "evo10"]),
            ("10 and 25 agents", ["calib", "curve10", "confirm10", "evo10", "curve25", "evo25"]),
            ("10, 25 and 50 agents", [s[0] for s in STAGES])]


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def elapsed_hours(d, kind):
    if kind == "evo":
        return json.loads((d / "summary.json").read_text())["elapsed_seconds"] / 3600
    log = d.parent / f"{d.name}.log"
    mins = [int(m) for m in re.findall(r"call records, \d+ failed, (\d+) min", log.read_text())] if log.exists() else []
    return (max(mins) / 60) if mins else None


def stage_ledger():
    out = {}
    for key, label, globs, kind in STAGES:
        dirs = sorted({pathlib.Path(p) for g in globs for p in glob.glob(str(ROOT / g)) if pathlib.Path(p).is_dir()})
        pin = pout = n = 0; hours = []
        for d in dirs:
            for c in jl(d / "calls.jsonl"):
                n += 1; pin += c["prompt_tokens"]; pout += c["completion_tokens"]
            h = elapsed_hours(d, kind)
            if h is not None: hours.append(h)
        out[key] = {"label": label, "runs": len(dirs), "calls": n, "input_M": pin / 1e6, "output_M": pout / 1e6,
                    "cost_luna": pin / 1e6 * LUNA[0] + pout / 1e6 * LUNA[1], "slowest_run_hours": max(hours) if hours else None}
    return out


def luna_reference(ids):
    """Luna's proposer calls on the screen's tasks: its 10-agent curve pools (prompt, output, seconds per call)."""
    cs = [c for d in ("a10_curve_arc1_luna6", "a10_curve_arc1_mid_luna6") for c in jl(ROOT / "runs/probes" / d / "calls.jsonl")
          if c.get("phase") == "propose" and c["problem_id"] in ids]
    ok = [c for c in cs if not c["call_failed"]]
    return {"calls": len(cs), "prompt": st.mean(c["prompt_tokens"] for c in ok), "output": st.mean(c["completion_tokens"] for c in ok),
            "seconds": st.mean(c["seconds"] for c in cs if c.get("seconds") is not None)}


def screen_rates(d, max_tokens=32768):
    """Per answer slot (a slot may take a retry): prompt, billed output (a length-out bills max_tokens), seconds.
    While the screen is running, only tasks whose 4 slots are all finished are used (the pool runs in order, hardest
    cells first), and the Luna reference is taken on exactly those tasks."""
    f = d / "calls.jsonl"
    cs = jl(f if f.exists() else d / "calls_partial.jsonl")
    done = {p for p in {c["problem_id"] for c in cs} if sum(1 for c in cs if c["problem_id"] == p and not c.get("is_retry_source")) >= 4}
    cs = [c for c in cs if c["problem_id"] in done]
    slots = [c for c in cs if not c.get("is_retry_source")]
    lo = [c for c in cs if c["call_failed"] and "'length'" in (c.get("error") or "")]
    ok = [c for c in cs if not c["call_failed"]]
    # a length-out record logs 0 tokens; bill it the cap, and its prompt as an ordinary prompt
    prompt = sum(c["prompt_tokens"] for c in ok) + len(lo) * (st.mean(c["prompt_tokens"] for c in ok) if ok else 0)
    output = sum(c["completion_tokens"] for c in ok) + len(lo) * max_tokens
    secs = [c.get("seconds") for c in cs if c.get("seconds") is not None]
    # records carry the slot's total seconds only on the final attempt; retried slots are counted through their records
    return {"records": len(cs), "slots": len(slots), "length_outs": len(lo), "answered_share": len(ok) / max(1, len(slots)),
            "prompt_per_slot": prompt / max(1, len(slots)), "output_per_slot": output / max(1, len(slots)),
            "seconds_per_slot": sum(secs) / max(1, len(slots)), "complete": f.exists(), "tasks": sorted(done)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--screen", nargs="+", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    pool = json.loads((ROOT / "scripts/a16/screen_pool.json").read_text()); ids = set(pool["arc1"])
    L = stage_ledger(); ref = luna_reference(ids)
    res = {"luna_stages": L, "luna_reference_on_screen_tasks": ref, "models": {}}
    for spec in a.screen:
        name, rest = spec.split("=", 1); d, model, pi, po = rest.split(":")
        r = screen_rates(ROOT / d); pi, po = float(pi), float(po)
        ref = luna_reference(set(r["tasks"])); r["luna_reference_same_tasks"] = ref
        k_in, k_out, k_t = r["prompt_per_slot"] / ref["prompt"], r["output_per_slot"] / ref["output"], r["seconds_per_slot"] / ref["seconds"]
        stages = {s: {"cost": v["input_M"] * k_in * pi + v["output_M"] * k_out * po,
                      "hours": (v["slowest_run_hours"] or 0) * k_t} for s, v in L.items()}
        res["models"][name] = {"model": model, "prices": [pi, po], "screen": r, "ratios_to_luna": {"input": k_in, "output": k_out, "time": k_t},
                               "stages": stages,
                               "packages": {p: {"cost": sum(stages[s]["cost"] for s in ss), "hours_if_sequential": sum(stages[s]["hours"] for s in ss)} for p, ss in PACKAGES}}
    res["luna_packages"] = {p: {"cost": sum(L[s]["cost_luna"] for s in ss), "hours_if_sequential": sum(L[s]["slowest_run_hours"] or 0 for s in ss)} for p, ss in PACKAGES}
    txt = json.dumps(res, indent=1, default=float)
    if a.out: (ROOT / a.out).write_text(txt)
    print(f"Luna reference on the 40 screen tasks: {ref['calls']} proposer calls, prompt {ref['prompt']:.0f}, output {ref['output']:.0f}, {ref['seconds']:.0f} s")
    print(f"{'stage':<48}{'calls':>10}{'in M':>9}{'out M':>8}{'Luna $':>9}{'Luna h':>8}" + "".join(f"{n+' $':>12}{n+' h':>9}" for n in res["models"]))
    for s, v in L.items():
        print(f"{v['label']:<48}{v['calls']:>10,}{v['input_M']:>9.0f}{v['output_M']:>8.0f}{v['cost_luna']:>9.0f}{(v['slowest_run_hours'] or 0):>8.1f}"
              + "".join(f"{m['stages'][s]['cost']:>12.0f}{m['stages'][s]['hours']:>9.1f}" for m in res["models"].values()))
    for p, _ in PACKAGES:
        lp = res["luna_packages"][p]
        print(f"{'TOTAL ' + p:<48}{'':>10}{'':>9}{'':>8}{lp['cost']:>9.0f}{lp['hours_if_sequential']:>8.1f}"
              + "".join(f"{m['packages'][p]['cost']:>12.0f}{m['packages'][p]['hours_if_sequential']:>9.1f}" for m in res["models"].values()))
    for n, m in res["models"].items():
        s = m["screen"]
        print(n, f"tasks {len(s['tasks'])}, Luna on the same tasks: output {s['luna_reference_same_tasks']['output']:.0f}, {s['luna_reference_same_tasks']['seconds']:.0f} s;",
              f"slots {s['slots']} ({'complete' if s['complete'] else 'PARTIAL'}), length-outs {s['length_outs']}, answered {s['answered_share']:.0%},",
              f"prompt/slot {s['prompt_per_slot']:.0f}, billed output/slot {s['output_per_slot']:.0f}, seconds/slot {s['seconds_per_slot']:.0f};",
              "ratios to Luna " + ", ".join(f"{k} {v:.2f}" for k, v in m["ratios_to_luna"].items()))


if __name__ == "__main__":
    main()

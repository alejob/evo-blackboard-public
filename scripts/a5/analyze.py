"""A5 analysis (registered definitions, docs/exploratory_a5_recognition_sweep_2026-09-22.md section 2).
Per task and model: p_blind, premium(arm), recovery, vote_rescue, recognition. Then P1-P3 with task-bootstrap intervals."""
from __future__ import annotations
import argparse, glob, json, pathlib, random, statistics as st
from collections import defaultdict

def per_task(model: str, root="runs/probes/a5"):
    T = defaultdict(lambda: {"blind": [0, 0], "arms": defaultdict(list), "low": [0, 0], "vlow": [0, 0]})
    for d in sorted(glob.glob(f"{root}/{model}_chunk_*/")):
        if not pathlib.Path(d, "summary.json").exists() or pathlib.Path(d, "DO_NOT_CITE.md").exists():
            continue
        for l in open(d + "rows.jsonl"):
            r = json.loads(l); t = T[r["problem_id"]]
            t["arms"][r["arm"]].append(int(r["correct"]))
            if r["arm"] == "pure_sampling_10":
                t["blind"][0] += r["k_pool"]; t["blind"][1] += 10
                if 1 <= r["k_pool"] <= 4: t["vlow"][1] += 1; t["vlow"][0] += int(r["correct"])
            elif r["arm"] == "5+5_prc" and 1 <= r["k_pool"] <= 2:
                t["low"][1] += 1; t["low"][0] += int(r["correct"])
    out = []
    for pid, t in T.items():
        if not t["blind"][1]: continue
        acc = {a: sum(v) / len(v) for a, v in t["arms"].items()}
        rec = t["low"][0] / t["low"][1] if t["low"][1] else None
        vr = t["vlow"][0] / t["vlow"][1] if t["vlow"][1] else None
        out.append({"problem_id": pid, "p_blind": round(t["blind"][0] / t["blind"][1], 3), "pools": len(t["arms"]["pure_sampling_10"]),
                    "premium": {a: round(acc[a] - acc["pure_sampling_10"], 3) for a in acc if a != "pure_sampling_10"},
                    "recovery": None if rec is None else round(rec, 3), "n_low": t["low"][1],
                    "vote_rescue": None if vr is None else round(vr, 3), "n_vlow": t["vlow"][1],
                    "recognition": None if rec is None or vr is None else round(rec - vr, 3), "thin": t["low"][1] < 4})
    return sorted(out, key=lambda x: x["p_blind"])

def spearman(x, y):
    def rank(v):
        s = sorted(range(len(v)), key=lambda i: v[i]); r = [0] * len(v)
        i = 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and v[s[j + 1]] == v[s[i]]: j += 1
            for k in range(i, j + 1): r[s[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = rank(x), rank(y); mx, my = st.mean(rx), st.mean(ry)
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** .5
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / den if den else float("nan")

def report(model, rows):
    full = [r for r in rows if r["recognition"] is not None and not r["thin"]]
    rep = {"model": model, "tasks": len(rows), "tasks_with_recognition": len(full)}
    if len(full) >= 6:
        prem = [r["premium"]["5+5_prc"] for r in full]
        rep["P1_spearman"] = {"premium_vs_recognition": round(spearman([r["recognition"] for r in full], prem), 3),
                              "premium_vs_p_blind": round(spearman([r["p_blind"] for r in full], prem), 3),
                              "premium_vs_hump": round(spearman([-abs(r["p_blind"] - 0.3) for r in full], prem), 3)}
        rng = random.Random(1); boots = []
        for _ in range(2000):
            s = [rng.choice(full) for _ in full]; p = [r["premium"]["5+5_prc"] for r in s]
            boots.append(spearman([r["recognition"] for r in s], p) - spearman([r["p_blind"] for r in s], p))
        boots.sort(); rep["P1_diff_ci95"] = [round(boots[50], 3), round(boots[1949], 3)]
        rep["P2_recognition_iqr_by_band"] = {}
        for lo in (0.0, 0.2, 0.4, 0.6, 0.8):
            v = sorted(r["recognition"] for r in full if lo <= r["p_blind"] < lo + 0.2)
            if len(v) >= 10: rep["P2_recognition_iqr_by_band"][f"{lo:.1f}-{lo+0.2:.1f}"] = {"n": len(v), "iqr": round(v[int(.75 * len(v))] - v[int(.25 * len(v))], 3), "median": round(v[len(v) // 2], 3)}
        mid = [r for r in full if 0.2 <= r["p_blind"] < 0.7]
        if mid: rep["P3_mid_band"] = {"n": len(mid), "recovery": round(st.mean(r["recovery"] for r in mid), 3), "vote_rescue": round(st.mean(r["vote_rescue"] for r in mid), 3),
                                    "premium_prc": round(st.mean(r["premium"]["5+5_prc"] for r in mid), 3)}
    return rep

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--models", nargs="+", default=["luna", "dsv41"]); ap.add_argument("--out", default="runs/probes/a5"); a = ap.parse_args()
    for m in a.models:
        rows = per_task(m); rep = report(m, rows)
        json.dump({"report": rep, "tasks": rows}, open(f"{a.out}/analysis_{m}.json", "w"), indent=1)
        print(json.dumps(rep, indent=1))
        for r in rows: print(f"  {r['problem_id']} blind {r['p_blind']:.2f} prem prc {r['premium'].get('5+5_prc',0):+.2f} grid {r['premium'].get('5+5_grid',0):+.2f} recovery {r['recovery']} (n={r['n_low']}) vote_rescue {r['vote_rescue']} (n={r['n_vlow']}) recognition {r['recognition']}")

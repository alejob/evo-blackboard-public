"""A15 analysis, written and fake-tested before any 50-agent evolution result existed (2026-09-27).
Pairs each seed of the 50-agent evolution (A15) with the same seed at 25 agents (A13), same cells, same code, only
group size changed. Inputs are the outputs of scripts/a11/analyze_a11.py for each size.
S1 (registered scaling test): W = selection-arm board share on NO-REWARD over generations 4 to 7, at 50 minus at 25.
  Reading rule, fixed before launch: "sharper at 50" if W < 0 in at least 7 of 8 seeds (one-sided sign test p <= .035);
  "weaker at 50" if W > 0 in at least 7 of 8; otherwise "no detectable change from 25 to 50".
Reported with it: per-seed differences in adoption D, accuracy C and the HILL late share, with sign counts."""
import argparse, json, pathlib, statistics as st

root = pathlib.Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a25", default="docs/a13_data/analysis_a13.json"); ap.add_argument("--a50", required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    p = lambda f: pathlib.Path(f) if pathlib.Path(f).is_absolute() else root / f
    x25, x50 = json.loads(p(a.a25).read_text()), json.loads(p(a.a50).read_text())
    seeds = sorted(set(x25["withholding"]) & set(x50["withholding"]))
    rows = {}
    for s in seeds:
        w25, w50 = x25["withholding"][s], x50["withholding"][s]
        rows[s] = {"noreward_late_25": w25["noreward_late"], "noreward_late_50": w50["noreward_late"],
                   "W": round(w50["noreward_late"] - w25["noreward_late"], 3),
                   "hill_late_diff": round(w50["hill_late"] - w25["hill_late"], 3),
                   "D_diff": round(x50["D"][s] - x25["D"][s], 3), "C_diff": round(x50["C"][s] - x25["C"][s], 3)}
    n = len(seeds); neg = sum(r["W"] < 0 for r in rows.values()); pos = sum(r["W"] > 0 for r in rows.values())
    need = n - 1 if n >= 8 else n
    reading = ("sharper at 50" if neg >= need else "weaker at 50" if pos >= need else "no detectable change from 25 to 50")
    summ = {"seeds": n, "W_mean": round(st.mean(r["W"] for r in rows.values()), 3) if n else None, "W_negative": neg, "W_positive": pos,
            "S1_reading": reading, "rule": f"sharper if W < 0 in at least {need} of {n}; weaker if W > 0 in at least {need} of {n}",
            "D_diff_mean": round(st.mean(r["D_diff"] for r in rows.values()), 3) if n else None, "D_diff_positive": sum(r["D_diff"] > 0 for r in rows.values()),
            "C_diff_mean": round(st.mean(r["C_diff"] for r in rows.values()), 3) if n else None, "C_diff_positive": sum(r["C_diff"] > 0 for r in rows.values()),
            "replication_at_50": {"D": x50.get("D_summary"), "C": x50.get("C_summary"), "withholding_count": x50.get("withholding_count")}}
    out = {"note": __doc__.split("\n")[0], "per_seed": rows, "summary": summ}
    p(a.out).parent.mkdir(parents=True, exist_ok=True); p(a.out).write_text(json.dumps(out, indent=1))
    for s, r in rows.items(): print(s, r)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

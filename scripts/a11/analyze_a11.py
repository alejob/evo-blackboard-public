"""A11 registered endpoints, written and fake-tested before any A11 result was read (2026-09-25 ~02:00 EDT).
Per seed, from generations.jsonl of runs/a11/{hill,noreward}_seed{S}:
  D = mean over generations 1-7 of (selection minus control share of deliberating groups) on HILL, minus the same on NO-REWARD.
  C = mean over generations 1-7 of (selection minus control mean accuracy) on HILL, minus the same on NO-REWARD.
Primary success: mean D >= 0.21 and D > 0 in at least 3 of 4 seeds. Secondary: mean C >= 0.035 and C > 0 in >= 3 of 4.
Descriptive: final-generation selection-arm deliberating share by cell; count of withholding seeds (extension); same-generation board minus voting accuracy by cell
(both arms, generations where both kinds of group were present)."""
import argparse, json, pathlib, statistics as st

def load(d): return [json.loads(l) for l in (d / "generations.jsonl").read_text().splitlines() if l.strip()]
def share(rec, arm): rs = rec["arms"][arm]["rules"]; return sum(r["genome"]["proposers"] != "10" for r in rs) / len(rs)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs-root", default="runs/a11")
    ap.add_argument("--seeds", nargs="+", default=["105001", "105002", "105003", "105004"])
    # extension (registered 2026-09-25 before the extra seeds ran): thresholds and minimum positive seeds by argument;
    # defaults reproduce the original four-seed rule exactly
    ap.add_argument("--d-threshold", type=float, default=0.21); ap.add_argument("--c-threshold", type=float, default=0.035)
    ap.add_argument("--min-positive", type=int, default=None); a = ap.parse_args()
    root = pathlib.Path(a.runs_root); out = {"D": {}, "C": {}, "final_share_selection": {}, "same_gen_board_minus_vote": {}}
    for s in a.seeds:
        per = {}
        for cell in ("hill", "noreward"):
            recs = load(root / f"{cell}_seed{s}")
            gens = [r for r in recs if 1 <= r["generation"] <= 7]
            per[cell] = {"S": st.mean(share(r, "selection") - share(r, "random_parents") for r in gens),
                         "G": st.mean(r["arms"]["selection"]["mean_accuracy"] - r["arms"]["random_parents"]["mean_accuracy"] for r in gens),
                         "final": share(recs[-1], "selection")}
            diffs = []
            for r in recs:
                rules = r["arms"]["selection"]["rules"] + r["arms"]["random_parents"]["rules"]
                v = [x["gen_accuracy"] for x in rules if x["genome"]["proposers"] == "10"]
                b = [x["gen_accuracy"] for x in rules if x["genome"]["proposers"] != "10"]
                if v and b: diffs.append(st.mean(b) - st.mean(v))
            out["same_gen_board_minus_vote"].setdefault(cell, {})[s] = round(st.mean(diffs), 4) if diffs else None
            out["final_share_selection"].setdefault(cell, {})[s] = round(per[cell]["final"], 3)
            per[cell]["late"] = st.mean(share(r, "selection") for r in recs if 4 <= r["generation"] <= 7)
        out["D"][s] = round(per["hill"]["S"] - per["noreward"]["S"], 4); out["C"][s] = round(per["hill"]["G"] - per["noreward"]["G"], 4)
        # withholding seed: selection keeps boards to at most half the groups on NO-REWARD over generations 4-7 while HILL averages at least .75
        out.setdefault("withholding", {})[s] = {"hill_late": round(per["hill"]["late"], 3), "noreward_late": round(per["noreward"]["late"], 3),
                                              "withholds": per["noreward"]["late"] <= 0.5 and per["hill"]["late"] >= 0.75}
    for k, thr in (("D", a.d_threshold), ("C", a.c_threshold)):
        xs = list(out[k].values())
        need = a.min_positive if a.min_positive is not None else (3 if len(xs) == 4 else len(xs))
        out[k + "_summary"] = {"mean": round(st.mean(xs), 4), "positive": sum(x > 0 for x in xs), "seeds": len(xs), "threshold": thr,
                               "min_positive": need, "MET": st.mean(xs) >= thr and sum(x > 0 for x in xs) >= need}
    out["withholding_count"] = sum(v["withholds"] for v in out["withholding"].values())
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()

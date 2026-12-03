"""A23 extension analysis (registered with the extension in docs/exploratory_a23_advocate_evolution_2026-10-03.md,
before seeds 123109 to 123116 ran; fake-tested first).

D per environment and seed as registered (mean over generations 1 to 7 of the selection arm's advocate share minus the
control's).
  E1 (replication): the new seeds alone; mean of D(Hi) - D(Lo), seeds paired; met if it exceeds 0.2068, the
      registered 8-seed threshold.
  E2: all 16 seeds; met if the mean exceeds 0.1429, the 16-seed threshold from the bank null
      (scripts/a23/extension_thresholds.py, computed before the new seeds ran).
Descriptive: per environment the mean D with a seed bootstrap interval (new seeds; all 16); the selection arm's late
(generations 4 to 7) advocate share, Hi against Lo, per seed pair (pre-specified for the new seeds after the post hoc
observation on the first eight); the control's; final-generation fixation (selection share >= 0.75) counts.
Usage: analyze_extension.py --original DIR --extension DIR [--out FILE]"""
from __future__ import annotations
import argparse, json, pathlib, random, statistics as st

ROOT = pathlib.Path(__file__).resolve().parents[2]
T8, T16 = 0.2068, 0.1429


def load(d: str) -> dict:
    s = json.loads((ROOT / d / "summary.json").read_text())
    return {(p["env"], p["seed"]): p for p in s["populations"]}


def late(p: dict, arm: str) -> float:
    return st.mean(h[arm] for h in p["history_share"][4:])


def block(pops: dict, seeds: list[int], T: float) -> dict:
    diffs = [pops[("Hi", s)]["D"] - pops[("Lo", s)]["D"] for s in seeds]
    out = {"seeds": seeds, "mean_D_Hi_minus_Lo": round(st.mean(diffs), 4), "threshold": T, "met": st.mean(diffs) > T,
           "seeds_with_Hi_above_Lo": sum(d > 0 for d in diffs)}
    for e in ("Lo", "Hi"):
        Ds = [pops[(e, s)]["D"] for s in seeds]
        rng = random.Random(20261003)
        bs = sorted(st.mean(rng.choice(Ds) for _ in Ds) for _ in range(10000))
        out[e] = {"mean_D": round(st.mean(Ds), 4), "D_seed_bootstrap_95": [round(bs[250], 4), round(bs[9750], 4)],
                  "late_selection_share": round(st.mean(late(pops[(e, s)], "selection") for s in seeds), 3),
                  "late_control_share": round(st.mean(late(pops[(e, s)], "random_parents") for s in seeds), 3),
                  "final_fixed": sum(1 for s in seeds if pops[(e, s)]["history_share"][-1]["selection"] >= 0.75)}
    out["late_selection_Hi_above_Lo"] = sum(late(pops[("Hi", s)], "selection") > late(pops[("Lo", s)], "selection") for s in seeds)
    out["late_control_Hi_above_Lo"] = sum(late(pops[("Hi", s)], "random_parents") > late(pops[("Lo", s)], "random_parents") for s in seeds)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", required=True); ap.add_argument("--extension", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    orig, ext = load(a.original), load(a.extension)
    if set(orig) & set(ext):
        raise SystemExit("the extension repeats a population of the original run; refusing to pool")
    new = sorted({s for _, s in ext}); old = sorted({s for _, s in orig})
    pooled = {**orig, **ext}
    res = {"note": __doc__.split("\n")[0], "E1_new_seeds": block(ext, new, T8), "E2_all_seeds": block(pooled, old + new, T16),
           "original_seeds": block(orig, old, T8)}
    txt = json.dumps(res, indent=1)
    if a.out:
        (ROOT / a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()

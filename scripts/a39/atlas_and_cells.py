"""A39 analysis (registration: docs/exploratory_a39_gemma_confirmation_2026-10-20.md; fake-tested before any call).

1. Confirmation test: on the bank-drawn confirmation pools, the board (reasons and confidence) minus voting,
   task-clustered bootstrap (10,000 draws, seed 20261021), by benchmark and over all 37 tasks.
2. Atlas and cells: Gemma's curve pools (3 a task) and confirmation pools (10 a task) together, A10's atlas with
   empirical-Bayes shrinkage (scripts/a30/cells.atlas), then A10's cell rule on ARC-AGI-1 (scripts/a30/cells.cells,
   12 tasks a cell, NO-REWARD cut 0.11; if it cannot be applied at 12, the largest size from 11 down to 7 at which it can).
   Writes the cells to scripts/a39/split_{hill,noreward}<size>.json with --write-cells, and says so when the rule does not apply.
Usage: atlas_and_cells.py [--confirm runs/a39] [--out docs/a39_data/analysis.json] [--write-cells]"""
from __future__ import annotations
import argparse, collections, json, pathlib, random, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a30.cells import KEYS_CURVE_N, LISTS, SOURCE_OF, atlas, cell_means, cells, load_rows

ROOT = pathlib.Path(__file__).resolve().parents[2]
CURVES = ROOT / "runs/a16/cerberos/kevin_handoff_20261020"


def boot(rows: list[dict], draws: int = 10000, seed: int = 20261021) -> list | None:
    per = collections.defaultdict(list)
    for r in rows:
        per[r["problem_id"]].append(int(bool(r["half_all_prc"])) - int(bool(r["voting"])))
    ts = sorted(per)
    if not ts:
        return None
    s = [sum(per[t]) for t in ts]; c = [len(per[t]) for t in ts]; rng = random.Random(seed); d = []
    for _ in range(draws):
        idx = [rng.randrange(len(ts)) for _ in ts]
        d.append(sum(s[i] for i in idx) / sum(c[i] for i in idx))
    d.sort()
    return [round(sum(s) / sum(c), 4), round(d[int(0.025 * draws)], 4), round(d[int(0.975 * draws) - 1], 4)]


def analyze(curve_rows: dict[str, list[dict]], confirm_rows: dict[str, list[dict]], draws: int = 10000, write_cells: bool = False) -> dict:
    res: dict = {"note": __doc__.split("\n")[0], "confirmation": {}}
    by_src = collections.defaultdict(list)
    for lst in LISTS:
        by_src[SOURCE_OF[lst]] += confirm_rows.get(lst, [])
    for name, rows in (("arc1", by_src["arc1"]), ("arc2", by_src["arc2"]), ("all", by_src["arc1"] + by_src["arc2"])):
        res["confirmation"][name] = {"tasks": len({r["problem_id"] for r in rows}), "pools": len(rows),
                                     "voting": round(sum(bool(r["voting"]) for r in rows) / max(1, len(rows)), 4),
                                     "board": round(sum(bool(r["half_all_prc"]) for r in rows) / max(1, len(rows)), 4),
                                     "board_minus_voting": boot(rows, draws)}
    at = {}
    for src in ("arc1", "arc2"):
        rows = []
        for lst in LISTS:
            if SOURCE_OF[lst] == src:
                rows += curve_rows.get(lst, []) + confirm_rows.get(lst, [])
        at[src] = atlas(rows, KEYS_CURVE_N)
    res["atlas"] = {src: {"mu": d["mu"], "tau": d["tau"], "tasks_with_shrunk_premium": sum("h_eb" in t for t in d["tasks"])} for src, d in at.items()}
    reasons = []
    for size in range(12, 6, -1):          # registered order: 12, then the largest size from 11 down to 7 that applies
        try:
            c = cells(at["arc1"]["tasks"], size=size)
        except SystemExit as e:
            reasons.append(f"size {size}: {e}"); continue
        res["cells"] = {"rule_applies": True, "size": size, **c, "hill_means": cell_means(at["arc1"]["tasks"], c["hill"]),
                        "noreward_means": cell_means(at["arc1"]["tasks"], c["noreward"]), "sizes_that_failed": reasons}
        if write_cells:
            T = {t["problem_id"]: t for t in at["arc1"]["tasks"]}
            for cell, ids in c.items():
                (ROOT / f"scripts/a39/split_{cell}{size}.json").write_text(json.dumps({"evolution_pool": ids, "note": f"A39 {cell.upper()}-{size} for Gemma 4 31B (ARC-AGI-1) by A10's rule",
                    "per_task": {i: {k: T[i][k] for k in ("solo", "voting", "prc_D", "h_eb") if k in T[i]} for i in ids}}, indent=1))
        return res
    res["cells"] = {"rule_applies": False, "reason": "; ".join(reasons)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--confirm", default="runs/a39"); ap.add_argument("--out", default="docs/a39_data/analysis.json")
    ap.add_argument("--write-cells", action="store_true", help="write scripts/a39/split_{hill,noreward}12.json (the real run only)")
    a = ap.parse_args()
    curve = {lst: load_rows(CURVES / f"curve10_{lst}/rows.jsonl") for lst in LISTS}
    confirm = {lst: load_rows(ROOT / a.confirm / f"confirm10_{lst}/rows.jsonl") for lst in LISTS}
    res = analyze(curve, confirm, write_cells=a.write_cells)
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True); (ROOT / a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

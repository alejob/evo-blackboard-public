"""Pool counts behind Figure 5b: in-between tasks (in-run solo strictly between 0 and 1), pools where none of the five
posted proposals (slots 0-4) is correct, and how many of those the 5+5 board (answers only, deliberators decide) got
right. Same selection as scripts/a9/analyze_a9.py. Reads local run logs; writes docs/paper/figures/zero_posted_counts.json."""
import json, pathlib
from collections import defaultdict
root = pathlib.Path(__file__).resolve().parents[2]
RUNS = {"Luna 6 ARC-AGI-1": "runs/probes/a10_curve_arc1_luna6", "Luna 6 ARC-AGI-2": "runs/probes/a10_curve_arc2_luna6",
        "DeepSeek ARC-AGI-1": "runs/probes/a9_curve_arc1_dsv41_coreweave", "DeepSeek ARC-AGI-2": "runs/probes/a9_curve_arc2_dsv41_coreweave"}
out = {}
for lab, run in RUNS.items():
    rows = [json.loads(l) for l in open(root / run / "rows.jsonl")]
    final = [json.loads(l) for l in open(root / run / "calls.jsonl")]
    final = [c for c in final if not c.get("is_retry_source") and c.get("phase") == "propose"]
    prop = {(c["problem_id"], c["rep"], c["slot"]): c for c in final}
    by = defaultdict(list)
    for r in rows: by[r["problem_id"]].append(r)
    solo = {t: sum(r["k10"] for r in rs) / (10 * len(rs)) for t, rs in by.items()}
    zero = [r for r in rows if 0 < solo[r["problem_id"]] < 1 and sum(bool(prop[(r["problem_id"], r["rep"], s)]["exact"]) for s in range(5)) == 0]
    out[lab] = {"pools_none_posted_right": len(zero), "board_right": sum(bool(r["5+5_all"]) for r in zero)}
    print(lab, out[lab])
(root / "docs/paper/figures/zero_posted_counts.json").write_text(json.dumps(out, indent=1))

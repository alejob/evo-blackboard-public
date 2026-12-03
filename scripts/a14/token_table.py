"""A14: per-pool token table from the raw call logs (which stay on the machine that ran them; about 190 MB).
One line per run and pool: prompt and completion tokens for proposal slots 0-24, 25-49 and 50-99, for each
deliberator arm, and for the blind-grid calls. Enough to recompute the token ratio R and any other arm's tokens."""
import json, pathlib, sys
from collections import defaultdict
root = pathlib.Path(__file__).resolve().parents[2]
RUNS = ["map50_confirm_arc1", "map50_confirm_arc2", "map50_confirm_arc1_mid", "map50_rest_arc1", "map50_rest_arc2",
        "map50_rest_arc1_mid", "second50_hill", "second50_noreward"]
out = []
for run in RUNS:
    acc = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for l in open(root / "runs/a14" / run / "calls.jsonl"):
        c = json.loads(l)
        if c["phase"] == "propose":
            g = "propose_0_24" if c["slot"] < 25 else "propose_25_49" if c["slot"] < 50 else "propose_50_99"
        else:
            g = c["phase"]
        a = acc[(c["problem_id"], c["rep"])][g]; a[0] += c.get("prompt_tokens", 0); a[1] += c.get("completion_tokens", 0)
    for (pid, rep), groups in sorted(acc.items()):
        out.append({"run": run, "problem_id": pid, "rep": rep, **{k: {"prompt": v[0], "completion": v[1]} for k, v in sorted(groups.items())}})
(root / "docs/a14_data/tokens_per_pool.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
print(len(out), "pools")

"""A34 features (registration: docs/exploratory_a34_variety_within_model_2026-10-11.md): what each board of the two
live three-role runs looked like before any institution ran.

For every board record of A28 (GPT-6 Luna) and A33 (Claude Haiku 5.5): how many different answers were among the five
posted and among the ten, how many of them were right, and the size of the leading group. Each board's ten answers are
found again in the model's banked answers by the ids the run recorded (run folder and call seed), and the rebuilt board
is checked against what the run recorded (which posted answers were right, whether 3 or more agreed, whether the
leading answer was right, and voting's outcome). A board that cannot be rebuilt exactly stops the script.
No outcome is tabulated here. Output: docs/a34_data/board_features_{luna,haiku}.jsonl.

Usage (from the repository root; needs the run logs on disk):
  python scripts/a34/features.py [--luna-root ../evo-blackboard-a2]"""
from __future__ import annotations
import argparse, collections, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import plurality_vote
from scripts.a17.planted_board import SOURCES

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/a34_data"
EVALS = {"luna": "docs/a28_data/evolve/evals.jsonl", "haiku": "docs/a33_data/evolve/evals.jsonl"}


def index_haiku() -> dict:
    from scripts.a32.common import haiku_bank
    idx: dict = collections.defaultdict(list)
    for pid, answers in haiku_bank().items():
        for q in answers:
            idx[(pid, q["source"], q["seed"])].append((q["grid"], bool(q["exact"])))
    return idx


def index_luna(root: pathlib.Path) -> dict:
    """A17's load_proposals, keyed by (task, run folder, call seed), read from the worktree that holds Luna's runs."""
    idx: dict = collections.defaultdict(list)
    for src in SOURCES:
        for line in open(root / src / "calls.jsonl"):
            c = json.loads(line)
            if c.get("phase") != "propose" or c["call_failed"] or c.get("is_retry_source") or c.get("grid") is None:
                continue
            idx[(c["problem_id"], src, c["seed"])].append((c["grid"], bool(c["exact"])))
    return idx


def features(rec: dict, idx: dict) -> dict:
    """One board's features, rebuilt from the bank and checked against the run's record; raises if they disagree."""
    ten = []
    for source, seed in rec["ids"]:
        hits = idx.get((rec["problem_id"], source, seed), [])
        if len({json.dumps(g) for g, _ in hits}) != 1:
            raise SystemExit(f"{rec['problem_id']} {source} {seed}: {len(hits)} banked answers under this id; cannot rebuild the board")
        ten.append(hits[0])
    posted = ten[:5]
    keys5 = [json.dumps(g) for g, _ in posted]; keys10 = [json.dumps(g) for g, _ in ten]
    lead_key, lead_count = collections.Counter(keys5).most_common(1)[0]
    lead_slots = [i for i, k in enumerate(keys5) if k == lead_key]
    right_keys = {k for k, (_, e) in zip(keys10, ten) if e}
    vote_right = json.dumps(plurality_vote([g for g, _ in ten])[0]) in right_keys
    checks = {"posted_exact": [e for _, e in posted] == [bool(x) for x in rec["posted_exact"]],
              "consensus": (lead_count >= 3) == bool(rec["consensus"]),
              "V": int(vote_right) == int(rec["V"])}
    if rec["consensus"]:
        checks["lead_correct"] = posted[lead_slots[0]][1] == bool(rec["lead_correct"])
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise SystemExit(f"{rec['env']} seed {rec['seed']} generation {rec['gen']} board {rec['board']}: rebuilt board disagrees with the run on {bad}")
    return {"env": rec["env"], "seed": rec["seed"], "gen": rec["gen"], "board": rec["board"], "problem_id": rec["problem_id"], "source": rec["source"],
            "consensus": bool(rec["consensus"]), "lead_correct": bool(rec["lead_correct"]), "lead_count": lead_count,
            "distinct5": len(set(keys5)), "distinct10": len(set(keys10)), "right5": sum(e for _, e in posted), "right10": sum(e for _, e in ten),
            "V": rec["V"], "B": rec["B"], "A": rec["A"]}


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--luna-root", default="../evo-blackboard-a2")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for model, idx in (("haiku", index_haiku()), ("luna", index_luna((ROOT / a.luna_root).resolve()))):
        rows = [features(json.loads(line), idx) for line in open(ROOT / EVALS[model])]
        (OUT / f"board_features_{model}.jsonl").write_text("".join(json.dumps({"model": model, **r}) + "\n" for r in rows))
        print(f"{model}: {len(rows)} boards rebuilt and checked against the run; {len({r['problem_id'] for r in rows})} tasks")


if __name__ == "__main__":
    main()

"""A39: Gemma's confirmation tasks by A10's fixed rule: every task on Gemma's 10-agent curve whose in-run solo rate
(correct proposals over 10 agents x 3 pools) is between .05 and .50 (scripts/a30/cells.confirm_ids). Writes
scripts/a39/confirm_{arc1,arc1_mid,arc2}.json. No model call."""
from __future__ import annotations
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a30.cells import KEYS_CURVE_N, LISTS, confirm_ids, load_rows

ROOT = pathlib.Path(__file__).resolve().parents[2]
CURVES = ROOT / "runs/a16/cerberos/kevin_handoff_20261020"


def lists() -> dict[str, list[str]]:
    return {lst: confirm_ids(load_rows(CURVES / f"curve10_{lst}/rows.jsonl"), KEYS_CURVE_N) for lst in LISTS}


if __name__ == "__main__":
    for lst, ids in lists().items():
        (ROOT / f"scripts/a39/confirm_{lst}.json").write_text(json.dumps({"evolution_pool": ids, "note": (
            f"A39 confirmation tasks, {lst}: Gemma 4 31B 10-agent curve tasks with in-run solo rate in [.05, .50] "
            "(A10's rule, scripts/a30/cells.confirm_ids)")}, indent=1))
        print(lst, len(ids))

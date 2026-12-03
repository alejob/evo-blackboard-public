"""A32: Haiku's task classes, fixed before the advocate is run on it. Offline, no API calls.
Writes docs/a32_data/haiku_task_classes.json from every proposer-format answer Haiku has on file."""
import collections, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a32.common import ROOT, haiku_bank, task_classes

bank = haiku_bank(); res = task_classes(bank)
res["proposals_on_file"] = sum(len(v) for v in bank.values())
(ROOT / "docs/a32_data").mkdir(parents=True, exist_ok=True)
(ROOT / "docs/a32_data/haiku_task_classes.json").write_text(json.dumps(res, indent=1))
print("tasks", len(res["env"]), "| proposals", res["proposals_on_file"], "| environments", dict(collections.Counter(res["env"].values())),
      "| reliable", len(res["reliable"]))

"""A29 batch probe: send the smoke test's 4 solo calls (2 tasks x 2 attempts) through OpenRouter's Batch API
(api/v1/batches, half price) instead of the synchronous endpoint, with request bodies captured from the same client
code the synchronous runs use, then score the answers and report tokens and the batch's billed cost. The key is read
from .env and never printed."""
import json, pathlib, sys, time, urllib.request
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evo_blackboard.agents.local_model import OpenAICompatibleAPIClient
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks, score_arc_response
from evo_blackboard.experiments.group_structure import proposer_schema, render_proposer_prompt
from scripts.charter_evolution_arc import load_env

MODEL, OUT = "anthropic/claude-haiku-5.5", ROOT / "runs/a29/batch_probe"


def key():
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("no key")


class Captured(Exception):
    pass


def capture_body(client, prompt, schema):
    """Run the synchronous client up to the HTTP call and keep the request it would send."""
    real = urllib.request.urlopen
    box = {}
    def fake(req, timeout=None):
        box["payload"] = json.loads(req.data.decode()); raise Captured()
    urllib.request.urlopen = fake
    try:
        client.complete_response(prompt, model_tag=MODEL, temperature=1.0, top_p=1.0, seed=0, num_predict=32768,
                                 response_format=schema, reasoning_effort="medium",
                                 extra_body={"top_p": None, "seed": None})
    except Captured:
        pass
    except Exception as e:  # the client may wrap the exception
        if "payload" not in box: raise
    finally:
        urllib.request.urlopen = real
    body = box["payload"]
    for f in ("model", "provider"):
        body.pop(f, None)
    return body


def call(method, path, k, data=None):
    req = urllib.request.Request("https://openrouter.ai/api/v1/" + path, method=method,
                                 data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Authorization": "Bearer " + k, "Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=60))


def main():
    load_env(ROOT); OUT.mkdir(parents=True, exist_ok=True); k = key()
    pool = json.loads((ROOT / "scripts/a29/smoke_pool.json").read_text())
    tasks = {t.problem_id: t for t in load_arc_tasks("evaluation")}
    client = OpenAICompatibleAPIClient(endpoint="https://openrouter.ai/api/v1/chat/completions", timeout=900,
                                       api_key_env="OPENROUTER_API_KEY")
    reqs = []
    for pid in pool["arc1"]:
        t = tasks[pid]; body = capture_body(client, render_proposer_prompt(t), proposer_schema(t))
        for a in range(2):
            reqs.append({"custom_id": f"{pid}-{a}", "body": body})
    sub = {"endpoint": "/v1/chat/completions", "model": MODEL, "provider": {"only": ["anthropic"]}, "requests": reqs}
    t0 = time.time(); b = call("POST", "batches", k, sub)
    bid = b.get("id") or b.get("data", {}).get("id")
    print("submitted", bid, "status", b.get("status") or b.get("data", {}).get("status"), flush=True)
    while True:
        time.sleep(20)
        b = call("GET", f"batches/{bid}", k); d = b.get("data", b)
        print(f"{round(time.time() - t0)} s: {d.get('status')}", flush=True)
        if d.get("status") in ("completed", "failed", "expired", "cancelled") or time.time() - t0 > 3600:
            break
    (OUT / "batch.json").write_text(json.dumps(d, indent=1))
    for r in d.get("results") or []:
        cid = r["custom_id"]; pid = cid.rsplit("-", 1)[0]
        if r.get("error"):
            print(cid, "ERROR", str(r["error"])[:200]); continue
        body = r["response"]["body"]; text = body["choices"][0]["message"]["content"]; u = body.get("usage", {})
        s = score_arc_response(tasks[pid], text)
        print(cid, "exact", bool(s.verification_result.is_semantically_correct), "parse_errors", s.validation_report.errors,
              "tokens", u.get("prompt_tokens"), u.get("completion_tokens"), "cost", u.get("cost"))
    print("batch usage", json.dumps(d.get("usage")), "minutes", round((time.time() - t0) / 60, 1))


if __name__ == "__main__":
    main()

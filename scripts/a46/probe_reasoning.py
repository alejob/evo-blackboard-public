"""A46 probe (cents): what a continuation turn can carry. Prints structure and token counts only, never content or keys."""
import json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from scripts.charter_evolution_arc import load_env
from evo_blackboard.agents.local_model import OpenAICompatibleAPIClient
load_env(ROOT)
c = OpenAICompatibleAPIClient(endpoint="https://openrouter.ai/api/v1/chat/completions", timeout=600, api_key_env="OPENROUTER_API_KEY")
Q = "How many integers n with 1 <= n <= 300 have digit sum divisible by 7? Think it through, then give only the number."
CONT = "Reconsider from scratch and check your count. Give only the number."
out = {}
for name, model, prov, effort in [("luna", "openai/gpt-6-luna", {"order": ["openai/flex"], "allow_fallbacks": False}, "low"),
                                  ("haiku", "anthropic/claude-haiku-5.5", {"order": ["anthropic"], "allow_fallbacks": False}, "low")]:
    p1 = {"model": model, "messages": [{"role": "user", "content": Q}], "reasoning": {"effort": effort}, "max_tokens": 8000, "provider": prov}
    b1, _ = c._post_payload(p1)
    m1 = b1["choices"][0]["message"]
    rd = m1.get("reasoning_details") or []
    info = {"turn1_usage": b1.get("usage"), "message_keys": sorted(m1),
            "reasoning_text_chars": len(m1.get("reasoning") or ""),
            "reasoning_details": [{"type": d.get("type"), "format": d.get("format"), "keys": sorted(d),
                                   "chars": len(json.dumps(d))} for d in rd]}
    for variant, asst in [("visible_only", {"role": "assistant", "content": m1.get("content")}),
                          ("with_reasoning_details", {"role": "assistant", "content": m1.get("content"), "reasoning_details": rd})]:
        p2 = dict(p1); p2["messages"] = [p1["messages"][0], asst, {"role": "user", "content": CONT}]
        try:
            b2, _ = c._post_payload(p2)
            info[variant] = {"usage": b2.get("usage")}
        except Exception as e:
            info[variant] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    out[name] = info
print(json.dumps(out, indent=1))
(ROOT / "docs/a46_data/probe_reasoning.json").write_text(json.dumps(out, indent=1))

"""A35: predict whether a group institution will pay from a model's solo answers alone ("reach"), and check the
predictor by transfer between GPT-6 Luna (A28) and Claude Haiku 5.5 (A33). No model calls.

Composition of a task (answers only, no institution outcome):
  pV    = P(voting among the ten is right)
  pPost = P(voting is wrong and the right answer is among the five posted)
  pNone = P(voting is wrong and the right answer is not among the five posted)
Board constants of a model (from its institution outcomes, pooled over tasks):
  k_keep = P(plain board right | voting right)
  k_post = P(plain board right | voting wrong, right answer posted)
  k_none = P(plain board right | voting wrong, right answer not posted)
Predicted plain board on a task = pV*k_keep + pPost*k_post + pNone*k_none; predicted premium = that minus pV.

The triggered advocate board runs where 3 or more posted answers agree ("consensus"). On consensus boards the cells are
  lead right / lead wrong with the right answer posted / lead wrong with it not posted,
and a model's advocate and plain-board rates in each cell give the predicted advocate gain on a task:
  sum over cells of P(consensus and cell) * (advocate rate - plain rate).

Inputs for Luna and Haiku: docs/a34_data/board_features_{luna,haiku}.jsonl (every live board of A28 and A33, rebuilt
from the banks and checked by scripts/a34/features.py). For a model that has only answers (Gemma), composition() is
estimated by drawing random ten-answer boards from its bank (composition_from_bank)."""
from __future__ import annotations

import argparse, json, pathlib, random, statistics as st
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
CELLS = ("lead_right", "lead_wrong_posted", "lead_wrong_none")


def load_rows(model: str) -> list[dict]:
    return [json.loads(l) for l in open(ROOT / f"docs/a34_data/board_features_{model}.jsonl")]


def _cell(r: dict) -> str:
    if r["lead_correct"]:
        return "lead_right"
    return "lead_wrong_posted" if r["right5"] > 0 else "lead_wrong_none"


def composition(rows: list[dict]) -> dict:
    """Per task: probabilities from the answers on its boards only."""
    by = defaultdict(list)
    for r in rows:
        by[r["problem_id"]].append(r)
    out = {}
    for t, rs in by.items():
        n = len(rs)
        c = {"n": n, "env": rs[0].get("env"),
             "pV": sum(r["V"] for r in rs) / n,
             "pPost": sum(1 for r in rs if not r["V"] and r["right5"] > 0) / n,
             "pNone": sum(1 for r in rs if not r["V"] and r["right5"] == 0) / n}
        for cell in CELLS:
            c["pc_" + cell] = sum(1 for r in rs if r["consensus"] and _cell(r) == cell) / n
        out[t] = c
    return out


def constants(rows: list[dict]) -> dict:
    """A model's board and advocate rates, pooled over its tasks."""
    def rate(sel, key):
        v = [r[key] for r in sel if r[key] is not None]
        return (sum(v) / len(v), len(v)) if v else (None, 0)
    b = [r for r in rows if r["B"] is not None]
    k = {"k_keep": rate([r for r in b if r["V"]], "B"),
         "k_post": rate([r for r in b if not r["V"] and r["right5"] > 0], "B"),
         "k_none": rate([r for r in b if not r["V"] and r["right5"] == 0], "B")}
    both = [r for r in rows if r["consensus"] and r["A"] is not None and r["B"] is not None]
    for cell in CELLS:
        sel = [r for r in both if _cell(r) == cell]
        k["a_" + cell] = rate(sel, "A")
        k["b_" + cell] = rate(sel, "B")
    return {key: {"rate": v[0], "n": v[1]} for key, v in k.items()}


def predict_task(c: dict, k: dict) -> dict:
    g = lambda key: k[key]["rate"]
    board = c["pV"] * g("k_keep") + c["pPost"] * g("k_post") + c["pNone"] * g("k_none")
    adv = sum(c["pc_" + cell] * (g("a_" + cell) - g("b_" + cell)) for cell in CELLS
              if g("a_" + cell) is not None and g("b_" + cell) is not None)
    # the most an advocate could add: every wrong-lead consensus board with the right answer posted turned right
    ceiling = c["pc_lead_wrong_posted"] * (1 - g("b_lead_wrong_posted")) if g("b_lead_wrong_posted") is not None else None
    return {"board_premium": board - c["pV"], "advocate_gain": adv, "advocate_ceiling": ceiling}


def measured(rows: list[dict]) -> dict:
    by_b = defaultdict(list); by_a = defaultdict(list)
    for r in rows:
        if r["B"] is not None:
            by_b[r["problem_id"]].append(r["B"] - r["V"])
        if r["consensus"] and r["A"] is not None and r["B"] is not None:
            by_a[r["problem_id"]].append(r["A"] - r["B"])
    return {t: {"board_premium": st.mean(by_b[t]) if by_b[t] else None, "n_board": len(by_b[t]),
                "advocate_gain": st.mean(by_a[t]) if by_a[t] else None, "n_adv": len(by_a[t])} for t in set(by_b) | set(by_a)}


def spearman(x: list[float], y: list[float]) -> float:
    def rk(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for m in range(i, j + 1):
                r[o[m]] = (i + j) / 2
            i = j + 1
        return r
    if len(x) < 3:
        return float("nan")
    a, b = rk(x), rk(y); ma, mb = st.mean(a), st.mean(b)
    num = sum((p - ma) * (q - mb) for p, q in zip(a, b))
    den = (sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b)) ** 0.5
    return num / den if den else float("nan")


def env_level(rows: list[dict], comp: dict, k: dict) -> dict:
    """Board-weighted predicted and measured premiums per environment."""
    out = {}
    meas = measured(rows)
    for env in sorted({c["env"] for c in comp.values()}):
        ts = [t for t, c in comp.items() if c["env"] == env and meas.get(t, {}).get("n_board")]
        w = {t: meas[t]["n_board"] for t in ts}; W = sum(w.values())
        pb = sum(w[t] * predict_task(comp[t], k)["board_premium"] for t in ts) / W
        mb = sum(w[t] * meas[t]["board_premium"] for t in ts) / W
        ta = [t for t in ts if meas[t]["n_adv"]]
        wa = {t: meas[t]["n_adv"] for t in ta}; Wa = sum(wa.values())
        pa = sum(wa[t] * predict_task(comp[t], k)["advocate_gain"] for t in ta) / Wa if Wa else None
        ma = sum(wa[t] * meas[t]["advocate_gain"] for t in ta) / Wa if Wa else None
        per = [(predict_task(comp[t], k)["board_premium"], meas[t]["board_premium"]) for t in ts if meas[t]["n_board"] >= 30]
        out[env] = {"tasks": len(ts), "boards": W,
                    "board_premium_predicted": round(pb, 4), "board_premium_measured": round(mb, 4), "board_error": round(pb - mb, 4),
                    "advocate_gain_predicted": None if pa is None else round(pa, 4),
                    "advocate_gain_measured": None if ma is None else round(ma, 4),
                    "per_task_spearman_board": round(spearman([p for p, _ in per], [m for _, m in per]), 3),
                    "per_task_mae_board": round(st.mean(abs(p - m) for p, m in per), 4) if per else None,
                    "tasks_in_per_task": len(per)}
    return out


def validate(a: str = "luna", b: str = "haiku") -> dict:
    rows = {m: load_rows(m) for m in (a, b)}
    comp = {m: composition(rows[m]) for m in rows}
    k = {m: constants(rows[m]) for m in rows}
    res = {"constants": k, "transfer": {}, "own": {}}
    for src, dst in ((a, b), (b, a)):
        res["transfer"][f"{src}_constants_on_{dst}"] = env_level(rows[dst], comp[dst], k[src])
    for m in rows:
        res["own"][m] = env_level(rows[m], comp[m], k[m])
    return res


def plurality_index(keys: list) -> int | None:
    """The repo's plurality rule: most frequent answer, ties to the earliest; unreadable answers (None) abstain."""
    counts, first = {}, {}
    for i, x in enumerate(keys):
        if x is None:
            continue
        counts[x] = counts.get(x, 0) + 1; first.setdefault(x, i)
    if not counts:
        return None
    best = max(counts.values())
    return min((x for x in counts if counts[x] == best), key=lambda x: first[x])


def composition_from_bank(bank: dict, draws: int = 3000, seed: int = 20261011) -> dict:
    """bank: task -> list of {"key": hashable answer identity or None, "exact": bool}. Draws ten answers without
    replacement (with replacement if the bank holds fewer than ten), posts the first five."""
    rng = random.Random(seed); rows = []
    for t, answers in sorted(bank.items()):
        for _ in range(draws):
            ten = rng.sample(answers, 10) if len(answers) >= 10 else [rng.choice(answers) for _ in range(10)]
            keys = [x["key"] for x in ten]; right = {x["key"] for x in ten if x["exact"]}
            win = plurality_index(keys)
            five = keys[:5]; lead = plurality_index(five)
            lead_count = five.count(lead) if lead is not None else 0
            rows.append({"problem_id": t, "env": None, "V": int(win is not None and win in right),
                         "right5": sum(1 for x in ten[:5] if x["exact"]), "consensus": lead_count >= 3,
                         "lead_correct": lead is not None and lead in right, "B": None, "A": None})
    return composition(rows)


def main() -> None:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate"); v.add_argument("--out", default="docs/a35_data/validation.json")
    a = ap.parse_args()
    if a.cmd == "validate":
        res = validate()
        p = ROOT / a.out; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(res, indent=1))
        print(json.dumps({"transfer": res["transfer"], "own": res["own"]}, indent=1))


if __name__ == "__main__":
    main()

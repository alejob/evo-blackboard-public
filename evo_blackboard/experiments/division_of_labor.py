"""A18: division of labor on the board. Proposers post; refuters check each posted proposal against the task's worked
examples and post verdicts; deciders read the proposals with the verdicts attached and answer.

Refuters never propose an answer and never see the test output. Deciders use the designated board's reply format
(grid, short rationale, confidence), so their answers are scored exactly like the current deliberators'. Nothing here
changes the existing board: it adds two renderers, a schema and a parser."""
from __future__ import annotations

import json
from typing import Any

from evo_blackboard.benchmarks.arc_agi import ArcTask, render_arc_prompt
from evo_blackboard.experiments.board_rules import (ADOPT_POLICY_TEXT, RATIONALE_DISPLAY_CAP, BoardRules, _render_grid,
                                                    _reply_instruction, wants_confidence, wants_rationale)

_TASK_REPLY_MARKER = 'Reply with JSON only: {"output": [[...], [...]]}'
NOTE_DISPLAY_CAP = 300

REFUTER_INSTRUCTION = (
    "You are a refuter. Do not solve the task yourself and do not propose an answer. Your only job is to check each "
    "proposal above against the worked examples. For each proposal, work out the transformation rule its author used, "
    "from the proposed test output and the rationale. Apply that rule to the input of every worked example and compare "
    "the result with that example's actual output. A proposal fits only if its rule reproduces every example output "
    "exactly; an unreadable proposal does not fit.")


def _task_block(task: ArcTask) -> str:
    """The task as every worker sees it (instructions, worked examples, test input), without the reply instruction."""
    base = render_arc_prompt(task, mode="test_only").rstrip()
    cut = base.rfind(_TASK_REPLY_MARKER)
    if cut < 0:  # fail closed if the upstream wording changes
        raise ValueError("task reply marker not found; render_arc_prompt wording changed")
    return base[:cut].rstrip()


def _proposal_lines(i: int, prop: dict[str, Any], show_rationale: bool, show_confidence: bool) -> list[str]:
    grid = prop.get("grid")
    if grid is None:
        return [f"## Proposal {i}", "(unreadable)"]
    lines = [f"## Proposal {i} ({len(grid)}x{len(grid[0])})", _render_grid(grid)]
    if show_rationale and prop.get("rationale"):
        lines.append(f"Rationale: {str(prop['rationale'])[:RATIONALE_DISPLAY_CAP]}")
    if show_confidence and prop.get("confidence"):
        lines.append(f"Stated confidence: {prop['confidence']}")
    return lines


def render_refuter_prompt(task: ArcTask, posted: list[dict[str, Any]]) -> str:
    """posted: proposals in the order this refuter sees them (grid, rationale, confidence)."""
    n = len(posted)
    blocks = [_task_block(task), "", "---", "",
              f"{n} workers independently attempted this task. Their proposals are listed below in no particular order. "
              "Any, all, or none of them may be wrong.", ""]
    for i, prop in enumerate(posted, start=1):
        blocks += _proposal_lines(i, prop, True, True) + [""]
    blocks += [REFUTER_INSTRUCTION, "",
               'Reply with JSON only: {"verdicts": [{"proposal": <its number>, "fits_all_examples": true or false, '
               '"first_failing_example": <the number of the first example its rule gets wrong, or 0 if none>, '
               '"note": "<at most 40 words: where and how it fails, or why it fits>"}, ...]} with one verdict per '
               f"proposal, proposals 1 to {n} in order. No prose, no code fences."]
    return "\n".join(blocks)


def refuter_schema(task: ArcTask, n_posted: int) -> dict[str, Any]:
    verdict = {"type": "object",
               "properties": {"proposal": {"type": "integer", "enum": list(range(1, n_posted + 1))},
                              "fits_all_examples": {"type": "boolean"},
                              "first_failing_example": {"type": "integer", "enum": list(range(0, len(task.train_pairs) + 1))},
                              "note": {"type": "string"}},
               "required": ["proposal", "fits_all_examples", "first_failing_example", "note"],
               "additionalProperties": False}
    return {"type": "object", "properties": {"verdicts": {"type": "array", "items": verdict}},
            "required": ["verdicts"], "additionalProperties": False}


def parse_verdicts(text: str, n_posted: int) -> tuple[dict[int, dict[str, Any]] | None, list[str]]:
    """Return ({proposal number seen by the refuter: verdict}, errors). Never raises on model output."""
    try:
        body = json.loads(text.strip())
        items = body["verdicts"]
    except (ValueError, KeyError, TypeError, AttributeError):
        return None, ["unparseable refuter reply"]
    out: dict[int, dict[str, Any]] = {}
    errors: list[str] = []
    for v in items if isinstance(items, list) else []:
        try:
            i = int(v["proposal"])
            if not 1 <= i <= n_posted or i in out:
                errors.append(f"bad or repeated proposal number {i}"); continue
            out[i] = {"fits": bool(v["fits_all_examples"]), "first_failing_example": int(v["first_failing_example"]),
                      "note": str(v.get("note") or "")[:NOTE_DISPLAY_CAP]}
        except (KeyError, TypeError, ValueError):
            errors.append("malformed verdict")
    if len(out) < n_posted:
        errors.append(f"verdicts for {len(out)} of {n_posted} proposals")
    return (out or None), errors


def _verdict_line(r: int, v: dict[str, Any] | None) -> str:
    if v is None:
        return f"- Refuter {r}: no check recorded for this proposal"
    if v["fits"]:
        verdict = "fits every worked example"
    elif v["first_failing_example"]:
        verdict = f"does not fit; first fails example {v['first_failing_example']}"
    else:
        verdict = "does not fit"
    return f"- Refuter {r}: {verdict}" + (f". Note: {v['note']}" if v.get("note") else "")


def render_decider_prompt(task: ArcTask, posted: list[dict[str, Any]], checks: list[list[dict[str, Any] | None]],
                          rules: BoardRules) -> str:
    """posted: proposals in the order this decider sees them. checks[j][r]: refuter r's verdict on posted[j] (None if
    that refuter produced none). Same closing instruction and reply format as the designated board."""
    n, n_ref = len(posted), (len(checks[0]) if checks else 0)
    blocks = [render_arc_prompt(task, mode="test_only").rstrip(), "", "---", "",
              f"{n} other workers independently attempted this task. Their proposals are listed below in no particular "
              "order. They are proposals, not answers: any, all, or none of them may be wrong.",
              f"Then {n_ref} refuters, who did not attempt the task, checked each proposal against the worked examples. "
              "Their checks are listed under each proposal. Refuters can be wrong too.", ""]
    for i, prop in enumerate(posted, start=1):
        blocks += _proposal_lines(i, prop, wants_rationale(rules), wants_confidence(rules))
        blocks += ["Refuter checks:"] + [_verdict_line(r, checks[i - 1][r - 1]) for r in range(1, n_ref + 1)] + [""]
    blocks += [ADOPT_POLICY_TEXT[rules.adopt_policy], "", _reply_instruction(rules)]
    return "\n".join(blocks)

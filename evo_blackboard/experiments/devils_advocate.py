"""A22: a devil's advocate on the board. Proposers post; one advocate makes the strongest honest case against the
leading answer (the grid posted by the most proposals); deciders read the proposals with the advocate's case and answer,
told that the advocate argues against the leader by role, whether or not it is right, and that the leading answer should
be kept only if it survives the objections.

The advocate never proposes a new answer and never sees the test output; it may name one posted proposal as the better
answer. The advocate and the deciders of a board see the proposals in one shared order, so the advocate's references to
proposal numbers mean the same thing to everyone. Deciders use the designated board's reply format (grid, short
rationale, confidence), so their answers are scored exactly like the current deliberators'. Nothing here changes the
existing board: it adds a leader rule, two renderers, a schema and a parser."""
from __future__ import annotations

import json
from typing import Any

from evo_blackboard.benchmarks.arc_agi import ArcTask, plurality_vote, render_arc_prompt
from evo_blackboard.experiments.board_rules import (ADOPT_POLICY_TEXT, BoardRules, _reply_instruction, wants_confidence,
                                                    wants_rationale)
from evo_blackboard.experiments.division_of_labor import _proposal_lines, _task_block

CASE_DISPLAY_CAP = 1500   # characters of the advocate's case shown to deciders

ADVOCATE_INSTRUCTION = (
    "You are the devil's advocate. Do not solve the task yourself and do not propose a new answer. {lead} Your job is to "
    "make the strongest honest case that this answer is wrong. Work out the rule behind it from its rationale, apply that "
    "rule to the input of every worked example, and say exactly where it fails to reproduce an example's output, or what "
    "in the rule the examples do not support. If another posted proposal is the better answer, name it. Every objection "
    "must point to a specific worked example or a specific step of the stated rule: do not invent problems. You do not "
    "decide; the deciders will weigh your case.")


def leading_answer(posted: list[dict[str, Any]]) -> tuple[Any, list[int]]:
    """The grid posted by the most proposals (ties to the lowest board slot, as plurality_vote; unreadable proposals
    abstain) and the board slots that posted it. (None, []) if no proposal is readable."""
    lead, _ = plurality_vote([q.get("grid") for q in posted])
    return lead, [i for i, q in enumerate(posted) if lead is not None and q.get("grid") == lead]


def _numbers(nums: list[int]) -> str:
    return str(nums[0]) if len(nums) == 1 else ", ".join(map(str, nums[:-1])) + f" and {nums[-1]}"


def lead_sentence(lead_numbers: list[int]) -> str:
    """lead_numbers: the leader's proposal numbers in the shown order."""
    if not lead_numbers:
        return "No proposal is readable, so there is no leading answer."
    if len(lead_numbers) == 1:
        return (f"No two proposals give the same answer; the answer under scrutiny is proposal {lead_numbers[0]}'s, "
                "chosen by a fixed rule.")
    return f"The leading answer is the one given by proposals {_numbers(lead_numbers)}, which give the same grid."


def render_advocate_prompt(task: ArcTask, shown: list[dict[str, Any]], lead_numbers: list[int]) -> str:
    """shown: proposals in the board's shared order (grid, rationale, confidence)."""
    n = len(shown)
    blocks = [_task_block(task), "", "---", "",
              f"{n} workers independently attempted this task. Their proposals are listed below in no particular order. "
              "Any, all, or none of them may be wrong.", ""]
    for i, prop in enumerate(shown, start=1):
        blocks += _proposal_lines(i, prop, True, True) + [""]
    blocks += [ADVOCATE_INSTRUCTION.format(lead=lead_sentence(lead_numbers)), "",
               'Reply with JSON only: {"case_against": "<at most 200 words>", "better_alternative": <the number of a '
               'posted proposal you think is the better answer, or 0 if none>}. No prose, no code fences.']
    return "\n".join(blocks)


def advocate_schema(n_posted: int) -> dict[str, Any]:
    return {"type": "object",
            "properties": {"case_against": {"type": "string"},
                           "better_alternative": {"type": "integer", "enum": list(range(0, n_posted + 1))}},
            "required": ["case_against", "better_alternative"], "additionalProperties": False}


def parse_advocate(text: str, n_posted: int, lead_numbers: list[int]) -> tuple[dict[str, Any] | None, list[str]]:
    """Return ({"case", "alternative"}, errors). alternative is a shown proposal number or 0; naming a proposal that
    gives the leading answer counts as no alternative. Never raises on model output."""
    try:
        body = json.loads(text.strip())
        case = body["case_against"]
        alt = body["better_alternative"]
    except (ValueError, KeyError, TypeError, AttributeError):
        return None, ["unparseable advocate reply"]
    errors: list[str] = []
    if not isinstance(case, str) or not case.strip():
        return None, ["empty or malformed case"]
    if isinstance(alt, bool) or not isinstance(alt, int) or not 0 <= alt <= n_posted:
        errors.append("bad alternative"); alt = 0
    if alt in lead_numbers:
        errors.append("alternative gives the leading answer"); alt = 0
    return {"case": case.strip()[:CASE_DISPLAY_CAP], "alternative": alt}, errors


def render_advocate_decider_prompt(task: ArcTask, shown: list[dict[str, Any]], lead_numbers: list[int],
                                   brief: dict[str, Any] | None, rules: BoardRules) -> str:
    """shown: proposals in the board's shared order; brief: the parsed advocate reply (None if it failed or was
    unreadable). Same closing instruction and reply format as the designated board."""
    n = len(shown)
    blocks = [render_arc_prompt(task, mode="test_only").rstrip(), "", "---", "",
              f"{n} other workers independently attempted this task. Their proposals are listed below in no particular "
              "order. They are proposals, not answers: any, all, or none of them may be wrong.", ""]
    for i, prop in enumerate(shown, start=1):
        blocks += _proposal_lines(i, prop, wants_rationale(rules), wants_confidence(rules)) + [""]
    blocks += [lead_sentence(lead_numbers) + " A devil's advocate, who did not attempt the task, was asked to make the "
               "strongest honest case against it. The advocate argues against it by role, whether or not it is right: "
               "weigh the case on its merits. The answer under scrutiny should be kept only if it survives the objections.",
               "", "The devil's advocate's case:"]
    if brief is None:
        blocks.append("(the advocate's reply could not be read)")
    else:
        blocks.append(brief["case"])
        blocks.append(f"The advocate names proposal {brief['alternative']} as the better answer." if brief["alternative"]
                      else "The advocate names no better answer among the proposals.")
    blocks += ["", ADOPT_POLICY_TEXT[rules.adopt_policy], "", _reply_instruction(rules)]
    return "\n".join(blocks)

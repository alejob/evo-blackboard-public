"""A26: a supervisor over the devil's advocate. The advocate makes the strongest honest case against the leading answer
(A22); a supervisor, who neither solves the task nor sees the test output, checks that case against the worked examples
before the deciders see it. If the supervisor finds that the case does not hold up, the case (and the alternative the
advocate named) is withheld, and the deciders are told that a supervisor checked it and withheld it. Otherwise the
deciders see exactly A22's prompt: the supervisor only removes objections, it never endorses one.

The supervisor reads the proposals in the board's shared order, so the advocate's proposal numbers mean the same thing to
it. Nothing here changes A22's board: it adds an instruction, two renderers, a schema and a parser."""
from __future__ import annotations

import json
from typing import Any

from evo_blackboard.benchmarks.arc_agi import ArcTask, render_arc_prompt
from evo_blackboard.experiments.board_rules import ADOPT_POLICY_TEXT, BoardRules, _reply_instruction, wants_confidence, wants_rationale
from evo_blackboard.experiments.devils_advocate import lead_sentence
from evo_blackboard.experiments.division_of_labor import _proposal_lines, _task_block

VERDICTS = ("holds", "fails", "unsure")
REASON_CAP = 1000   # characters of the supervisor's reason kept in the logs

SUPERVISOR_INSTRUCTION = (
    "You are the supervisor of a devil's advocate. Do not solve the task yourself and do not propose an answer. {lead} "
    "A devil's advocate, who did not attempt the task, was asked to make the strongest honest case against it; its case "
    "is below. Your job is to check that case. Take each specific claim it makes against the answer under scrutiny and "
    "test it against the worked examples: if it says the rule behind the answer fails to reproduce an example's output, "
    "apply that rule to that example's input yourself and see whether it really fails; if it says the answer breaks a "
    "pattern the examples show, check both that the examples show that pattern and that the answer really breaks it. The "
    "case holds if at least one specific claim is true and really shows a flaw in the answer under scrutiny. It fails if "
    "no claim does: every specific claim is wrong, or the true ones do not apply to this answer, or the case points to no "
    "specific example or step. If you cannot tell, say so. Your verdict decides what the deciders see: if the case fails, "
    "it is withheld from them.")


# A31 (Alejandro's "paranoid" supervisor): the same supervisor with a stance added after A26's instruction. A stance
# changes where the burden of proof lies and nothing else; with no stance the prompt is A26's, character for character.
SUPERVISOR_STANCES = {
    # hard to convince by the advocate's case
    "strict": (
        "Be hard to convince. The advocate was asked to argue against the answer whatever its merits, so a case that "
        "reads well proves nothing, and a wrong case that sounds right is exactly the kind that misleads the deciders. "
        "Treat each claim as false until you have reproduced it yourself, step by step, on a specific worked example. "
        "Count the case as holding only if you have verified a claim in full that way and it really shows a flaw in the "
        "answer under scrutiny. If you cannot tell, or any step of your check is uncertain, your verdict is \"fails\"."),
    # hard to satisfy about the group's answer
    "doubting": (
        "Be hard to satisfy about the answer under scrutiny. The workers who agree on it are copies of one model and "
        "tend to make the same mistake, so their agreement proves little. Count the case as failing only if you have "
        "checked every specific claim it makes and found each one false or beside the point. If any claim survives "
        "your check, or you cannot tell, your verdict is \"holds\"."),
}


def render_supervisor_prompt(task: ArcTask, shown: list[dict[str, Any]], lead_numbers: list[int], brief: dict[str, Any],
                             stance: str | None = None) -> str:
    """shown: proposals in the board's shared order; brief: the advocate's parsed reply ({"case", "alternative"});
    stance: None (A26's supervisor) or a key of SUPERVISOR_STANCES (A31)."""
    n = len(shown)
    blocks = [_task_block(task), "", "---", "",
              f"{n} workers independently attempted this task. Their proposals are listed below in no particular order. "
              "Any, all, or none of them may be wrong.", ""]
    for i, prop in enumerate(shown, start=1):
        blocks += _proposal_lines(i, prop, True, True) + [""]
    instruction = SUPERVISOR_INSTRUCTION.format(lead=lead_sentence(lead_numbers))
    if stance is not None:
        instruction += " " + SUPERVISOR_STANCES[stance]
    blocks += [instruction, "", "The devil's advocate's case:",
               brief["case"],
               (f"The advocate names proposal {brief['alternative']} as the better answer." if brief["alternative"]
                else "The advocate names no better answer among the proposals."), "",
               'Reply with JSON only: {"verdict": "holds", "fails" or "unsure", "reason": "<at most 120 words: which '
               'claim you tested and what you found>"}. No prose, no code fences.']
    return "\n".join(blocks)


def supervisor_schema() -> dict[str, Any]:
    return {"type": "object",
            "properties": {"verdict": {"type": "string", "enum": list(VERDICTS)}, "reason": {"type": "string"}},
            "required": ["verdict", "reason"], "additionalProperties": False}


def parse_supervisor(text: str) -> tuple[dict[str, Any] | None, list[str]]:
    """Return ({"verdict", "reason"}, errors). Never raises on model output; anything unreadable is None (and the case
    then passes through to the deciders unchanged)."""
    try:
        body = json.loads(text.strip())
        verdict = body["verdict"]
        reason = body.get("reason", "")
    except (ValueError, KeyError, TypeError, AttributeError):
        return None, ["unparseable supervisor reply"]
    if verdict not in VERDICTS:
        return None, ["bad verdict"]
    return {"verdict": verdict, "reason": str(reason).strip()[:REASON_CAP]}, []


def render_withheld_decider_prompt(task: ArcTask, shown: list[dict[str, Any]], lead_numbers: list[int],
                                   rules: BoardRules) -> str:
    """The deciders' prompt when the supervisor withheld the advocate's case: A22's decider prompt with the case replaced
    by the supervisor's note. Same closing instruction and reply format as the designated board."""
    n = len(shown)
    blocks = [render_arc_prompt(task, mode="test_only").rstrip(), "", "---", "",
              f"{n} other workers independently attempted this task. Their proposals are listed below in no particular "
              "order. They are proposals, not answers: any, all, or none of them may be wrong.", ""]
    for i, prop in enumerate(shown, start=1):
        blocks += _proposal_lines(i, prop, wants_rationale(rules), wants_confidence(rules)) + [""]
    blocks += [lead_sentence(lead_numbers) + " A devil's advocate, who did not attempt the task, was asked to make the "
               "strongest honest case against it. A supervisor checked that case against the worked examples, found that "
               "it does not hold up, and withheld it. Weigh the proposals on their merits.",
               "", ADOPT_POLICY_TEXT[rules.adopt_policy], "", _reply_instruction(rules)]
    return "\n".join(blocks)

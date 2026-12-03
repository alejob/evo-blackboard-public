"""A19 roles: the tool. Coders turn each posted proposal into a program, the locked box runs the programs
(rule_runner.py), and deciders read the proposals with the tool reports attached.

  coder       sees the task (instructions, worked examples, test input) and the posted proposals, exactly as A18's
              refuter does; writes, for each proposal, a function transform(grid) implementing the rule its author
              used. It does not propose an answer and never sees the test output.
  S1 decider  A18's decider, with every coder's tool report under each proposal instead of the refuters' verdicts.
  G1 decide   the plain board's deliberator prompt, with this agent's own tool report under each proposal.

Both decider prompts state the registered verdict rule in plain words and keep the designated board's reply format, so
their answers are scored exactly like the deliberators'. Additive: nothing existing changes."""
from __future__ import annotations

import json
import re
from typing import Any

from evo_blackboard.benchmarks.arc_agi import ArcTask, render_arc_prompt
from evo_blackboard.experiments.board_rules import (ADOPT_POLICY_TEXT, BoardRules, _reply_instruction, wants_confidence,
                                                    wants_rationale)
from evo_blackboard.experiments.division_of_labor import _proposal_lines, _task_block
from evo_blackboard.experiments.rule_runner import ALLOWED_MODULES, BUILTIN_WHITELIST, CNV, FAILS, FITS, MAX_SOURCE_CHARS

ALLOWED_BUILTINS_TEXT = ", ".join(n for n in BUILTIN_WHITELIST if n not in ("True", "False", "None"))

CODER_INSTRUCTION = (
    "You are a coder. Do not solve the task yourself and do not propose an answer. Your only job is to turn each proposal "
    "above into a program. For each proposal, work out the transformation rule its author used, from the proposed test "
    "output and the rationale, and write a Python function transform(grid) that implements that rule. Implement the rule "
    "as the author intended, even if you think it is wrong. The function must compute its output from the grid it is "
    "given: do not hard-code output grids and do not special-case particular inputs. We will run every program on the "
    "input of each worked example and on the test input, and compare the results with the examples' outputs and with "
    "the proposal's own test output.")

CODE_RULES = (
    "How to write the programs: plain Python 3.9. transform(grid) receives the grid as a list of rows, each a list of "
    "integers 0-9, and must return a new grid as a list of lists of integers 0-9 (lists, not tuples), at most 30x30. "
    "Define def transform(grid): at the top level of the program; helper functions are fine. You may import only "
    + ", ".join(ALLOWED_MODULES[:-1]) + " and " + ALLOWED_MODULES[-1] + ". The only built-in names available are "
    + ALLOWED_BUILTINS_TEXT + ". Nothing else exists: no print, open, type or getattr, and no other exception names. "
    "Not allowed: classes, with, global, async, type annotations, string .format, and any name or attribute that "
    "starts with an underscore (a lone _ as a throwaway variable is fine). Give only the "
    "program: no test code, no prints, no if __name__ block. Each program must be under "
    f"{MAX_SOURCE_CHARS:,} characters. If a proposal is unreadable, give an empty string as its code.")

TOOL_RULE_TEXT = (
    "How to read a tool report. A program was written to implement each proposal's rule, and we ran it on the input of "
    "every worked example and on the test input.\n"
    "- FITS: the program's output for the test input is exactly this proposal's posted answer, and the program "
    "reproduces every worked example's output exactly.\n"
    "- FAILS: the program's output for the test input is exactly this proposal's posted answer, but the program gets at "
    "least one worked example wrong. So a program that produces this proposal's answer gets a worked example wrong.\n"
    "- COULD NOT VERIFY: anything else: the program was rejected, crashed, timed out, returned an invalid grid, or did "
    "not reproduce this proposal's posted answer. COULD NOT VERIFY says nothing about the proposal, for or against.")

# A21 (calibrated report, registered after A19's results): the same definitions without A19's interpretive sentences
# ("So a program that produces this proposal's answer gets a worked example wrong"; "COULD NOT VERIFY says nothing about
# the proposal"), followed by how often each verdict came on correct and on wrong proposals elsewhere.
CALIBRATED_RULE_HEAD = (
    "How to read a tool report. A program was written to implement each proposal's rule, and we ran it on the input of "
    "every worked example and on the test input.\n"
    "- FITS: the program's output for the test input is exactly this proposal's posted answer, and the program "
    "reproduces every worked example's output exactly.\n"
    "- FAILS: the program's output for the test input is exactly this proposal's posted answer, but the program gets at "
    "least one worked example wrong.\n"
    "- COULD NOT VERIFY: anything else: the program was rejected, crashed, timed out, returned an invalid grid, or did "
    "not reproduce this proposal's posted answer.")


def calibrated_rule_text(rates: dict[str, tuple[int, int]]) -> str:
    """rates[verdict] = (percent of programs for correct proposals, percent for wrong proposals), measured elsewhere."""
    lines = [CALIBRATED_RULE_HEAD,
             "How much each verdict has told us. On other puzzles from the same collection, checked in the same way, the "
             "verdicts came out like this (share of programs):"]
    for v in ("FITS", "FAILS", "COULD NOT VERIFY"):
        c, w = rates[v]
        lines.append(f"- {v}: {c}% of the programs for proposals that were correct, and {w}% of those for proposals "
                     "that were wrong.")
    lines.append("A verdict is evidence about a proposal only insofar as it is more common for one kind than the other. A "
                 "program can reproduce a correct answer and still get a worked example wrong when the coder misreads part "
                 "of the rule, and a program written for a wrong answer usually does not reproduce that answer at all.")
    return "\n".join(lines)


_FENCE = re.compile(r"^\s*```[A-Za-z0-9_+-]*[ \t]*\n?|\n?[ \t]*```\s*$")


def render_coder_prompt(task: ArcTask, posted: list[dict[str, Any]]) -> str:
    """posted: proposals in the order this coder sees them (grid, rationale, confidence). The task block and proposal
    lines are A18's refuter prompt's, so coder and refuter see exactly the same evidence."""
    n = len(posted)
    blocks = [_task_block(task), "", "---", "",
              f"{n} workers independently attempted this task. Their proposals are listed below in no particular order. "
              "Any, all, or none of them may be wrong.", ""]
    for i, prop in enumerate(posted, start=1):
        blocks += _proposal_lines(i, prop, True, True) + [""]
    blocks += [CODER_INSTRUCTION, "", CODE_RULES, "",
               'Reply with JSON only: {"programs": [{"proposal": <its number>, "code": "<the whole program as one string>"}, '
               f"...]}} with one entry per proposal, proposals 1 to {n} in order. No prose, no code fences."]
    return "\n".join(blocks)


def coder_schema(n_posted: int) -> dict[str, Any]:
    item = {"type": "object",
            "properties": {"proposal": {"type": "integer", "enum": list(range(1, n_posted + 1))},
                           "code": {"type": "string"}},
            "required": ["proposal", "code"], "additionalProperties": False}
    return {"type": "object", "properties": {"programs": {"type": "array", "items": item}},
            "required": ["programs"], "additionalProperties": False}


def _strip_fence(text: str) -> str:
    return _FENCE.sub("", text) if text.lstrip().startswith("```") else text


def parse_programs(text: str, n_posted: int) -> tuple[dict[int, str] | None, list[str]]:
    """Return ({proposal number as the coder saw it: program source}, errors). Never raises on model output. An entry
    that cannot be read (bad or repeated number, missing or non-string code, empty code) is reported in errors and left
    out, so its proposal gets no program and its report says so."""
    try:
        body = json.loads(_strip_fence(str(text).strip()))
        items = body["programs"]
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return None, ["unparseable coder reply"]
    if not isinstance(items, list):
        return None, ["unparseable coder reply"]
    out: dict[int, str] = {}
    errors: list[str] = []
    for v in items:
        try:
            if isinstance(v["proposal"], bool) or not isinstance(v["code"], str):
                raise TypeError
            i = int(v["proposal"])
        except (KeyError, TypeError, ValueError):
            errors.append("unreadable entry")
            continue
        if not 1 <= i <= n_posted or i in out:
            errors.append(f"bad or repeated proposal number {i}")
            continue
        code = _strip_fence(v["code"])
        if not code.strip():
            errors.append(f"empty program for proposal {i}")
            continue
        out[i] = code
    if len(out) < n_posted:
        errors.append(f"programs for {len(out)} of {n_posted} proposals")
    return (out or None), errors


def _example_line(i: int, e: dict[str, Any]) -> str:
    if e["status"] == "pass":
        return f"- example {i}: pass"
    if e["status"] == "fail" and e.get("shape_mismatch"):
        (eh, ew), (gh, gw) = e["expected_shape"], e["got_shape"]
        return f"- example {i}: fail (shape mismatch: expected {eh}x{ew}, got {gh}x{gw})"
    if e["status"] == "fail":
        return f"- example {i}: fail ({e['cells_differing']} of {e['cells']} cells differ)"
    err = e.get("error") or ""
    why = ("it returned an invalid grid" if err.startswith("invalid grid") else
           "it timed out" if "timed out" in err else "it was not run" if err.startswith("not run") else "it crashed")
    return f"- example {i}: could not be checked ({why})"


def render_tool_report(check: dict[str, Any] | None, whose: str) -> list[str]:
    """Plain lines for one program's report on one proposal. whose: "coder 1's program", or "your program"."""
    lines = [f"Tool report on {whose}:"]
    if check is None or (check.get("status") is None and check.get("reason")):
        lines.append(f"- {(check or {}).get('reason') or 'no program was written for this proposal'}")
        return lines + [f"- verdict: {CNV}"]
    if check["reproduces_posted"] is None:
        lines.append(f"- reproduces this proposal's posted answer: no ({check.get('reason') or 'it gave no test output'})")
    else:
        lines.append(f"- reproduces this proposal's posted answer: {'yes' if check['reproduces_posted'] else 'no'}")
    if check["verdict"] != CNV:
        lines += [_example_line(i, e) for i, e in enumerate(check["examples"], start=1)]
    elif check["reproduces_posted"] and check.get("reason"):
        # Example-by-example lines are shown only for FITS and FAILS (review decision 2026-10-03, before any live
        # call): under COULD NOT VERIFY they describe a program that is not shown to be this proposal's rule.
        lines.append(f"- not checked: {check['reason']}")
    return lines + [f"- verdict: {check['verdict']}"]


def _decider_blocks(task: ArcTask, posted: list[dict[str, Any]], intro: str, reports_of, rules: BoardRules,
                    rule_text: str = TOOL_RULE_TEXT) -> str:
    n = len(posted)
    blocks = [render_arc_prompt(task, mode="test_only").rstrip(), "", "---", "",
              f"{n} other workers independently attempted this task. Their proposals are listed below in no particular "
              "order. They are proposals, not answers: any, all, or none of them may be wrong.", intro, "", rule_text, ""]
    for i, prop in enumerate(posted, start=1):
        blocks += _proposal_lines(i, prop, wants_rationale(rules), wants_confidence(rules))
        blocks += reports_of(i - 1) + [""]
    blocks += [ADOPT_POLICY_TEXT[rules.adopt_policy], "", _reply_instruction(rules)]
    return "\n".join(blocks)


def render_specialist_decider_prompt(task: ArcTask, posted: list[dict[str, Any]],
                                     reports: list[list[dict[str, Any] | None]], rules: BoardRules,
                                     rule_text: str = TOOL_RULE_TEXT) -> str:
    """S1. posted: proposals in this decider's order; reports[j][c]: coder c's check on posted[j] (None: that coder wrote
    no program for it). Same closing instruction and reply format as the designated board. rule_text: A19's
    TOOL_RULE_TEXT unless a calibrated text is passed (A21)."""
    n_c = len(reports[0]) if reports else 0
    intro = (f"Then {n_c} coders, who did not attempt the task, each wrote a program for every proposal implementing the "
             "rule its author used, and we ran every program. Each coder's tool report is listed under each proposal. "
             "Coders can be wrong too: a program can misread a proposal's rule.")
    return _decider_blocks(task, posted, intro, lambda j: [line for c in range(n_c)
                                                           for line in render_tool_report(reports[j][c], f"coder {c + 1}'s program")],
                           rules, rule_text)


def render_generalist_decider_prompt(task: ArcTask, posted: list[dict[str, Any]], reports: list[dict[str, Any] | None],
                                     rules: BoardRules) -> str:
    """G1's decide call. posted: proposals in this call's order; reports[j]: this agent's own check on posted[j]."""
    intro = ("Earlier, you wrote a program for every proposal implementing the rule its author used, and we ran your "
             "programs. Your tool report is listed under each proposal. Your programs can be wrong too: a program can "
             "misread a proposal's rule.")
    return _decider_blocks(task, posted, intro, lambda j: render_tool_report(reports[j], "your program"), rules)


VERDICTS = (FITS, FAILS, CNV)

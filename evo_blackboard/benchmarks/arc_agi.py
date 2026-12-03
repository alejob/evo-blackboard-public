"""ARC-AGI-1 benchmark family: loader, prompt, parser, schema, verifier.

The dataset (Apache 2.0, fchollet/ARC-AGI) is a local benchmark input and is
not versioned here; place it under `data/arc_agi_1/{training,evaluation}/`.

Why this family is a candidate at all: the verifier is deterministic. A
candidate grid either equals the held-out output or it does not, so the
blackboard can certify a record without a model in the loop, exactly as in
graph colouring.

Two output modes.

  * `test_only` is the standard ARC protocol -- predict the test output and
    nothing else. Use it for calibration, because it is what published scores
    measure.
  * `with_demos` additionally asks for a prediction on every demonstration
    input. Those have known outputs, so the fraction reproduced is a
    deterministic partial score that leaks nothing about the test answer.
    Graph colouring supplies such a gradient through its conflict count;
    ARC does not, and a protocol whose escalation is driven by partial credit
    has nothing to descend without one. Not yet exercised end to end.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from evo_blackboard.genomes.contracts import ValidationReport, VerificationResult

ARC_COLOR_COUNT = 10
ARC_MAX_SIDE = 30
ARC_PARSER_VERSION = "arc_agi_1_grid_parser_v1"
ARC_VERIFIER_VERSION = "arc_agi_1_exact_grid_v1"
ARC_TASK_PROMPT_VERSION = "arc_agi_1_task_v1.0.0"

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "arc_agi_1"

Grid = list[list[int]]


class ArcPair(BaseModel):
    input: Grid
    output: Grid


class ArcTask(BaseModel):
    task_id: str
    train_pairs: list[ArcPair] = Field(min_length=1)
    test_input: Grid
    test_output: Grid
    test_index: int = 0
    split_label: Literal["training", "evaluation"] = "evaluation"
    instance_fingerprint: str | None = Field(
        default=None, pattern=r"^sha256:[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_grids(self) -> "ArcTask":
        for label, grid in (
            [("test_input", self.test_input), ("test_output", self.test_output)]
            + [(f"train[{i}].{side}", getattr(pair, side))
               for i, pair in enumerate(self.train_pairs)
               for side in ("input", "output")]
        ):
            _assert_grid(grid, label)
        return self

    @property
    def problem_id(self) -> str:
        """Harness-facing identity; unique per (task, test index)."""
        return f"{self.task_id}_{self.test_index:02d}"


@dataclass(frozen=True)
class ArcScore:
    grid: Grid | None
    demo_grids: list[Grid] | None
    demo_match_fraction: float | None
    validation_report: ValidationReport
    verification_result: VerificationResult


def _assert_grid(grid: Any, label: str) -> None:
    if not isinstance(grid, list) or not grid:
        raise ValueError(f"{label}: grid must be a non-empty list of rows")
    width = None
    for row in grid:
        if not isinstance(row, list) or not row:
            raise ValueError(f"{label}: every row must be a non-empty list")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError(f"{label}: rows must all share one width")
        for cell in row:
            if isinstance(cell, bool) or not isinstance(cell, int):
                raise ValueError(f"{label}: cells must be integers")
            if not 0 <= cell < ARC_COLOR_COUNT:
                raise ValueError(f"{label}: cells must lie in 0..9")
    if len(grid) > ARC_MAX_SIDE or (width or 0) > ARC_MAX_SIDE:
        raise ValueError(f"{label}: grids are at most {ARC_MAX_SIDE}x{ARC_MAX_SIDE}")


def arc_instance_fingerprint(payload: dict[str, Any], task_id: str, test_index: int) -> str:
    canonical = json.dumps(
        {"task_id": task_id, "test_index": test_index, "payload": payload},
        sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_arc_tasks(
    split_label: Literal["training", "evaluation"] = "evaluation",
    *,
    count: int | None = None,
    seed: int | None = None,
    data_root: Path | None = None,
) -> list[ArcTask]:
    """Load tasks in a deterministic order, optionally sampling `count` of them.

    Sampling is seeded and drawn from the sorted full listing, so the same
    (split, count, seed) always yields the same task set on any machine.
    """
    root = Path(data_root or DEFAULT_DATA_ROOT) / split_label
    if not root.is_dir():
        raise FileNotFoundError(
            f"ARC-AGI-1 {split_label} split not found at {root}. The dataset is a "
            "local benchmark input and is not versioned in this repository.")
    files = sorted(root.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no task files under {root}")

    tasks: list[ArcTask] = []
    for path in files:
        payload = json.loads(path.read_text())
        pairs = [ArcPair(input=p["input"], output=p["output"]) for p in payload["train"]]
        for index, test_pair in enumerate(payload["test"]):
            tasks.append(ArcTask(
                task_id=path.stem,
                train_pairs=pairs,
                test_input=test_pair["input"],
                test_output=test_pair["output"],
                test_index=index,
                split_label=split_label,
                instance_fingerprint=arc_instance_fingerprint(payload, path.stem, index),
            ))
    if count is None:
        return tasks
    if count > len(tasks):
        raise ValueError(f"requested {count} tasks but the split holds {len(tasks)}")
    if seed is None:
        return tasks[:count]
    return sorted(random.Random(seed).sample(tasks, count), key=lambda t: t.problem_id)


def _render_grid(grid: Grid) -> str:
    return "\n".join(" ".join(str(cell) for cell in row) for row in grid)


def render_arc_prompt(task: ArcTask, *, mode: Literal["test_only", "with_demos"] = "test_only") -> str:
    blocks = [
        "You are solving an ARC-AGI task.",
        "",
        "Each example below applies ONE transformation rule to an input grid to "
        "produce an output grid. Grids are rectangular, rows are separated by "
        "newlines, and each cell is a digit 0-9 naming a colour. Grid dimensions "
        "may change between input and output.",
        "",
        "Infer the rule from the examples, then apply it to the test input.",
        "",
    ]
    for index, pair in enumerate(task.train_pairs, start=1):
        blocks += [
            f"## Example {index} input ({len(pair.input)}x{len(pair.input[0])})",
            _render_grid(pair.input),
            f"## Example {index} output ({len(pair.output)}x{len(pair.output[0])})",
            _render_grid(pair.output),
            "",
        ]
    blocks += [
        f"## Test input ({len(task.test_input)}x{len(task.test_input[0])})",
        _render_grid(task.test_input),
        "",
    ]
    if mode == "test_only":
        blocks += [
            'Reply with JSON only: {"output": [[...], [...]]} where output is the '
            "test output grid as a list of rows of integers. No prose, no code "
            "fences, no explanation.",
        ]
    else:
        blocks += [
            'Reply with JSON only: {"demo_outputs": [[[...]], ...], "output": [[...]]} '
            f"where demo_outputs holds your predicted output for each of the "
            f"{len(task.train_pairs)} example INPUTS in order, and output holds the "
            "test output grid. No prose, no code fences, no explanation.",
        ]
    return "\n".join(blocks)


_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)


def parse_arc_response(
    text: str, *, mode: Literal["test_only", "with_demos"] = "test_only"
) -> tuple[Grid | None, list[Grid] | None, list[str]]:
    """Return (test_grid, demo_grids, errors). Never raises on model output."""
    errors: list[str] = []
    if not isinstance(text, str) or not text.strip():
        return None, None, ["empty completion"]
    stripped = _FENCE.sub("", text).strip()
    try:
        payload = json.loads(stripped)
    except (ValueError, RecursionError):
        return None, None, ["malformed JSON"]
    if not isinstance(payload, dict):
        return None, None, ["top level must be an object"]

    grid = _coerce_grid(payload.get("output"), "output", errors)
    demos: list[Grid] | None = None
    if mode == "with_demos":
        raw = payload.get("demo_outputs")
        if not isinstance(raw, list):
            errors.append("demo_outputs must be a list")
        else:
            demos = []
            for index, candidate in enumerate(raw):
                coerced = _coerce_grid(candidate, f"demo_outputs[{index}]", errors)
                if coerced is None:
                    demos = None
                    break
                demos.append(coerced)
    return grid, demos, errors


def _coerce_grid(candidate: Any, label: str, errors: list[str]) -> Grid | None:
    if candidate is None:
        errors.append(f"{label} missing")
        return None
    try:
        _assert_grid(candidate, label)
    except ValueError as exc:
        errors.append(str(exc))
        return None
    return [list(row) for row in candidate]


def arc_structured_output_schema(
    task: ArcTask, *, mode: Literal["test_only", "with_demos"] = "test_only"
) -> dict[str, Any]:
    """Schema for one ARC answer.

    Output dimensions are not known in advance, so cells are constrained but
    extent is not. Rectangularity and the 30x30 bound are enforced by the
    parser, which sees the same constraints the generator intended.
    """
    row = {"type": "array", "items": {"type": "integer", "enum": list(range(ARC_COLOR_COUNT))}}
    grid = {"type": "array", "items": row}
    properties: dict[str, Any] = {"output": dict(grid)}
    if mode == "with_demos":
        properties = {
            "demo_outputs": {
                "type": "array",
                "items": dict(grid),
                "minItems": len(task.train_pairs),
                "maxItems": len(task.train_pairs),
            },
            "output": dict(grid),
        }
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def score_arc_response(
    task: ArcTask, text: str, *, mode: Literal["test_only", "with_demos"] = "test_only"
) -> ArcScore:
    grid, demos, errors = parse_arc_response(text, mode=mode)
    validation = ValidationReport(
        is_syntactically_valid=not errors and grid is not None, errors=errors)
    demo_fraction: float | None = None
    if demos is not None and mode == "with_demos":
        matched = sum(
            1 for pair, prediction in zip(task.train_pairs, demos)
            if prediction == pair.output)
        demo_fraction = matched / len(task.train_pairs)
    exact = grid is not None and grid == task.test_output
    verification = VerificationResult(
        is_semantically_correct=exact,
        score=1.0 if exact else 0.0,
        feedback_details={
            "expected_dimensions": [len(task.test_output), len(task.test_output[0])],
            "received_dimensions": (
                [len(grid), len(grid[0])] if grid else None),
            "demo_match_fraction": demo_fraction,
            "validation_errors": errors,
        },
    )
    return ArcScore(
        grid=grid, demo_grids=demos, demo_match_fraction=demo_fraction,
        validation_report=validation, verification_result=verification)


ARC_BOARD_PROMPT_VERSION = "arc_blackboard_v1"


def render_arc_board_prompt(task: ArcTask, peer_grids: list[Grid | None]) -> str:
    """Round-two prompt: the same task, plus what the other workers proposed.

    The board carries proposals and nothing else. No counts, no provenance, no
    authority markers, no scores -- none of the workers knows the answer, so
    there is nothing on the board that could leak one. Order is fixed by the
    caller (ascending seed) so position is not informative.

    Anything beyond the peer grids would confound the measurement: a count
    would make it a poll, provenance would make it a reputation system, and a
    score would smuggle in the verifier.
    """
    blocks = [render_arc_prompt(task, mode="test_only").rstrip(), "", "---", "",
              f"{len(peer_grids)} workers, including you, independently attempted this "
              "task. Their proposed test outputs are listed below in no particular "
              "order. They are proposals, not answers: any, all, or none of them "
              "may be wrong, and none has been checked.", ""]
    for index, grid in enumerate(peer_grids, start=1):
        if grid is None:
            blocks += [f"## Proposal {index}", "(unreadable)", ""]
        else:
            blocks += [f"## Proposal {index} ({len(grid)}x{len(grid[0])})",
                       _render_grid(grid), ""]
    blocks += [
        "Consider these proposals against the examples, then give your final "
        "answer. Agreeing with a proposal is fine if you judge it correct, and "
        "so is disagreeing with all of them.",
        "",
        'Reply with JSON only: {"output": [[...], [...]]}. No prose, no code '
        "fences, no explanation.",
    ]
    return "\n".join(blocks)


def plurality_vote(grids: list[Grid | None]) -> tuple[Grid | None, dict[str, Any]]:
    """Oracle-free aggregation: most frequent exact grid, ties to lowest index.

    Declared before the run and deterministic. Unreadable proposals abstain
    rather than voting for a malformed answer.
    """
    counts: list[tuple[Grid, int, int]] = []
    for index, grid in enumerate(grids):
        if grid is None:
            continue
        for slot, (existing, tally, first) in enumerate(counts):
            if existing == grid:
                counts[slot] = (existing, tally + 1, first)
                break
        else:
            counts.append((grid, 1, index))
    if not counts:
        return None, {"votes_cast": 0, "distinct": 0, "winner_votes": 0, "tied": False}
    best = max(tally for _, tally, _ in counts)
    winners = [(grid, first) for grid, tally, first in counts if tally == best]
    winners.sort(key=lambda pair: pair[1])
    return winners[0][0], {
        "votes_cast": sum(tally for _, tally, _ in counts),
        "distinct": len(counts),
        "winner_votes": best,
        "tied": len(winners) > 1,
    }

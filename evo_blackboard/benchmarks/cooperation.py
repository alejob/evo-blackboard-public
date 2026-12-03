"""Public problem adapters and oracle-free proposal evaluation for cooperation."""
from __future__ import annotations

import json
from typing import Any

from evo_blackboard.agents.schema_translation import validate_instance
from evo_blackboard.benchmarks.arc_agi import _assert_grid
from evo_blackboard.benchmarks.graph_coloring import GraphColoringProblem, verify_color_assignment
from evo_blackboard.genomes.cooperation import PublicEvaluation, PublicProblem, SealedProblem
from evo_blackboard.verification.arc_program import execute_arc_program


def proposal_schema(problem: PublicProblem) -> dict[str, Any]:
    """Only public input sizes/domains shape this schema; never a checker answer."""
    def obj(properties: dict) -> dict:
        return {"type": "object", "properties": properties,
                "required": list(properties), "additionalProperties": False}

    def array(items: dict, maximum: int, minimum: int = 0) -> dict:
        return {"type": "array", "items": items, "minItems": minimum, "maxItems": maximum}

    shared = {"parents": array({"type": "string"}, 2),
              "note": {"type": "string"}}
    if problem.family == "graph_coloring":
        n = len(problem.payload["nodes"])
        color = {"type": "integer", "minimum": 0, "maximum": problem.payload["color_count"] - 1}
        action = {"oneOf": [
            obj({"kind": {"const": "colors"}, "colors": array(color, n, n)}),
            obj({"kind": {"const": "patch"}, "moves": array(obj({
                "node": {"type": "integer", "minimum": 0, "maximum": n - 1},
                "color": color}), n, 1)}),
        ]}
    else:
        color = {"type": "integer", "minimum": 0, "maximum": 9}
        grid = array(array(color, 30, 1), 30, 1)
        operation = obj({"op": {"type": "string", "enum": [
            "rotate", "flip", "transpose", "recolor", "crop", "component", "scale",
            "tile", "translate", "fill_holes", "mirror"]},
            "args": array({"type": "integer", "minimum": -30, "maximum": 30}, 10)})
        n = len(problem.payload["test_inputs"])
        action = {"oneOf": [
            obj({"kind": {"const": "program"}, "program": array(operation, 8)}),
            obj({"kind": {"const": "grids"}, "outputs": array(grid, n, n)}),
        ]}
    return obj({**shared, "action": action})


def parse_proposal(problem: PublicProblem, text: str) -> dict[str, Any]:
    payload = json.loads(text)
    validate_instance(payload, proposal_schema(problem))
    if len(payload["note"]) > 400:
        raise ValueError("note exceeds 400 characters")
    if len(payload["parents"]) != len(set(payload["parents"])):
        raise ValueError("duplicate parent reference")
    return payload


def graph_action_schema(problem: PublicProblem, parent_ids: list[str]) -> dict[str, Any]:
    """V1.2 syntax/visibility constraints, with no solution or score filtering.

    Parent IDs come from the caller's frozen visibility snapshot. A patch has
    one scalar parent inside its action, so its cardinality cannot disagree
    with a separate lineage array. Every eligible parent remains selectable.
    """
    if problem.family != "graph_coloring":
        raise ValueError("graph action schema requires a graph problem")
    ids = sorted(set(parent_ids))
    legacy = proposal_schema(problem)
    colors, patch = legacy["properties"]["action"]["oneOf"]
    parents = {"type": "array", "items": ({"type": "string", "enum": ids}
               if ids else {"type": "string"}), "minItems": 0, "maxItems": min(2, len(ids)),
               "uniqueItems": True}
    colors["properties"]["parents"] = parents
    colors["required"].append("parents")
    actions = [colors]
    if ids:
        patch["properties"]["parent"] = {"type": "string", "enum": ids}
        patch["required"].append("parent")
        actions.append(patch)
    return {"type": "object", "properties": {
        "note": {"type": "string"},
        "action": {"oneOf": actions}},
        "required": ["note", "action"], "additionalProperties": False}


def parse_graph_action(text: str, schema: dict[str, Any]) -> dict[str, Any]:
    """Check the exact V1.2 request contract, then serialize canonical lineage.

    This does not infer, insert or repair a parent or change any coloring.
    Raw wire output stays in the response trace and durable response journal.
    """
    payload = json.loads(text)
    validate_instance(payload, schema)
    if len(payload["note"]) > 400:
        raise ValueError("note exceeds 400 characters")
    action = dict(payload["action"])
    parents = [action.pop("parent")] if action["kind"] == "patch" else action.pop("parents")
    return {"parents": parents, "note": payload["note"], "action": action}


def evaluate_proposal(
    problem: PublicProblem, action: dict[str, Any], *, parent_output: Any = None, seed: int,
) -> PublicEvaluation:
    """No sealed target is accepted by this function or exposed in its feedback."""
    try:
        if problem.family == "graph_coloring":
            nodes = problem.payload["nodes"]
            if action["kind"] == "colors":
                colors = list(action["colors"])
            elif action["kind"] == "patch":
                if not isinstance(parent_output, list) or len(parent_output) != len(nodes):
                    raise ValueError("patch requires one visible valid coloring parent")
                colors = list(parent_output)
                changed: set[int] = set()
                for move in action["moves"]:
                    if move["node"] in changed:
                        raise ValueError("duplicate patch node")
                    changed.add(move["node"])
                    colors[move["node"]] = move["color"]
            else:
                raise ValueError("invalid graph action")
            graph = GraphColoringProblem(problem_id=problem.problem_id,
                nodes=nodes, edges=problem.payload["edges"],
                color_count=problem.payload["color_count"], generator_seed=seed)
            if len(colors) != len(nodes):
                raise ValueError("color count does not match nodes")
            checked = verify_color_assignment(graph, dict(zip(nodes, colors)))
            if "validation_errors" in checked.feedback_details:
                raise ValueError("invalid coloring domain")
            return PublicEvaluation(valid=True, output=colors, score=checked.score,
                public_pass=checked.is_semantically_correct, feedback=checked.feedback_details)
        if action["kind"] == "grids":
            outputs = action["outputs"]
            if len(outputs) != len(problem.payload["test_inputs"]):
                raise ValueError("every test input requires a grid")
            for grid in outputs:
                _assert_grid(grid, "proposal")
            return PublicEvaluation(valid=True, output=outputs,
                                    feedback={"evidence_scope": "unverified_test_guesses"})
        if action["kind"] != "program":
            raise ValueError("invalid ARC action")
        matches: list[bool] = []
        demo_errors: list[str | None] = []
        for pair in problem.payload["train"]:
            try:
                predicted = execute_arc_program(action["program"], pair["input"], seed=seed)
                matches.append(predicted == pair["output"])
                demo_errors.append(None)
            except ValueError as exc:
                matches.append(False)
                demo_errors.append(str(exc))
        outputs = [execute_arc_program(action["program"], grid, seed=seed)
                   for grid in problem.payload["test_inputs"]]
        return PublicEvaluation(valid=True, output=outputs,
            score=sum(matches) / len(matches), public_pass=all(matches),
            feedback={"demo_matches": matches, "demo_errors": demo_errors,
                      "evidence_scope": "examples_only_test_unverified"})
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        return PublicEvaluation(valid=False, errors=[str(exc)])


def final_exact(problem: SealedProblem, output: Any, *, seed: int) -> bool:
    """Called only after the episode commits an immutable, oracle-free choice."""
    if output is None:
        return False
    if problem.public.family == "arc_agi_1":
        if not isinstance(output, list) or len(output) != len(problem.public.payload["test_inputs"]):
            return False
        try:
            for grid in output:
                _assert_grid(grid, "final candidate")
        except ValueError:
            return False
        return output == problem.answers
    result = evaluate_proposal(problem.public, {"kind": "colors", "colors": output}, seed=seed)
    return result.valid and result.public_pass

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any


GRAPH_COLORING_TASK_PROMPT_VERSION = "graph_coloring_task_v3.0.0"
GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_VERSION = (
    "graph_coloring_two_agent_audit_task_v1.0.0"
)
GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_1_VERSION = (
    "graph_coloring_two_agent_audit_task_v1.1.0"
)
GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_VERSION = (
    "graph_coloring_two_agent_audit_task_v1.2.0"
)
GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_3_VERSION = (
    "graph_coloring_two_agent_audit_task_v1.3.0"
)
GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_4_VERSION = (
    "graph_coloring_two_agent_audit_task_v1.4.0"
)
GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_5_VERSION = (
    "graph_coloring_two_agent_audit_task_v1.5.0"
)
GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_6_VERSION = (
    "graph_coloring_two_agent_audit_task_v1.6.0"
)
GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_7_VERSION = (
    "graph_coloring_two_agent_audit_task_v1.7.0"
)
GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_8_VERSION = (
    "graph_coloring_two_agent_audit_task_v1.8.0"
)
GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_9_VERSION = (
    "graph_coloring_two_agent_audit_task_v1.9.0"
)
GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_10_VERSION = (
    "graph_coloring_two_agent_audit_task_v1.10.0"
)
GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_11_VERSION = (
    "graph_coloring_two_agent_audit_task_v1.11.0"
)
GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_12_VERSION = (
    "graph_coloring_two_agent_audit_task_v1.12.0"
)
GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_13_VERSION = (
    "graph_coloring_two_agent_audit_task_v1.13.0"
)
GRAPH_COLORING_AGENT_ORGANIZED_V11A_PROMPT_VERSION = (
    "graph_coloring_agent_organized_v11a_task_v1.0.0"
)
GRAPH_COLORING_AGENT_ORGANIZED_V11B_PROMPT_VERSION = (
    "graph_coloring_agent_organized_v11b_task_v1.0.0"
)
GRAPH_COLORING_AGENT_ORGANIZED_V11C_PROMPT_VERSION = (
    "graph_coloring_agent_organized_v11c_task_v1.0.0"
)
GRAPH_COLORING_AGENT_ORGANIZED_V11D_PROMPT_VERSION = (
    "graph_coloring_agent_organized_v11d_task_v1.0.0"
)
GPQA_TASK_PROMPT_VERSION = "gpqa_task_v2.0.0"
TYPE2_TASK_PROMPT_VERSION = "type2_worker_prompt_v3.0.0"

REQUIRED_TASK_PROMPT_SECTIONS = (
    "Objective:",
    "Rules:",
    "Problem instance:",
    "Required output:",
)

_TASK_PROMPT_FILES = {
    GRAPH_COLORING_TASK_PROMPT_VERSION: "graph_coloring_v3.txt",
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_VERSION: (
        "graph_coloring_two_agent_audit_v1.txt"
    ),
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_1_VERSION: (
        "graph_coloring_two_agent_audit_v1_1.txt"
    ),
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_VERSION: (
        "graph_coloring_two_agent_audit_v1_2.txt"
    ),
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_3_VERSION: (
        "graph_coloring_two_agent_audit_v1_3.txt"
    ),
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_4_VERSION: (
        "graph_coloring_two_agent_audit_v1_4.txt"
    ),
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_5_VERSION: (
        "graph_coloring_two_agent_audit_v1_5.txt"
    ),
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_6_VERSION: (
        "graph_coloring_two_agent_audit_v1_6.txt"
    ),
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_7_VERSION: (
        "graph_coloring_two_agent_audit_v1_7.txt"
    ),
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_8_VERSION: (
        "graph_coloring_two_agent_audit_v1_8.txt"
    ),
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_9_VERSION: (
        "graph_coloring_two_agent_audit_v1_9.txt"
    ),
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_10_VERSION: (
        "graph_coloring_two_agent_audit_v1_10.txt"
    ),
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_11_VERSION: (
        "graph_coloring_two_agent_audit_v1_11.txt"
    ),
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_12_VERSION: (
        "graph_coloring_two_agent_audit_v1_12.txt"
    ),
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_13_VERSION: (
        "graph_coloring_two_agent_audit_v1_13.txt"
    ),
    GRAPH_COLORING_AGENT_ORGANIZED_V11A_PROMPT_VERSION: (
        "graph_coloring_agent_organized_v11a_v1.txt"
    ),
    GRAPH_COLORING_AGENT_ORGANIZED_V11B_PROMPT_VERSION: (
        "graph_coloring_agent_organized_v11b_v1.txt"
    ),
    GRAPH_COLORING_AGENT_ORGANIZED_V11C_PROMPT_VERSION: (
        "graph_coloring_agent_organized_v11c_v1.txt"
    ),
    GRAPH_COLORING_AGENT_ORGANIZED_V11D_PROMPT_VERSION: (
        "graph_coloring_agent_organized_v11d_v1.txt"
    ),
    GPQA_TASK_PROMPT_VERSION: "gpqa_v2.txt",
}


def load_benchmark_task_template(prompt_version: str) -> str:
    """Load one frozen benchmark prompt template and verify its human task brief."""

    try:
        filename = _TASK_PROMPT_FILES[prompt_version]
    except KeyError as exc:
        raise ValueError(f"unknown benchmark task prompt version: {prompt_version}") from exc
    template = (Path(__file__).parent / "prompts" / filename).read_text(encoding="utf-8")
    validate_explicit_task_prompt(template)
    return template


def render_benchmark_task_prompt(prompt_version: str, **values: Any) -> str:
    """Render a versioned task brief with explicit objective, rules, and output."""

    template = load_benchmark_task_template(prompt_version)
    try:
        prompt = template.format(prompt_version=prompt_version, **values)
    except KeyError as exc:
        raise ValueError(
            f"missing value {exc.args[0]!r} for benchmark task prompt {prompt_version}"
        ) from exc
    validate_explicit_task_prompt(prompt)
    return prompt.rstrip()


def benchmark_task_prompt_content_hash(prompt_version: str) -> str:
    """Return the stable identity of a frozen benchmark task template."""

    template = load_benchmark_task_template(prompt_version)
    return "sha256:" + hashlib.sha256(template.encode("utf-8")).hexdigest()


def benchmark_task_prompt_condition_hash(
    prompt_version: str,
    *,
    additional_instructions: str = "",
) -> str:
    """Identify a template plus its explicit experiment input instructions."""

    template = load_benchmark_task_template(prompt_version)
    payload = (
        f"prompt_version={prompt_version}\n"
        f"template_length={len(template)}\n"
        f"{template}\n"
        "--- additional experiment instructions ---\n"
        f"{additional_instructions}"
    )
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_explicit_task_prompt(prompt: str) -> None:
    """Reject prompts that do not tell a worker what task it is solving."""

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("benchmark task prompt must be non-empty")
    positions: list[int] = []
    for section in REQUIRED_TASK_PROMPT_SECTIONS:
        if prompt.count(section) != 1:
            raise ValueError(
                f"benchmark task prompt must contain required section {section!r} exactly once"
            )
        position = prompt.find(section)
        positions.append(position)
    if positions != sorted(positions):
        raise ValueError("benchmark task prompt sections must appear once in the required order")
    for index, section in enumerate(REQUIRED_TASK_PROMPT_SECTIONS):
        content_start = positions[index] + len(section)
        content_end = positions[index + 1] if index + 1 < len(positions) else len(prompt)
        if not prompt[content_start:content_end].strip():
            raise ValueError(f"benchmark task prompt section {section!r} must not be empty")

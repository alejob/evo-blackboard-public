from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

from pydantic import BaseModel, Field, field_validator

from evo_blackboard.genomes.contracts import (
    ProblemSpecification,
    ValidationReport,
    VerificationResult,
)
from evo_blackboard.benchmarks.prompting import (
    GPQA_TASK_PROMPT_VERSION,
    render_benchmark_task_prompt,
)

AnswerLetter = Literal["A", "B", "C", "D"]


class GPQAQuestion(BaseModel):
    problem_id: str
    question: str
    choices: dict[AnswerLetter, str]
    correct_answer: AnswerLetter
    token_budget: int = Field(default=512, gt=0)
    max_steps: int = Field(default=3, gt=0)
    split_label: str = "evolution"

    @field_validator("choices")
    @classmethod
    def require_four_choices(cls, choices: dict[str, str]) -> dict[str, str]:
        if set(choices) != {"A", "B", "C", "D"}:
            raise ValueError("choices must contain A, B, C, and D")
        return choices

    def to_problem_specification(self) -> ProblemSpecification:
        return ProblemSpecification(
            problem_id=self.problem_id,
            family="gpqa",
            description=self.question,
            raw_input={
                "question": self.question,
                "choices": self.choices,
                "correct_answer": self.correct_answer,
                "split_label": self.split_label,
            },
            validation_schema={"answer": "one uppercase letter A-D"},
            task_prompt_version=GPQA_TASK_PROMPT_VERSION,
            token_budget=self.token_budget,
            max_steps=self.max_steps,
        )


@dataclass(frozen=True)
class GPQAScore:
    answer: str | None
    validation_report: ValidationReport
    verification_result: VerificationResult

    @property
    def is_correct(self) -> bool:
        return self.verification_result.is_semantically_correct


def load_smoke_gpqa() -> list[GPQAQuestion]:
    rows = [
        (
            "gpqa_smoke_001",
            "In a simple mass spectrometry time-of-flight setup, which quantity most directly determines flight time for ions with equal charge and kinetic energy?",
            {"A": "Mass-to-charge ratio", "B": "Solution pH", "C": "Laser wavelength", "D": "Detector color"},
            "A",
        ),
        (
            "gpqa_smoke_002",
            "Which orbital angular momentum quantum number corresponds to a d orbital?",
            {"A": "0", "B": "1", "C": "2", "D": "3"},
            "C",
        ),
        (
            "gpqa_smoke_003",
            "For an ideal gas at fixed temperature, doubling volume changes pressure by which factor?",
            {"A": "4", "B": "2", "C": "1/2", "D": "1/4"},
            "C",
        ),
        (
            "gpqa_smoke_004",
            "Which bond is most directly disrupted when double-stranded DNA is melted without breaking the backbone?",
            {"A": "Phosphodiester", "B": "Peptide", "C": "Hydrogen", "D": "Glycosidic"},
            "C",
        ),
        (
            "gpqa_smoke_005",
            "A catalyst changes which thermodynamic or kinetic quantity for a reaction pathway?",
            {"A": "Equilibrium constant only", "B": "Activation energy", "C": "Mass balance", "D": "Atomic number"},
            "B",
        ),
        (
            "gpqa_smoke_006",
            "In Michaelis-Menten kinetics, Km is numerically equal to substrate concentration when velocity is what fraction of Vmax?",
            {"A": "1/4", "B": "1/3", "C": "1/2", "D": "3/4"},
            "C",
        ),
        (
            "gpqa_smoke_007",
            "Which enzyme class synthesizes DNA from a DNA template during PCR?",
            {"A": "Protease", "B": "RNA helicase", "C": "DNA polymerase", "D": "Ligase only"},
            "C",
        ),
        (
            "gpqa_smoke_008",
            "In oxidative phosphorylation, which gradient most directly powers ATP synthase?",
            {"A": "Sodium concentration in the nucleus", "B": "Glucose across the plasma membrane", "C": "Proton motive force across the inner mitochondrial membrane", "D": "Calcium inside lysosomes"},
            "C",
        ),
        (
            "gpqa_smoke_009",
            "Which cellular structure performs translation of messenger RNA into protein?",
            {"A": "Centrosome", "B": "Peroxisome", "C": "Ribosome", "D": "Golgi cisterna"},
            "C",
        ),
        (
            "gpqa_smoke_010",
            "For a diploid organism, homologous chromosomes separate during which meiotic stage?",
            {"A": "Prophase II", "B": "Metaphase II", "C": "Anaphase I", "D": "Anaphase II"},
            "C",
        ),
    ]
    return [
        GPQAQuestion(
            problem_id=problem_id,
            question=question,
            choices=choices,
            correct_answer=answer,  # type: ignore[arg-type]
        )
        for problem_id, question, choices, answer in rows
    ]


def load_gpqa_jsonl(path: str | Path) -> list[GPQAQuestion]:
    questions: list[GPQAQuestion] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            data = json.loads(line)
            choices = data.get("choices") or {
                key: data[key] for key in ("A", "B", "C", "D") if key in data
            }
            questions.append(
                GPQAQuestion(
                    problem_id=str(data.get("problem_id", f"gpqa_jsonl_{line_no:05d}")),
                    question=str(data["question"]),
                    choices=choices,
                    correct_answer=data["correct_answer"],
                    token_budget=int(data.get("token_budget", 512)),
                    max_steps=int(data.get("max_steps", 3)),
                    split_label=str(data.get("split_label", "evolution")),
                )
            )
    return questions


def deterministic_split(
    questions: Iterable[GPQAQuestion],
    *,
    seed: int,
    held_out_fraction: float = 0.5,
) -> tuple[list[GPQAQuestion], list[GPQAQuestion]]:
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    if isinstance(held_out_fraction, bool) or not isinstance(held_out_fraction, (int, float)):
        raise TypeError("held_out_fraction must be numeric")
    if not math.isfinite(float(held_out_fraction)) or not 0.0 < float(held_out_fraction) < 1.0:
        raise ValueError("held_out_fraction must be strictly between 0 and 1")
    ordered = sorted(questions, key=lambda q: q.problem_id)
    if len(ordered) < 2:
        raise ValueError("at least two GPQA questions are required for a split")
    if len({question.problem_id for question in ordered}) != len(ordered):
        raise ValueError("GPQA problem_id values must be unique before splitting")
    rng = random.Random(seed)
    shuffled = ordered[:]
    rng.shuffle(shuffled)
    held_count = max(1, min(len(shuffled) - 1, round(len(shuffled) * held_out_fraction)))
    held_ids = {item.problem_id for item in shuffled[:held_count]}
    evolution: list[GPQAQuestion] = []
    held_out: list[GPQAQuestion] = []
    for item in ordered:
        target = held_out if item.problem_id in held_ids else evolution
        target.append(item.model_copy(update={"split_label": "held_out" if target is held_out else "evolution"}))
    return evolution, held_out


def render_gpqa_prompt(question: GPQAQuestion, visible_records: list[dict] | None = None) -> str:
    visible = visible_records or []
    record_text = json.dumps(visible, sort_keys=True)
    choices = "\n".join(f"{letter}. {question.choices[letter]}" for letter in ("A", "B", "C", "D"))
    return render_benchmark_task_prompt(
        GPQA_TASK_PROMPT_VERSION,
        problem_id=question.problem_id,
        question=question.question,
        choices=choices,
        visible_records=record_text,
    )


def extract_gpqa_answer(raw_response: str) -> str | None:
    if not isinstance(raw_response, str):
        return None
    text = raw_response.strip()
    supported_formats = (
        r"([A-D])",
        r"\(([A-D])\)",
        r"(?:the\s+)?answer\s+is\s+([A-D])[.!]?",
        r"(?:the\s+)?answer\s*:\s*([A-D])[.!]?",
    )
    for pattern in supported_formats:
        match = re.fullmatch(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).upper()
    return None


def parse_gpqa_response(raw_response: str) -> dict[str, str | float] | None:
    if not isinstance(raw_response, str):
        return None
    try:
        payload = json.loads(raw_response)
    except (ValueError, TypeError, RecursionError):
        answer = extract_gpqa_answer(raw_response)
        return {"answer": answer, "confidence": 0.0} if answer else None
    if not isinstance(payload, dict):
        return None
    if set(payload) - {"answer", "confidence"}:
        return None
    raw_answer = payload.get("answer")
    if not isinstance(raw_answer, str):
        return None
    answer = raw_answer.strip().upper()
    if answer not in {"A", "B", "C", "D"}:
        return None
    confidence = payload.get("confidence", 0.0)
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return None
    try:
        numeric_confidence = float(confidence)
    except (OverflowError, TypeError, ValueError):
        return None
    if not math.isfinite(numeric_confidence) or not 0.0 <= numeric_confidence <= 1.0:
        return None
    return {"answer": answer, "confidence": numeric_confidence}


def validate_gpqa_answer(answer: str | None) -> ValidationReport:
    if answer not in {"A", "B", "C", "D"}:
        return ValidationReport(is_syntactically_valid=False, errors=["answer must be A, B, C, or D"])
    return ValidationReport(is_syntactically_valid=True, errors=[])


def verify_gpqa_answer(question: GPQAQuestion, answer: str | None) -> VerificationResult:
    correct = answer == question.correct_answer
    return VerificationResult(
        is_semantically_correct=correct,
        score=1.0 if correct else 0.0,
        feedback_details={"expected": question.correct_answer, "answer": answer},
    )


def score_gpqa_response(question: GPQAQuestion, raw_or_answer: str) -> GPQAScore:
    answer = raw_or_answer if raw_or_answer in {"A", "B", "C", "D"} else extract_gpqa_answer(raw_or_answer)
    validation = validate_gpqa_answer(answer)
    verification = (
        verify_gpqa_answer(question, answer)
        if validation.is_syntactically_valid
        else VerificationResult(
            is_semantically_correct=False,
            score=0.0,
            feedback_details={"reason": "unparseable"},
        )
    )
    return GPQAScore(answer=answer, validation_report=validation, verification_result=verification)

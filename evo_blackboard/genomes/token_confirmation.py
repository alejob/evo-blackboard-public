"""Frozen contracts for prospective ARC comparisons at equal token allowances."""
from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from evo_blackboard.genomes.board_rules_study import BoardProposal, BoardWorker, FrozenContract
from evo_blackboard.genomes.checkpoint import CheckpointConfig


class ConfirmationWorker(BoardWorker):
    model: str = "openai/gpt-6-luna"
    concurrency: Literal[1] = 1
    max_completion_tokens: int = Field(default=32768, strict=True, ge=1)
    provider: str = Field(min_length=1)


class ConfirmationSplit(FrozenContract):
    """Task identities include test index; family-level exclusion is also enforced."""
    seed: int = Field(strict=True)
    provenance: str = Field(min_length=1)
    development: list[str] = Field(default_factory=list)
    held_out: list[str] = Field(default_factory=list)
    additional_exposed: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def disjoint(self) -> "ConfirmationSplit":
        import re
        ids = self.development + self.held_out + self.additional_exposed
        if any(not re.fullmatch(r"[0-9a-f]{8}_[0-9]{2,}", name) for name in ids):
            raise ValueError("expected ARC task identities such as a1b2c3d4_00")
        if len(self.held_out) != len(set(self.held_out)):
            raise ValueError("duplicate held-out identities")
        exposed = {name.rsplit("_", 1)[0] for name in self.development + self.additional_exposed}
        if exposed & {name.rsplit("_", 1)[0] for name in self.held_out}:
            raise ValueError("held-out task family was used in development")
        return self


class ConfirmationConfig(FrozenContract):
    protocol: Literal["arc_token_confirmation_v1.0.0"] = "arc_token_confirmation_v1.0.0"
    condition_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    seed: int = Field(strict=True)
    execution_ready: bool = False
    output_dir: str
    split_path: str
    data_root: str
    benchmark: Literal["arc_agi_1", "arc_agi_2"]
    dataset_split: Literal["training", "evaluation"] = "evaluation"
    budgets: list[int] = Field(min_length=1)
    primary_budget: int = Field(strict=True, ge=1)
    study_token_limit: int = Field(strict=True, ge=1)
    replicates: int = Field(default=15, strict=True, ge=1)
    bootstrap_samples: int = Field(default=10000, strict=True, ge=100)
    agents: Literal[25] = 25
    proposers: Literal[13] = 13
    max_rationale_chars: int = Field(default=300, strict=True, ge=1, le=300)
    max_invalid_fraction: float = Field(default=0.10, ge=0, le=1)
    worker: ConfirmationWorker
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)

    @model_validator(mode="after")
    def valid_plan(self) -> "ConfirmationConfig":
        if any(type(b) is not int or b <= 0 for b in self.budgets):
            raise ValueError("budgets must be positive integers")
        if self.budgets != sorted(set(self.budgets)) or self.primary_budget not in self.budgets:
            raise ValueError("distinct increasing budgets must contain the primary budget")
        if self.execution_ready and "REPLACE" in self.worker.provider.upper():
            raise ValueError("select and freeze an actual provider before execution")
        return self


class TrialReservation(FrozenContract):
    initial_calls: int
    final_calls: int
    initial_prompt: int
    final_prompt: int
    completion_cap: int
    total: int


class ConfirmationEpisode(FrozenContract):
    arm: Literal["voting", "blackboard", "no_peer", "solo"]
    problem_id: str
    seed: int
    allowance: int
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int | None
    reasoning_usage_calls: int
    total_tokens: int
    remaining_tokens: int
    calls: int
    invalid_calls: int
    truncated_calls: int
    trials: int
    trial_reservation: int
    records: list[BoardProposal]
    vote_record_ids: list[str]
    output: list[list[int]] | None
    stop_reason: Literal["insufficient_complete_trial"] = "insufficient_complete_trial"

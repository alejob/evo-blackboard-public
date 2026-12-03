"""Typed contracts for the prospective, checkpointed board-rules condition."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evo_blackboard.genomes.checkpoint import CheckpointConfig
from evo_blackboard.genomes.contracts import EvidenceStatus


# Protocols that admit complete trials (preflight, bounded content, full completion caps).
COMPLETE_TRIAL_PROTOCOLS = frozenset({"board_rules_v3.1.0", "board_rules_v3.2.0"})


class FrozenContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BoardWorker(FrozenContract):
    endpoint: Literal["https://openrouter.ai/api/v1/chat/completions"] = "https://openrouter.ai/api/v1/chat/completions"
    model: str = "openai/gpt-5.6-luna"
    effort: Literal["medium"] = "medium"
    temperature: float = 0.0
    top_p: float = 1.0
    concurrency: int = Field(default=5, ge=1, le=5)
    timeout: int = Field(default=900, ge=1)
    max_completion_tokens: int = Field(default=16384, ge=1)


class BoardBudget(FrozenContract):
    episode_tokens: int = Field(default=131072, ge=1)
    study_tokens: int = Field(default=1_000_000_000, ge=1)
    min_completion_tokens: int = Field(default=256, ge=1)
    consumption_tolerance: float = Field(default=0.10, ge=0, le=1)
    matching: Literal["equal_predeclared_ceiling"] = "equal_predeclared_ceiling"
    prompt_reservation: Literal["wire_utf8_bytes_plus_512", "wire_utf8_three_quarters_plus_512"] = "wire_utf8_bytes_plus_512"


class BoardContentLimits(FrozenContract):
    max_grid_side: Literal[30] = 30
    max_rationale_chars: int = Field(default=300, ge=1, le=300)


class BoardSearch(FrozenContract):
    population: int = Field(default=12, ge=2)
    survivors: int = Field(default=4, ge=1)
    generations: int = Field(default=8, ge=1)
    tasks_per_generation: int = Field(default=8, ge=1)
    selection_seeds: list[int] = Field(default_factory=lambda: [61001, 61002, 61003], min_length=1)
    control_seeds: list[int] = Field(default_factory=lambda: [61001, 61002])
    nomination_generations: int = Field(default=3, ge=1)
    validation_replicates: int = Field(default=3, ge=1)
    final_replicates: int = Field(default=15, ge=1)

    @model_validator(mode="after")
    def valid_search(self) -> "BoardSearch":
        if self.survivors >= self.population or self.nomination_generations > self.generations:
            raise ValueError("invalid survivors or nomination window")
        for seeds in (self.selection_seeds, self.control_seeds):
            if len(set(seeds)) != len(seeds):
                raise ValueError("replicate seeds must be unique")
        if not set(self.control_seeds) <= set(self.selection_seeds):
            raise ValueError("each control requires a matched selection seed")
        return self


class BoardStudyConfig(FrozenContract):
    protocol: Literal["board_rules_v3.0.0", "board_rules_v3.1.0", "board_rules_v3.2.0"] = "board_rules_v3.0.0"
    condition_id: str = Field(default="arc_board_rules_recovery_compute_validation_v3", pattern=r"^[a-zA-Z0-9_-]+$")
    seed: int = 2026091701
    output_dir: str
    split_path: str
    data_root: str = "data/arc_agi_1"
    dataset_split: Literal["training", "evaluation"] = "evaluation"
    workers: Literal[5] = 5
    max_invalid_fraction: float = Field(default=0.10, ge=0, le=1)
    worker: BoardWorker = Field(default_factory=BoardWorker)
    budget: BoardBudget = Field(default_factory=BoardBudget)
    content: BoardContentLimits = Field(default_factory=BoardContentLimits)
    search: BoardSearch = Field(default_factory=BoardSearch)
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)

    @model_validator(mode="after")
    def valid_budget(self) -> "BoardStudyConfig":
        if self.budget.min_completion_tokens > self.worker.max_completion_tokens:
            raise ValueError("minimum completion exceeds per-call maximum")
        if self.budget.study_tokens < self.budget.episode_tokens:
            raise ValueError("study budget smaller than one episode")
        # v3.2 returns to full wire bytes: the v3.1 live audit measured 0.81 provider
        # tokens per wire byte on these requests, above the 0.75 coefficient.
        expected = ("wire_utf8_three_quarters_plus_512" if self.protocol == "board_rules_v3.1.0"
                    else "wire_utf8_bytes_plus_512")
        if self.budget.prompt_reservation != expected:
            raise ValueError("prompt reservation does not match the frozen protocol")
        return self


class BoardSplit(FrozenContract):
    seed: int
    source: str
    evolution: list[str] = Field(min_length=1)
    validation: list[str] = Field(min_length=1)
    final: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def disjoint(self) -> "BoardSplit":
        all_ids = self.evolution + self.validation + self.final
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("partitions overlap or contain duplicates")
        families = [{i.rsplit("_", 1)[0] for i in ids}
                    for ids in (self.evolution, self.validation, self.final)]
        if any(a & b for i, a in enumerate(families) for b in families[i + 1:]):
            raise ValueError("test instances of the same ARC task cross partitions")
        return self


class PublicBoardProblem(FrozenContract):
    problem_id: str
    examples: list[dict[str, Any]]
    input: list[list[int]]


class BoardProposal(FrozenContract):
    record_id: str
    slot: int
    cycle: int
    round: int
    grid: list[list[int]] | None
    rationale: str | None = None
    confidence: str | None = None
    evidence_status: EvidenceStatus
    read_record_ids: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class BoardTrialBudget(FrozenContract):
    blind_prompt_reserve_per_call: int
    board_prompt_reserve_per_call: int
    board_rounds: int
    completion_cap: int
    required_tokens: int


class BoardExecutionMetrics(FrozenContract):
    trials_started: int
    trials_completed: int
    board_rounds_planned: int
    board_rounds_executed: int
    board_rounds_skipped_by_rule: int
    board_rounds_omitted_for_budget: int
    truncated_calls: int
    finish_reason_unknown_calls: int
    reduced_completion_cap_calls: int
    prompt_tokens: int
    completion_tokens: int
    remaining_tokens: int
    trial_reservation: int


class BoardUnitResult(FrozenContract):
    problem_id: str
    seed: int
    rules: dict[str, str]
    mode: Literal["board", "independent", "no_peer"]
    allowance: int
    tokens: int
    calls: int
    invalid_calls: int
    output: list[list[int]] | None
    records: list[BoardProposal]
    vote_record_ids: list[str]
    stop_reason: Literal["budget_reservation", "no_affordable_initial_wave", "insufficient_next_trial"]
    execution: BoardExecutionMetrics | None = None
    retry_count: Literal[0] = 0

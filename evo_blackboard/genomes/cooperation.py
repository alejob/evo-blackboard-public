"""Typed contracts for the isolated cooperation_v1.0.0 study."""
from __future__ import annotations

from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evo_blackboard.genomes.contracts import WorkerBackendConfig
from evo_blackboard.genomes.checkpoint import CheckpointConfig


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Institution(StrictModel):
    """Only mechanical social rules are heritable; no model or prompt genes."""

    workers: int = Field(default=5, ge=1, le=8)
    edges: list[tuple[int, int]]
    order: list[int]
    schedule: Literal["synchronous", "sequential"] = "synchronous"
    peer_start_round: int = Field(default=1, ge=1, le=3)
    history_per_worker: Literal[1, 2, 4] = 2
    peer_gate: Literal["all", "valid", "public_pass"] = "all"
    aggregation: Literal["plurality", "public_score_plurality"] = "public_score_plurality"
    read_notes: bool = True
    write_notes: bool = True

    @model_validator(mode="after")
    def valid_network(self) -> "Institution":
        if sorted(self.order) != list(range(self.workers)):
            raise ValueError("schedule must activate every worker exactly once")
        if len(set(self.edges)) != len(self.edges):
            raise ValueError("duplicate visibility edge")
        if any(a == b or not (0 <= a < self.workers and 0 <= b < self.workers)
               for a, b in self.edges):
            raise ValueError("invalid visibility edge")
        # An explicit mechanical aggregator can read every worker's output.
        # Disconnected workers are viable independent-search phenotypes.
        return self


class SearchConfig(StrictModel):
    population: int = Field(default=6, ge=3)
    survivors: int = Field(default=2, ge=1)
    generations: int = Field(default=4, ge=1)
    tasks_per_generation: int = Field(default=4, ge=1)
    replicates: int = Field(default=3, ge=1)

    @model_validator(mode="after")
    def bounds(self) -> "SearchConfig":
        if self.survivors >= self.population:
            raise ValueError("survivors must be smaller than population")
        return self


class DatasetConfig(StrictModel):
    seed: int = Field(strict=True, ge=0, le=2_000_000_000)
    calibration_count: int = Field(default=12, ge=2, le=100)
    evolution_count: int = Field(default=40, ge=2, le=100)
    validation_count: int = Field(default=8, ge=2, le=100)
    final_count: int = Field(default=24, ge=2, le=100)
    calibration_attempts: int = Field(default=4, ge=2)
    graph_node_counts: list[int] = Field(default_factory=lambda: [8, 12, 16, 20])
    graph_transfer_nodes: int = Field(default=28, ge=3, le=100)
    graph_edge_probability: float = Field(default=0.28, gt=0, le=1)
    arc_data_root: str = "data/arc_agi_1"
    # No public evaluation tasks enter this condition, including previously
    # calibrated TASK-066/067 tasks. Exclusions apply before partitioning.
    arc_excluded_task_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def unique_levels(self) -> "DatasetConfig":
        if not self.graph_node_counts or self.graph_node_counts != sorted(set(self.graph_node_counts)):
            raise ValueError("graph_node_counts must be nonempty, increasing and unique")
        if any(n < 3 or n > 100 for n in self.graph_node_counts):
            raise ValueError("graph difficulty must lie in 3..100 nodes")
        if self.graph_transfer_nodes <= max(self.graph_node_counts):
            raise ValueError("transfer graphs must exceed every calibration size")
        return self


class CooperationConfig(StrictModel):
    protocol: Literal["cooperation_v1.0.0", "cooperation_v1.1.0", "cooperation_v1.2.0"] = "cooperation_v1.0.0"
    condition_id: str = Field(pattern=r"^[a-z0-9_]+$")
    family: Literal["graph_coloring", "arc_agi_1"]
    seed: int = Field(strict=True, ge=0)
    output_dir: str
    worker: WorkerBackendConfig
    dataset: DatasetConfig
    search: SearchConfig = Field(default_factory=SearchConfig)
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)
    workers: int = Field(default=5, ge=2, le=8)
    token_budget: int = Field(default=131072, ge=1024)
    min_completion_tokens: int = Field(default=256, ge=1)
    bootstrap_samples: int = Field(default=2000, ge=100)
    parse_error_limit: float = Field(default=0.10, ge=0, lt=1)
    window_low: float = Field(default=0.05, gt=0, lt=1)
    window_high: float = Field(default=0.80, gt=0, lt=1)
    consumption_tolerance: float = Field(default=0.10, ge=0, lt=1)

    @model_validator(mode="after")
    def frozen_condition(self) -> "CooperationConfig":
        if self.protocol != "cooperation_v1.0.0" and self.family != "graph_coloring":
            raise ValueError(f"{self.protocol} is a separate graph-only condition")
        w = self.worker
        endpoint = urlsplit(w.endpoint or "")
        if endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
            raise ValueError("endpoints must not contain credentials, queries or fragments")
        if w.backend == "api":
            if w.endpoint != "https://openrouter.ai/api/v1/chat/completions":
                raise ValueError("API experiments require the exact HTTPS OpenRouter endpoint")
            if w.api_key_env != "OPENROUTER_API_KEY":
                raise ValueError("API experiments require OPENROUTER_API_KEY")
        elif not w.endpoint or w.api_key_env is not None:
            raise ValueError("Ollama requires an explicit endpoint and no API credential")
        if w.num_predict is None or w.num_predict < self.min_completion_tokens:
            raise ValueError("num_predict must cover min_completion_tokens")
        if w.structured_output_policy != "none":
            raise ValueError("this protocol supplies its own versioned schema policy")
        if w.max_call_attempts != 1:
            raise ValueError("unaccounted experiment-level retries are prohibited")
        if self.window_low >= self.window_high:
            raise ValueError("invalid calibration window")
        if self.search.tasks_per_generation > self.dataset.evolution_count:
            raise ValueError("generation sample exceeds evolution partition")
        return self


class PublicProblem(StrictModel):
    """The episode/worker boundary cannot carry sealed ARC test outputs."""

    problem_id: str
    family: Literal["graph_coloring", "arc_agi_1"]
    payload: dict[str, Any]

    @model_validator(mode="after")
    def public_keys(self) -> "PublicProblem":
        expected = ({"nodes", "edges", "color_count"} if self.family == "graph_coloring"
                    else {"train", "test_inputs"})
        if set(self.payload) != expected:
            raise ValueError("public problem contains unexpected or sealed fields")
        if self.family == "arc_agi_1":
            from evo_blackboard.benchmarks.arc_agi import _assert_grid

            if not self.payload["train"] or not self.payload["test_inputs"]:
                raise ValueError("ARC needs demonstrations and test inputs")
            for pair in self.payload["train"]:
                if set(pair) != {"input", "output"}:
                    raise ValueError("unexpected demonstration fields")
                _assert_grid(pair["input"], "demonstration input")
                _assert_grid(pair["output"], "demonstration output")
            for grid in self.payload["test_inputs"]:
                _assert_grid(grid, "test input")
        return self


class SealedProblem(StrictModel):
    public: PublicProblem
    answers: list[list[list[int]]] | None = None
    source_fingerprint: str
    partition: Literal["calibration", "evolution", "validation", "final", "transfer"]


class PublicEvaluation(StrictModel):
    valid: bool
    output: Any = None
    score: float | None = None
    public_pass: bool = False
    errors: list[str] = Field(default_factory=list)
    feedback: dict[str, Any] = Field(default_factory=dict)


class EpisodeResult(StrictModel):
    problem_id: str
    output: Any
    selected_record_id: str | None
    prompt_tokens: int
    completion_tokens: int
    token_budget: int
    calls: int
    invalid_calls: int
    exhausted: bool
    metrics: dict[str, Any]
    trace_path: str

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

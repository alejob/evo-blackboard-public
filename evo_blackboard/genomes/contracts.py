from __future__ import annotations

import math
import re
from enum import Enum
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class EvidenceStatus(str, Enum):
    DRAFT = "DRAFT"
    PLAUSIBLE = "PLAUSIBLE"
    FORMAT_VALID = "FORMAT_VALID"
    # Historical traces used VALIDATED for syntax-only success. Keep the value
    # readable, but all new runtime transitions use FORMAT_VALID.
    VALIDATED = "VALIDATED"
    VERIFIED_CERTIFIED = "VERIFIED_CERTIFIED"
    REJECTED = "REJECTED"
    INCOMPLETE = "INCOMPLETE"


SOURCE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
PROMPT_CONTENT_HASH_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")


class ProblemSpecification(BaseModel):
    problem_id: str
    family: str
    description: str
    raw_input: dict[str, Any]
    validation_schema: dict[str, Any] = Field(default_factory=dict)
    # Optional only so historical traces from before task-prompt versioning
    # remain readable. Current benchmark specs set the version, and execution
    # records both the version and the frozen template hash.
    task_prompt_version: str | None = Field(default=None, min_length=1)
    task_prompt_content_hash: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    token_budget: int = Field(gt=0)
    max_steps: int = Field(gt=0)


class ArchitectureProfile(BaseModel):
    worker_model_name: str
    temperature: float = 0.0
    top_p: float = 1.0
    concurrency_limit: int = Field(default=1, ge=1)


CompletionMode = Literal["fake", "live_ollama", "live_api"]
StructuredOutputPolicy = Literal[
    "none",
    "graph_coloring_v9a_full_colors_v1",
    "graph_coloring_v9b_conditional_moves_v1",
    "graph_coloring_v10a_global_best_moves_v1",
    "graph_coloring_v10b_parent_aware_moves_v1",
    "graph_coloring_v10c_hybrid_escalation_v1",
    "graph_coloring_v10d_sequential_repair_v1",
    "graph_coloring_v10e_sequential_single_action_v1",
    "graph_coloring_v10f_causal_frontier_merge_v1",
    "graph_coloring_v10g_minimal_hybrid_v1",
    "graph_coloring_v11a_static_agent_action_v1",
    "graph_coloring_v11b_agent_parent_action_v1",
    "graph_coloring_v11c_branching_action_v1",
    "graph_coloring_v11d_minimal_action_v1",
]

# Enumerated by the provider itself: an invalid value is refused with
#   reasoning.effort: Invalid option: expected one of
#   "max"|"xhigh"|"high"|"medium"|"low"|"minimal"|"none"
# Effort materially changes the worker -- it moves billed reasoning tokens and
# measured accuracy -- so it belongs to the frozen condition rather than to
# tuning. ARC Prize publishes per-effort scores under exactly these labels.
ReasoningEffort = Literal[
    "minimal", "low", "medium", "high", "xhigh", "max", "none"
]


class WorkerBackendConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: Literal["ollama", "api"] = "ollama"
    model_tag: str = Field(min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    concurrency_limit: int = Field(default=1, ge=1)
    endpoint: str | None = None
    timeout: int = Field(default=30, ge=1)
    num_predict: int | None = Field(default=None, ge=1)
    num_ctx: int | None = Field(default=None, ge=1)
    max_call_attempts: int = Field(default=1, ge=1, le=10)
    retry_backoff_seconds: float = Field(default=1.0, ge=0.0, le=60.0)
    structured_output_policy: StructuredOutputPolicy = "none"
    api_key_env: str | None = None
    reasoning_effort: ReasoningEffort | None = None
    seed: int = Field(strict=True)

    @model_validator(mode="after")
    def validate_provider_fields(self) -> "WorkerBackendConfig":
        if not self.model_tag.strip():
            raise ValueError("model_tag must not be blank")
        if self.endpoint is not None:
            parsed = urlsplit(self.endpoint)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                raise ValueError("endpoint must be an absolute HTTP(S) URL")
        if self.api_key_env is not None and not self.api_key_env.strip():
            raise ValueError("api_key_env must not be blank")
        if not math.isfinite(self.temperature) or not math.isfinite(self.top_p):
            raise ValueError("decoding parameters must be finite")
        if self.backend != "ollama" and self.num_ctx is not None:
            raise ValueError("num_ctx is supported only for Ollama workers")
        if self.backend != "api" and self.reasoning_effort is not None:
            raise ValueError("reasoning_effort is supported only for API workers")
        if (
            self.backend not in {"ollama", "api"}
            and self.structured_output_policy != "none"
        ):
            raise ValueError(
                "structured_output_policy is supported only for Ollama and "
                "OpenRouter API workers"
            )
        return self


class WorkerManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: Literal["ollama", "api"] = "ollama"
    model_tag: str = Field(min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    concurrency_limit: int = Field(default=1, ge=1)
    prompt_version: str = Field(min_length=1)
    prompt_content_hash: str | None = None
    parser_version: str = Field(min_length=1)
    verifier_version: str = Field(min_length=1)
    seed: int = Field(strict=True)
    run_id: str | None = None
    endpoint: str | None = None
    timeout: int | None = None
    num_predict: int | None = Field(default=None, ge=1)
    num_ctx: int | None = Field(default=None, ge=1)
    max_call_attempts: int = Field(default=1, ge=1, le=10)
    retry_backoff_seconds: float = Field(default=1.0, ge=0.0, le=60.0)
    structured_output_policy: StructuredOutputPolicy = "none"
    api_key_env: str | None = None
    reasoning_effort: ReasoningEffort | None = None

    @field_validator("prompt_content_hash")
    @classmethod
    def validate_prompt_content_hash(cls, value: str | None) -> str | None:
        if value is not None and not PROMPT_CONTENT_HASH_PATTERN.fullmatch(value):
            raise ValueError("prompt_content_hash must use sha256:<64 lowercase hex characters>")
        return value

    @model_validator(mode="after")
    def validate_manifest_fields(self) -> "WorkerManifest":
        if self.endpoint is not None:
            parsed = urlsplit(self.endpoint)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                raise ValueError("endpoint must be an absolute HTTP(S) URL")
        if not math.isfinite(self.temperature) or not math.isfinite(self.top_p):
            raise ValueError("decoding parameters must be finite")
        if self.backend != "ollama" and self.num_ctx is not None:
            raise ValueError("num_ctx is supported only for Ollama workers")
        if self.backend != "api" and self.reasoning_effort is not None:
            raise ValueError("reasoning_effort is supported only for API workers")
        if (
            self.backend not in {"ollama", "api"}
            and self.structured_output_policy != "none"
        ):
            raise ValueError(
                "structured_output_policy is supported only for Ollama and "
                "OpenRouter API workers"
            )
        return self


class ProviderRuntimeMetadata(BaseModel):
    provider_mode: CompletionMode
    backend: Literal["fake", "ollama", "api"]
    provider_name: str
    model_tag: str
    endpoint: str | None = None
    timeout: int | None = None
    api_key_env: str | None = None
    credential_source: str | None = None
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int
    num_predict: int | None = None
    num_ctx: int | None = Field(default=None, ge=1)
    reasoning_effort: ReasoningEffort | None = None
    retry_policy_version: str = "bounded_worker_call_retry_v1"
    max_call_attempts: int = Field(default=1, ge=1, le=10)
    retry_backoff_seconds: float = Field(default=1.0, ge=0.0, le=60.0)
    structured_output_policy: StructuredOutputPolicy = "none"
    prompt_version: str
    prompt_content_hash: str | None = None
    parser_version: str
    verifier_version: str
    token_budget: int | None = None
    availability_checked: bool = False
    availability_status: Literal["not_checked", "available"] = "not_checked"


class ConcurrencyRuntimeMetadata(BaseModel):
    """Auditable concurrency controls used for one problem execution."""

    same_round_worker_limit: int = Field(default=1, ge=1)
    effective_same_round_worker_limit: int = Field(default=1, ge=1)
    global_request_limit: int = Field(default=1, ge=1)
    global_peak_in_flight: int = Field(default=0, ge=0)
    global_peak_snapshot_scope: Literal[
        "shared_experiment_limiter_at_trace_completion"
    ] = "shared_experiment_limiter_at_trace_completion"
    concurrency_scope: Literal["experiment_outbound_model_calls"] = (
        "experiment_outbound_model_calls"
    )

    @model_validator(mode="after")
    def validate_peak_within_limit(self) -> "ConcurrencyRuntimeMetadata":
        if self.effective_same_round_worker_limit > self.same_round_worker_limit:
            raise ValueError("effective worker concurrency cannot exceed its configured limit")
        if self.effective_same_round_worker_limit > self.global_request_limit:
            raise ValueError("effective worker concurrency cannot exceed the global limit")
        if self.global_peak_in_flight > self.global_request_limit:
            raise ValueError("observed request concurrency cannot exceed its limit")
        return self


class RunStatusSnapshot(BaseModel):
    current_phase: str
    completed_problem_count: int = Field(default=0, ge=0)
    total_problem_count: int = Field(default=0, ge=0)
    generation: int | None = None
    round_index: int | None = None
    provider_mode: CompletionMode
    elapsed_ms: float = Field(default=0.0, ge=0.0)
    last_completed_trace_path: str | None = None
    output_dir: str
    summary_path: str | None = None
    dashboard_path: str | None = None
    completion_status: Literal["initializing", "running", "completed", "failed"] = "running"


class GraphColoringGeneratorConfig(BaseModel):
    """Versioned controls for deterministic graph-coloring generation."""

    model_config = ConfigDict(extra="forbid")

    version: str = Field(default="smoke_v1", min_length=1)
    min_nodes: int = Field(default=4, ge=1)
    max_nodes: int = Field(default=7, ge=1)
    color_count: int = Field(default=3, ge=1)
    cross_color_edge_probability: float = Field(default=0.28, ge=0.0, le=1.0)
    ensure_chromatic_clique: bool = False
    problem_token_budget: int = Field(default=512, ge=1)
    problem_max_steps: int = Field(default=3, ge=1)

    @model_validator(mode="after")
    def validate_generation_profile(self) -> "GraphColoringGeneratorConfig":
        if not self.version.strip():
            raise ValueError("graph-coloring generator version must not be blank")
        if self.min_nodes > self.max_nodes:
            raise ValueError("graph-coloring min_nodes cannot exceed max_nodes")
        if self.ensure_chromatic_clique and self.min_nodes < self.color_count:
            raise ValueError(
                "ensure_chromatic_clique requires min_nodes >= color_count"
            )
        return self


class BenchmarkSplitConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    family: Literal["graph_coloring", "gpqa", "open_ended"]
    split_seed: int = Field(strict=True)
    evolution_count: int = Field(default=5, ge=1)
    held_out_count: int = Field(default=5, ge=1)
    graph_generator: GraphColoringGeneratorConfig | None = None

    @model_validator(mode="after")
    def validate_family_specific_generator(self) -> "BenchmarkSplitConfig":
        if self.graph_generator is not None and self.family != "graph_coloring":
            raise ValueError("graph_generator is only valid for graph_coloring benchmarks")
        return self


class TwoAgentGraphColoringBenchmarkConfig(BaseModel):
    """One sealed partition for a fixed, non-evolutionary diagnostic."""

    model_config = ConfigDict(extra="forbid")

    family: Literal["graph_coloring"] = "graph_coloring"
    split_seed: int = Field(strict=True)
    problem_count: int = Field(default=1, ge=1)
    partition: Literal["held_out"] = "held_out"
    graph_generator: GraphColoringGeneratorConfig


class QualityEfficiencyObjectiveConfig(BaseModel):
    """Versioned two-stage objective for capability before efficiency."""

    model_config = ConfigDict(extra="forbid")

    version: Literal["quality_then_efficiency_v1"] = "quality_then_efficiency_v1"
    capability_exact_success_threshold: float = Field(gt=0.0, le=1.0)
    capability_minimum_semantic_score: float = Field(ge=0.0, le=1.0)
    capability_lower_tail_semantic_score: float = Field(ge=0.0, le=1.0)
    capability_mean_semantic_score: float = Field(ge=0.0, le=1.0)
    capability_confirmation_generations: int = Field(ge=1)
    capability_confirmation_mode: Literal[
        "same_evolution_suite_stability_v1"
    ] = "same_evolution_suite_stability_v1"
    exact_success_retention_tolerance: float = Field(default=0.0, ge=0.0, lt=1.0)
    semantic_quality_resolution: float = Field(default=0.01, gt=0.0, le=1.0)
    semantic_quality_retention_tolerance: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )
    lower_tail_fraction: float = Field(default=0.25, gt=0.0, le=1.0)
    max_parse_failure_rate: float = Field(default=0.5, ge=0.0, le=1.0)
    max_false_positive_rate: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_quality_gate(self) -> "QualityEfficiencyObjectiveConfig":
        if self.max_false_positive_rate != 0.0:
            raise ValueError(
                "quality_then_efficiency_v1 requires max_false_positive_rate=0"
            )
        if self.exact_success_retention_tolerance != 0.0:
            raise ValueError(
                "quality_then_efficiency_v1 requires exact success retention "
                "without tolerance"
            )
        if not (
            self.capability_minimum_semantic_score
            <= self.capability_lower_tail_semantic_score
            <= self.capability_mean_semantic_score
        ):
            raise ValueError(
                "capability semantic thresholds must satisfy minimum <= lower-tail <= mean"
            )
        return self


class QualityOnlyObjectiveConfig(BaseModel):
    """Graph-coloring objective selected only by conflict-free node fraction."""

    model_config = ConfigDict(extra="forbid")

    version: Literal["well_colored_nodes_only_v1"] = "well_colored_nodes_only_v1"
    metric: Literal[
        "global_conflict_free_node_fraction_best_attempt_v1"
    ] = "global_conflict_free_node_fraction_best_attempt_v1"


class GAConfig(BaseModel):
    model_config = ConfigDict(validate_assignment=True, extra="forbid")

    population_size: int = Field(default=5, ge=1)
    generations: int = Field(default=2, ge=0)
    max_generations: int | None = Field(default=None, ge=0)
    early_stopping_enabled: bool = False
    convergence_patience_generations: int = Field(default=3, ge=1)
    min_relative_fitness_improvement: float = Field(default=0.0, ge=0.0)
    min_genomic_diversity: float | None = Field(default=None, ge=0.0, le=1.0)
    selection_mode: Literal["scalar", "rank_survivor"] = "scalar"
    min_nodes: int = Field(default=1, ge=1)
    max_nodes: int = Field(default=6, ge=1)
    fixed_node_count: bool = False
    edge_probability: float = Field(default=0.35, ge=0.0, le=1.0)
    quality_efficiency_objective: QualityEfficiencyObjectiveConfig | None = None
    quality_only_objective: QualityOnlyObjectiveConfig | None = None
    seed: int = Field(strict=True)

    @model_validator(mode="after")
    def check_bounds(self) -> "GAConfig":
        if self.min_nodes > self.max_nodes:
            raise ValueError("min_nodes cannot exceed max_nodes")
        if self.max_generations is None:
            object.__setattr__(self, "max_generations", self.generations)
        else:
            object.__setattr__(self, "generations", self.max_generations)
        objective = self.quality_efficiency_objective
        quality_only_objective = self.quality_only_objective
        if objective is not None and quality_only_objective is not None:
            raise ValueError(
                "quality_efficiency_objective and quality_only_objective "
                "are mutually exclusive"
            )
        if objective is not None:
            if self.selection_mode != "rank_survivor":
                raise ValueError(
                    "quality_efficiency_objective requires selection_mode='rank_survivor'"
                )
            if self.early_stopping_enabled:
                raise ValueError(
                    "quality_efficiency_objective v1 requires a fixed generation count"
                )
            if self.population_size < 6:
                raise ValueError(
                    "quality_efficiency_objective v1 requires population_size >= 6 "
                    "to preserve three selector-owned archives"
                )
            if int(self.max_generations or 0) <= objective.capability_confirmation_generations:
                raise ValueError(
                    "max_generations must leave at least one generation after capability confirmation"
                )
        if quality_only_objective is not None:
            if self.selection_mode != "rank_survivor":
                raise ValueError(
                    "quality_only_objective requires selection_mode='rank_survivor'"
                )
            if self.early_stopping_enabled:
                raise ValueError(
                    "well_colored_nodes_only_v1 requires a fixed generation count"
                )
            if self.population_size < 2:
                raise ValueError(
                    "well_colored_nodes_only_v1 requires population_size >= 2"
                )
        return self


class GAStoppingDecision(BaseModel):
    stopping_reason: Literal[
        "max_generations",
        "max_generations_zero",
        "scalar_fitness_convergence",
        "rank_signal_convergence",
        "not_stopped",
    ]
    generation_stopped: int = Field(ge=0)
    executed_generations: int = Field(ge=0)
    best_evolution_fitness: float | None = None
    best_rank_signal: list[str] = Field(default_factory=list)
    patience_generations: int = Field(ge=1)
    min_relative_fitness_improvement: float = Field(ge=0.0)
    genomic_diversity: float | None = Field(default=None, ge=0.0, le=1.0)
    early_stopping_enabled: bool = False
    held_out_not_consulted: bool = True


class ExecutionProtocolConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protocol: Literal[
        "synchronous_rounds",
        "sequential_chain_rounds",
        "causal_frontier_rounds",
    ] = "synchronous_rounds"
    max_rounds: int = Field(default=3, ge=1)
    max_tokens: int = Field(default=4096, ge=1)
    transitive_visibility: bool = False
    budget_prompt_estimator: Literal[
        "legacy_whitespace",
        "conservative_bytes_v1",
    ] = "legacy_whitespace"
    # None preserves the TASK_035 behavior by falling back to the worker's
    # experiment-wide concurrency limit. Set either numeric limit to 1 to
    # disable that layer of parallel dispatch.
    genome_concurrency_limit: int | None = Field(default=None, strict=True, ge=1)
    worker_concurrency_limit: int = Field(default=1, strict=True, ge=1)
    seed: int = Field(strict=True)


class BaselineBudgetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline_type: str = "solo_token_matched"
    token_budget: int = Field(ge=0)
    comparable: bool = True
    matching_strategy: Literal[
        "concrete_consumed_target",
        "equal_predeclared_ceiling",
    ] = "concrete_consumed_target"
    seed: int = Field(strict=True)


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_type: Literal[
        "graph_coloring_evolution",
        "gpqa_evolution",
        "graph_coloring_to_gpqa_transfer",
        "type2_resolution_smoke",
        "type2_resolution_experiment",
    ]
    benchmark: BenchmarkSplitConfig
    worker: WorkerBackendConfig
    ga: GAConfig
    execution: ExecutionProtocolConfig
    baseline: BaselineBudgetConfig | None = None
    output_dir: str = "runs"
    seed: int = Field(strict=True)

    @model_validator(mode="after")
    def validate_scientific_condition(self) -> "ExperimentConfig":
        section_seeds = {
            "benchmark.split_seed": self.benchmark.split_seed,
            "worker.seed": self.worker.seed,
            "ga.seed": self.ga.seed,
            "execution.seed": self.execution.seed,
        }
        if self.baseline is not None:
            section_seeds["baseline.seed"] = self.baseline.seed
        mismatched_seeds = {
            name: section_seed
            for name, section_seed in section_seeds.items()
            if section_seed != self.seed
        }
        if mismatched_seeds:
            raise ValueError(f"all scientific config seeds must match experiment seed: {mismatched_seeds}")

        expected_family = {
            "graph_coloring_evolution": "graph_coloring",
            "gpqa_evolution": "gpqa",
            "graph_coloring_to_gpqa_transfer": "graph_coloring",
            "type2_resolution_smoke": "open_ended",
            "type2_resolution_experiment": "open_ended",
        }[self.experiment_type]
        if self.benchmark.family != expected_family:
            raise ValueError(
                f"{self.experiment_type} requires benchmark family {expected_family!r}"
            )

        if (
            self.ga.quality_efficiency_objective is not None
            and self.experiment_type
            not in {"graph_coloring_evolution", "gpqa_evolution"}
        ):
            raise ValueError(
                "quality_efficiency_objective is implemented only for verified evolution runners"
            )
        if (
            self.ga.quality_only_objective is not None
            and self.experiment_type != "graph_coloring_evolution"
        ):
            raise ValueError(
                "quality_only_objective is implemented only for graph_coloring_evolution"
            )

        verified_experiments = {
            "graph_coloring_evolution",
            "gpqa_evolution",
            "graph_coloring_to_gpqa_transfer",
        }
        if self.experiment_type in verified_experiments:
            if self.baseline is None:
                raise ValueError("verified benchmark experiments require a compute-matched baseline")
            if self.baseline.comparable and self.baseline.token_budget != self.execution.max_tokens:
                raise ValueError("comparable baseline token_budget must equal execution.max_tokens")

        live_epoch_experiments = verified_experiments | {"type2_resolution_experiment"}
        if self.experiment_type in live_epoch_experiments:
            endpoint = self.worker.endpoint or (
                "https://openrouter.ai/api/v1/chat/completions"
                if self.worker.backend == "api"
                else "http://localhost:11434/api/generate"
            )
            parsed_endpoint = urlsplit(endpoint)
            endpoint_host = (parsed_endpoint.hostname or "").lower()
            if endpoint_host == "openai.com" or endpoint_host.endswith(
                ".openai.com"
            ):
                raise ValueError(
                    "direct OpenAI API experiment epochs are prohibited; use the OpenRouter endpoint or Ollama"
                )
            if self.worker.api_key_env == "OPENAI_API_KEY":
                raise ValueError(
                    "OPENAI_API_KEY is prohibited for experiment epochs; use OPENROUTER_API_KEY or Ollama"
                )
            if self.worker.backend == "api":
                if (
                    parsed_endpoint.scheme.lower() != "https"
                    or endpoint_host != "openrouter.ai"
                ):
                    raise ValueError(
                        "live API experiment epochs must use the HTTPS OpenRouter endpoint"
                    )
                if self.worker.api_key_env not in {None, "OPENROUTER_API_KEY"}:
                    raise ValueError(
                        "live API experiment epochs must use OPENROUTER_API_KEY"
                    )
        return self


class AgentConnectivityConfig(BaseModel):
    """Declarative directed connectivity for fixed-worker audit conditions."""

    model_config = ConfigDict(extra="forbid")

    topology: Literal[
        "chain",
        "cycle",
        "fully_connected",
        "custom",
    ] = "fully_connected"
    initiator_node_id: str = Field(default="worker_001", min_length=1)
    edges: list[tuple[str, str]] = Field(default_factory=list)

    @field_validator("edges")
    @classmethod
    def validate_directed_edges(
        cls,
        edges: list[tuple[str, str]],
    ) -> list[tuple[str, str]]:
        if len(edges) != len(set(edges)):
            raise ValueError("connectivity edges must be unique")
        self_edges = [edge for edge in edges if edge[0] == edge[1]]
        if self_edges:
            raise ValueError(
                f"connectivity self-edges are forbidden: {self_edges}"
            )
        return edges


class TwoAgentGraphColoringConfig(BaseModel):
    """Typed condition for a fixed two-worker graph-coloring audit run."""

    model_config = ConfigDict(extra="forbid")

    experiment_type: Literal["graph_coloring_two_agent_audit"]
    benchmark: TwoAgentGraphColoringBenchmarkConfig
    worker: WorkerBackendConfig
    execution: ExecutionProtocolConfig
    baseline: BaselineBudgetConfig
    input_prompt_file: str = Field(min_length=1)
    worker_count: int = Field(default=2, ge=2, le=10)
    connectivity: "AgentConnectivityConfig" = Field(
        default_factory=lambda: AgentConnectivityConfig()
    )
    continue_after_verified: bool = False
    context_policy: Literal[
        "full_history_v1",
        "latest_other_proposal_with_checker_v1",
        "latest_other_proposal_with_checker_noop_retry_v1",
        "latest_other_proposal_with_checker_python_delta_retry_v1",
        "latest_other_valid_proposal_python_delta_nonworsening_retry_v1",
        "latest_other_valid_proposal_v9a_typed_nonworsening_retry_v1",
        "latest_other_valid_proposal_v9b_moves_nonworsening_retry_v1",
        "global_best_valid_proposal_v10a_novel_moves_v1",
        "global_best_valid_proposal_v10b_parent_schema_v1",
        "global_best_valid_proposal_v10c_hybrid_escalation_v1",
        "sequential_active_proposal_v10d_repair_v1",
        "sequential_active_proposal_v10e_single_action_v1",
        "causal_frontier_multiparent_v10f_v1",
        "causal_frontier_minimal_hybrid_v10g_v1",
        "causal_frontier_agent_organized_v11a_static_schema_v1",
        "causal_frontier_agent_organized_v11b_parent_choice_v1",
        "causal_frontier_agent_organized_v11c_branching_v1",
        "causal_frontier_agent_organized_v11d_minimal_v1",
    ] = "full_history_v1"
    no_change_retry_limit: int = Field(default=0, ge=0, le=10)
    same_parent_stall_exhaustion_limit: int = Field(default=0, ge=0, le=10)
    terminate_on_stalled_parents: bool = True
    restart_equal_conflict_min_hamming_distance: int = Field(
        default=0,
        ge=0,
        le=1000,
    )
    temporary_regression_conflict_limit: int = Field(default=0, ge=0, le=1000)
    output_dir: str = "runs/graph_coloring_two_agent_audit"
    seed: int = Field(strict=True)

    @model_validator(mode="after")
    def validate_condition(self) -> "TwoAgentGraphColoringConfig":
        section_seeds = {
            "benchmark.split_seed": self.benchmark.split_seed,
            "worker.seed": self.worker.seed,
            "execution.seed": self.execution.seed,
            "baseline.seed": self.baseline.seed,
        }
        mismatches = {
            name: value
            for name, value in section_seeds.items()
            if value != self.seed
        }
        if mismatches:
            raise ValueError(
                "all scientific config seeds must match experiment seed: "
                f"{mismatches}"
            )
        if not self.input_prompt_file.strip():
            raise ValueError("input_prompt_file must not be blank")
        noop_policy = self.context_policy in {
            "latest_other_proposal_with_checker_noop_retry_v1",
            "latest_other_proposal_with_checker_python_delta_retry_v1",
            "latest_other_valid_proposal_python_delta_nonworsening_retry_v1",
            "latest_other_valid_proposal_v9a_typed_nonworsening_retry_v1",
            "latest_other_valid_proposal_v9b_moves_nonworsening_retry_v1",
            "global_best_valid_proposal_v10a_novel_moves_v1",
            "global_best_valid_proposal_v10b_parent_schema_v1",
            "global_best_valid_proposal_v10c_hybrid_escalation_v1",
            "sequential_active_proposal_v10d_repair_v1",
            "sequential_active_proposal_v10e_single_action_v1",
            "causal_frontier_multiparent_v10f_v1",
            "causal_frontier_minimal_hybrid_v10g_v1",
        }
        bounded_stall_policy = self.context_policy in {
            "latest_other_valid_proposal_v9a_typed_nonworsening_retry_v1",
            "latest_other_valid_proposal_v9b_moves_nonworsening_retry_v1",
            "global_best_valid_proposal_v10a_novel_moves_v1",
            "global_best_valid_proposal_v10b_parent_schema_v1",
            "global_best_valid_proposal_v10c_hybrid_escalation_v1",
            "sequential_active_proposal_v10d_repair_v1",
            "sequential_active_proposal_v10e_single_action_v1",
            "causal_frontier_multiparent_v10f_v1",
            "causal_frontier_minimal_hybrid_v10g_v1",
        }
        v10c_policy = (
            self.context_policy
            == "global_best_valid_proposal_v10c_hybrid_escalation_v1"
        )
        v10d_policy = (
            self.context_policy
            == "sequential_active_proposal_v10d_repair_v1"
        )
        v10e_policy = (
            self.context_policy
            == "sequential_active_proposal_v10e_single_action_v1"
        )
        v10f_policy = (
            self.context_policy == "causal_frontier_multiparent_v10f_v1"
        )
        v10g_policy = (
            self.context_policy
            == "causal_frontier_minimal_hybrid_v10g_v1"
        )
        v11a_policy = (
            self.context_policy
            == "causal_frontier_agent_organized_v11a_static_schema_v1"
        )
        v11b_policy = (
            self.context_policy
            == "causal_frontier_agent_organized_v11b_parent_choice_v1"
        )
        v11c_policy = (
            self.context_policy
            == "causal_frontier_agent_organized_v11c_branching_v1"
        )
        v11d_policy = (
            self.context_policy
            == "causal_frontier_agent_organized_v11d_minimal_v1"
        )
        v11_policy = v11a_policy or v11b_policy or v11c_policy or v11d_policy
        v10_hybrid_policy = v10c_policy or v10d_policy
        sequential_policy = v10d_policy or v10e_policy
        sequential_protocol = (
            self.execution.protocol == "sequential_chain_rounds"
        )
        if sequential_protocol != sequential_policy:
            raise ValueError(
                "sequential_chain_rounds and a V10D/V10E context policy "
                "must be configured together"
            )
        frontier_protocol = self.execution.protocol == "causal_frontier_rounds"
        if frontier_protocol != (v10f_policy or v10g_policy or v11_policy):
            raise ValueError(
                "causal_frontier_rounds and a V10F/V10G/V11 context policy "
                "must be configured together"
            )
        if sequential_policy and (
            self.execution.worker_concurrency_limit != 1
            or self.worker.concurrency_limit != 1
        ):
            raise ValueError(
                "V10D/V10E require execution and worker concurrency limits "
                "of 1"
            )
        if sequential_policy and self.terminate_on_stalled_parents:
            raise ValueError(
                "V10D/V10E require terminate_on_stalled_parents=false so "
                "one worker cannot terminate the sequential chain"
            )
        if (v10f_policy or v10g_policy or v11_policy) and (
            self.worker.concurrency_limit != self.worker_count
            or self.execution.worker_concurrency_limit != self.worker_count
            or self.execution.genome_concurrency_limit != self.worker_count
        ):
            raise ValueError(
                "V10F/V10G/V11 require worker, execution, and genome concurrency "
                "limits equal to worker_count so one frontier can execute "
                "simultaneously"
            )
        if (
            v10f_policy or v10g_policy or v11_policy
        ) and not self.execution.transitive_visibility:
            raise ValueError(
                "V10F/V10G/V11 require transitive_visibility=true so an audited "
                "pass-through packet remains readable along a directed path"
            )
        if (
            v10f_policy or v10g_policy or v11_policy
        ) and self.terminate_on_stalled_parents:
            raise ValueError(
                "V10F/V10G/V11 require terminate_on_stalled_parents=false so a "
                "rejected proposal can advance as a pass-through packet"
            )
        if noop_policy and self.no_change_retry_limit < 1:
            raise ValueError(
                "no-op rejection policy requires no_change_retry_limit >= 1"
            )
        if not noop_policy and self.no_change_retry_limit != 0:
            raise ValueError(
                "no_change_retry_limit is only valid for a no-op rejection policy"
            )
        if bounded_stall_policy and self.same_parent_stall_exhaustion_limit < 1:
            raise ValueError(
                "bounded-stall policies require "
                "same_parent_stall_exhaustion_limit >= 1"
            )
        if (
            not bounded_stall_policy
            and self.same_parent_stall_exhaustion_limit != 0
        ):
            raise ValueError(
                "same_parent_stall_exhaustion_limit is only valid for "
                "bounded-stall policies"
            )
        if v10_hybrid_policy or v10e_policy or v10f_policy or v10g_policy:
            if self.same_parent_stall_exhaustion_limit != 4:
                raise ValueError(
                    "V10C/V10D/V10E/V10F/V10G require exactly four exhausted stages "
                    "before same-parent suppression"
                )
            if (
                (v10_hybrid_policy or v10f_policy or v10g_policy)
                and self.restart_equal_conflict_min_hamming_distance < 1
            ):
                raise ValueError(
                    "V10C/V10D/V10F/V10G require a positive equal-conflict restart "
                    "Hamming distance"
                )
            if (
                v10e_policy
                and self.restart_equal_conflict_min_hamming_distance != 0
            ):
                raise ValueError(
                    "V10E single-action search does not use full-restart "
                    "Hamming distance"
                )
        elif self.restart_equal_conflict_min_hamming_distance != 0:
            raise ValueError(
                "restart_equal_conflict_min_hamming_distance is only valid "
                "for V10C/V10D/V10F/V10G"
            )
        if (v11a_policy or v11b_policy) and self.temporary_regression_conflict_limit:
            raise ValueError(
                "V11A/V11B preserve monotonic acceptance and require "
                "temporary_regression_conflict_limit=0"
            )
        if (v11c_policy or v11d_policy) and self.temporary_regression_conflict_limit < 1:
            raise ValueError(
                "V11C/V11D require temporary_regression_conflict_limit >= 1"
            )
        if not (v11c_policy or v11d_policy) and self.temporary_regression_conflict_limit:
            raise ValueError(
                "temporary_regression_conflict_limit is only valid for V11C/V11D"
            )
        expected_structured_policy = (
            "graph_coloring_v9a_full_colors_v1"
            if (
                self.context_policy
                == "latest_other_valid_proposal_v9a_typed_nonworsening_retry_v1"
            )
            else "graph_coloring_v9b_conditional_moves_v1"
            if (
                self.context_policy
                == "latest_other_valid_proposal_v9b_moves_nonworsening_retry_v1"
            )
            else "graph_coloring_v10a_global_best_moves_v1"
            if (
                self.context_policy
                == "global_best_valid_proposal_v10a_novel_moves_v1"
            )
            else "graph_coloring_v10b_parent_aware_moves_v1"
            if (
                self.context_policy
                == "global_best_valid_proposal_v10b_parent_schema_v1"
            )
            else "graph_coloring_v10c_hybrid_escalation_v1"
            if v10c_policy
            else "graph_coloring_v10d_sequential_repair_v1"
            if v10d_policy
            else "graph_coloring_v10e_sequential_single_action_v1"
            if v10e_policy
            else "graph_coloring_v10f_causal_frontier_merge_v1"
            if v10f_policy
            else "graph_coloring_v10g_minimal_hybrid_v1"
            if v10g_policy
            else "graph_coloring_v11a_static_agent_action_v1"
            if v11a_policy
            else "graph_coloring_v11b_agent_parent_action_v1"
            if v11b_policy
            else "graph_coloring_v11c_branching_action_v1"
            if v11c_policy
            else "graph_coloring_v11d_minimal_action_v1"
            if v11d_policy
            else "none"
        )
        if self.worker.structured_output_policy != expected_structured_policy:
            raise ValueError(
                "worker structured_output_policy must match context_policy: "
                f"expected {expected_structured_policy!r}"
            )
        if self.baseline.token_budget != self.execution.max_tokens:
            raise ValueError(
                "two-agent and solo predeclared token ceilings must match"
            )
        generator = self.benchmark.graph_generator
        if generator.problem_token_budget != self.execution.max_tokens:
            raise ValueError(
                "graph problem_token_budget must equal execution.max_tokens"
            )
        if generator.problem_max_steps != self.execution.max_rounds:
            raise ValueError(
                "graph problem_max_steps must equal execution.max_rounds"
            )

        node_ids = {f"worker_{index + 1:03d}" for index in range(self.worker_count)}
        if self.connectivity.initiator_node_id not in node_ids:
            raise ValueError(
                "connectivity initiator_node_id must name a configured worker"
            )
        if self.connectivity.topology == "custom":
            if not self.connectivity.edges:
                raise ValueError("custom connectivity requires at least one edge")
            invalid_edges = [
                edge
                for edge in self.connectivity.edges
                if edge[0] not in node_ids or edge[1] not in node_ids
            ]
            if invalid_edges:
                raise ValueError(
                    f"custom connectivity contains unknown workers: {invalid_edges}"
                )
        elif self.connectivity.edges:
            raise ValueError(
                "connectivity edges are allowed only when topology='custom'"
            )

        endpoint = self.worker.endpoint or (
            "https://openrouter.ai/api/v1/chat/completions"
            if self.worker.backend == "api"
            else "http://localhost:11434/api/generate"
        )
        parsed_endpoint = urlsplit(endpoint)
        endpoint_host = (parsed_endpoint.hostname or "").lower()
        if endpoint_host == "openai.com" or endpoint_host.endswith(".openai.com"):
            raise ValueError(
                "direct OpenAI API experiment runs are prohibited"
            )
        if self.worker.api_key_env == "OPENAI_API_KEY":
            raise ValueError(
                "OPENAI_API_KEY is prohibited; use OPENROUTER_API_KEY or Ollama"
            )
        if self.worker.backend == "api":
            if (
                parsed_endpoint.scheme.lower() != "https"
                or endpoint_host != "openrouter.ai"
            ):
                raise ValueError(
                    "live API experiments must use the HTTPS OpenRouter endpoint"
                )
            if self.worker.api_key_env not in {None, "OPENROUTER_API_KEY"}:
                raise ValueError(
                    "live API experiments must use OPENROUTER_API_KEY"
                )
        return self


class NodeSpec(BaseModel):
    node_id: str
    role_disposition: list[float] | None = None
    system_prompt_version: str


class VisibilityGraph(BaseModel):
    adjacency: dict[str, dict[str, float]] = Field(default_factory=dict)

    @field_validator("adjacency")
    @classmethod
    def weights_are_fixed_for_mvp(
        cls, adjacency: dict[str, dict[str, float]]
    ) -> dict[str, dict[str, float]]:
        for source, targets in adjacency.items():
            for target, weight in targets.items():
                if weight != 1.0:
                    raise ValueError(f"MVP edge {source}->{target} must have weight 1.0")
        return adjacency

    def edges(self) -> list[tuple[str, str]]:
        return [
            (source, target)
            for source in sorted(self.adjacency)
            for target in sorted(self.adjacency[source])
        ]


class Schedule(BaseModel):
    execution_order: list[list[str]] = Field(default_factory=list)
    activation_triggers: dict[str, str] = Field(default_factory=dict)


class Genome(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    genome_id: str
    nodes: dict[str, NodeSpec] = Field(default_factory=dict)
    visibility_graph: VisibilityGraph
    schedule: Schedule = Field(default_factory=Schedule)
    read_permissions: dict[str, list[str]] = Field(default_factory=dict)
    write_permissions: dict[str, list[str]] = Field(default_factory=dict)
    evidence_transition_policy: dict[str, Any] = Field(default_factory=dict)
    aggregation_rules: dict[str, Any] = Field(default_factory=dict)
    node_ids: list[str]
    node_count_bounds: tuple[int, int] = (1, 6)
    fixed_node_count: bool = False
    generation: int = 0
    parent_genome_ids: list[str] = Field(default_factory=list)
    mutation_metadata: dict[str, Any] = Field(default_factory=dict)
    seed: int

    @model_validator(mode="after")
    def sync_nodes(self) -> "Genome":
        if len(set(self.node_ids)) != len(self.node_ids):
            raise ValueError("node_ids must be unique")
        missing = [node_id for node_id in self.node_ids if node_id not in self.nodes]
        if missing:
            self.nodes.update(
                {
                    node_id: NodeSpec(
                        node_id=node_id,
                        role_disposition=None,
                        system_prompt_version="worker_prompt_v2",
                    )
                    for node_id in missing
                }
            )
        return self


class BlackboardRecord(BaseModel):
    record_id: str
    parent_ids: list[str] = Field(default_factory=list)
    creator_node_id: str
    artifact_type: str
    content: dict[str, Any]
    evidence_status: EvidenceStatus
    dependencies: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    timestamp: float
    invalidation_rules: dict[str, Any] = Field(default_factory=dict)
    problem_family: str | None = None
    problem_id: str | None = None
    validation_state: dict[str, Any] = Field(default_factory=dict)
    failed_attempt_metadata: dict[str, Any] = Field(default_factory=dict)
    unresolved_dependency_metadata: dict[str, Any] = Field(default_factory=dict)


class GraphColoringMove(BaseModel):
    """One worker-selected recoloring action; domain validity is checked later."""

    model_config = ConfigDict(extra="forbid")

    node: str = Field(min_length=1)
    new_color: int = Field(strict=True)


class GraphColoringCoordination(BaseModel):
    """Typed V11 coordination intent shared through the blackboard."""

    model_config = ConfigDict(extra="forbid")

    branch_id: str = Field(min_length=1, max_length=96, pattern=r"^[A-Za-z0-9_.:-]+$")
    parent_record_id: str | None = Field(default=None, min_length=1)
    focus_nodes: list[str] = Field(default_factory=list)
    avoid_moves: list[GraphColoringMove] = Field(default_factory=list)
    negative_evidence_record_ids: list[str] = Field(default_factory=list)
    requested_action: Literal[
        "repair",
        "continue_branch",
        "create_branch",
        "rollback",
        "restart",
    ]
    branch_objective: Literal[
        "reduce_conflicts",
        "explore_alternative",
        "recover_regression",
        "diversify",
    ]
    confidence: float = Field(ge=0.0, le=1.0)
    dependency_record_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_coordination_sets(self) -> "GraphColoringCoordination":
        list_fields = {
            "focus_nodes": self.focus_nodes,
            "negative_evidence_record_ids": self.negative_evidence_record_ids,
            "dependency_record_ids": self.dependency_record_ids,
        }
        duplicated = {
            name: values
            for name, values in list_fields.items()
            if len(values) != len(set(values))
        }
        move_keys = [(move.node, move.new_color) for move in self.avoid_moves]
        if len(move_keys) != len(set(move_keys)):
            duplicated["avoid_moves"] = move_keys
        if duplicated:
            raise ValueError(f"coordination lists must not contain duplicates: {duplicated}")
        overlap = sorted(
            set(self.negative_evidence_record_ids)
            & set(self.dependency_record_ids)
        )
        if overlap:
            raise ValueError(
                "negative evidence cannot be declared as a dependency: "
                f"{overlap}"
            )
        return self


class GraphColoringAgentAction(BaseModel):
    """Parsed V11 action paired with its explicit coordination intent."""

    model_config = ConfigDict(extra="forbid")

    coordination: GraphColoringCoordination
    action_kind: Literal["moves", "restart"]
    moves: list[GraphColoringMove] = Field(default_factory=list)
    colors: dict[str, int] | None = None

    @model_validator(mode="after")
    def validate_action_payload(self) -> "GraphColoringAgentAction":
        if self.action_kind == "moves":
            if not self.moves or self.colors is not None:
                raise ValueError("moves actions require moves and forbid colors")
        elif self.moves or self.colors is None:
            raise ValueError("restart actions require colors and forbid moves")
        if (
            self.coordination.requested_action == "restart"
        ) != (self.action_kind == "restart"):
            raise ValueError(
                "coordination requested_action and action_kind disagree about restart"
            )
        return self


class SolverReport(BaseModel):
    node_id: str
    raw_response: str
    extracted_artifacts: list[dict[str, Any]] = Field(default_factory=list)
    confidence_claim: float = Field(default=0.0, ge=0.0, le=1.0)
    rendered_prompt: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    token_count_source: Literal["provider", "estimated"] = "estimated"
    provider_token_usage: dict[str, int] = Field(default_factory=dict)


class CandidateSolution(BaseModel):
    solution_id: str
    problem_id: str
    final_output: dict[str, Any]
    provenance_records: list[str]


class Type2ResolutionStatus(str, Enum):
    PROVISIONAL = "provisional"
    HUMAN_ADJUDICATED = "human_adjudicated"
    EMPIRICALLY_TESTED = "empirically_tested"
    FORMALLY_CHECKED = "formally_checked"
    EXTERNALLY_VERIFIED = "externally_verified"
    REJECTED = "rejected"
    INCONCLUSIVE = "inconclusive"


class Type2AdjudicationType(str, Enum):
    HUMAN_REVIEW = "human_review"
    EMPIRICAL_TEST = "empirical_test"
    FORMAL_CHECK = "formal_check"
    EXTERNAL_VERIFIER = "external_verifier"
    ANSWER_KEY = "answer_key"
    OTHER = "other"


class Type2AdjudicationOutcome(str, Enum):
    HUMAN_ADJUDICATED = "human_adjudicated"
    EMPIRICALLY_TESTED = "empirically_tested"
    FORMALLY_CHECKED = "formally_checked"
    EXTERNALLY_VERIFIED = "externally_verified"
    REJECTED = "rejected"
    INCONCLUSIVE = "inconclusive"
    REQUEST_REFINEMENT = "request_refinement"


TYPE2_ADJUDICATION_COMPATIBILITY: dict[
    Type2AdjudicationType,
    set[Type2AdjudicationOutcome],
] = {
    Type2AdjudicationType.HUMAN_REVIEW: {
        Type2AdjudicationOutcome.HUMAN_ADJUDICATED,
        Type2AdjudicationOutcome.REJECTED,
        Type2AdjudicationOutcome.INCONCLUSIVE,
        Type2AdjudicationOutcome.REQUEST_REFINEMENT,
    },
    Type2AdjudicationType.EMPIRICAL_TEST: {
        Type2AdjudicationOutcome.EMPIRICALLY_TESTED,
        Type2AdjudicationOutcome.REJECTED,
        Type2AdjudicationOutcome.INCONCLUSIVE,
        Type2AdjudicationOutcome.REQUEST_REFINEMENT,
    },
    Type2AdjudicationType.FORMAL_CHECK: {
        Type2AdjudicationOutcome.FORMALLY_CHECKED,
        Type2AdjudicationOutcome.REJECTED,
        Type2AdjudicationOutcome.INCONCLUSIVE,
        Type2AdjudicationOutcome.REQUEST_REFINEMENT,
    },
    Type2AdjudicationType.EXTERNAL_VERIFIER: {
        Type2AdjudicationOutcome.EXTERNALLY_VERIFIED,
        Type2AdjudicationOutcome.REJECTED,
        Type2AdjudicationOutcome.INCONCLUSIVE,
        Type2AdjudicationOutcome.REQUEST_REFINEMENT,
    },
    Type2AdjudicationType.ANSWER_KEY: {
        Type2AdjudicationOutcome.EXTERNALLY_VERIFIED,
        Type2AdjudicationOutcome.REJECTED,
        Type2AdjudicationOutcome.INCONCLUSIVE,
        Type2AdjudicationOutcome.REQUEST_REFINEMENT,
    },
    Type2AdjudicationType.OTHER: {
        Type2AdjudicationOutcome.REJECTED,
        Type2AdjudicationOutcome.INCONCLUSIVE,
        Type2AdjudicationOutcome.REQUEST_REFINEMENT,
    },
}

TYPE2_UPGRADING_OUTCOMES = {
    Type2AdjudicationOutcome.HUMAN_ADJUDICATED,
    Type2AdjudicationOutcome.EMPIRICALLY_TESTED,
    Type2AdjudicationOutcome.FORMALLY_CHECKED,
    Type2AdjudicationOutcome.EXTERNALLY_VERIFIED,
}


class Type2SourceReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    uri: str | None = None
    excerpt: str | None = None

    @field_validator("source_id")
    @classmethod
    def valid_source_id(cls, source_id: str) -> str:
        if not SOURCE_ID_PATTERN.match(source_id):
            raise ValueError("source_id must be a stable token without whitespace")
        return source_id


class Type2Problem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    problem_id: str = Field(min_length=1)
    statement: str = Field(min_length=1)
    domain_context: str | None = None
    source_documents: list[Type2SourceReference] = Field(default_factory=list)
    token_budget: int = Field(default=1024, gt=0)
    max_steps: int = Field(default=3, gt=0)
    split_label: str | None = None

    @model_validator(mode="after")
    def source_ids_are_unique(self) -> "Type2Problem":
        source_ids = [source.source_id for source in self.source_documents]
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("Type 2 source_ids must be unique within a problem")
        return self

    def to_problem_specification(self) -> ProblemSpecification:
        from evo_blackboard.benchmarks.prompting import TYPE2_TASK_PROMPT_VERSION

        return ProblemSpecification(
            problem_id=self.problem_id,
            family="open_ended",
            description=self.statement,
            raw_input={
                "statement": self.statement,
                "domain_context": self.domain_context,
                "source_documents": [source.model_dump(mode="json") for source in self.source_documents],
                "split_label": self.split_label,
            },
            validation_schema={
                "type2_provisional_answer": [
                    "claim",
                    "answer_type",
                    "supporting_arguments",
                    "assumptions",
                    "counterarguments",
                    "uncertainties",
                    "suggested_checks",
                    "source_ids",
                    "confidence",
                ]
            },
            task_prompt_version=TYPE2_TASK_PROMPT_VERSION,
            token_budget=self.token_budget,
            max_steps=self.max_steps,
        )


class Type2ProvisionalAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str = Field(min_length=1)
    answer_type: str = Field(min_length=1)
    supporting_arguments: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    counterarguments: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    suggested_checks: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator(
        "supporting_arguments",
        "assumptions",
        "counterarguments",
        "uncertainties",
        "suggested_checks",
    )
    @classmethod
    def string_lists(cls, values: list[str]) -> list[str]:
        if not all(isinstance(value, str) and value.strip() for value in values):
            raise ValueError("all list entries must be non-empty strings")
        return values

    @field_validator("source_ids")
    @classmethod
    def valid_source_ids(cls, source_ids: list[str]) -> list[str]:
        for source_id in source_ids:
            if not SOURCE_ID_PATTERN.match(source_id):
                raise ValueError(f"invalid source_id: {source_id}")
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("source_ids must not contain duplicates")
        return source_ids


class Type2EvidenceLedgerEntry(BaseModel):
    record_id: str
    creator_node_id: str
    evidence_status: EvidenceStatus
    claim: str
    source_ids: list[str] = Field(default_factory=list)


class Type2RankedClaim(BaseModel):
    rank: int = Field(ge=1)
    claim: str
    answer_type: str | None = None
    supporting_arguments: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    record_ids: list[str]
    source_ids: list[str] = Field(default_factory=list)
    agreement_count: int = Field(ge=0)
    dissent_count: int = Field(ge=0)
    confidence_summary: dict[str, float] = Field(default_factory=dict)


class Type2CounterargumentRecord(BaseModel):
    text: str
    record_ids: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)


class Type2UncertaintyRecord(BaseModel):
    text: str
    record_ids: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)


class Type2SuggestedCheckRecord(BaseModel):
    text: str
    record_ids: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)


class Type2ResolutionPackage(BaseModel):
    resolution_id: str
    problem_id: str
    status: Type2ResolutionStatus = Type2ResolutionStatus.PROVISIONAL
    primary_claim: Type2RankedClaim | None = None
    answer_type: str | None = None
    supporting_arguments: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    alternatives: list[Type2RankedClaim] = Field(default_factory=list)
    dissenting_claims: list[Type2RankedClaim] = Field(default_factory=list)
    evidence_ledger: list[Type2EvidenceLedgerEntry] = Field(default_factory=list)
    counterarguments: list[Type2CounterargumentRecord] = Field(default_factory=list)
    unresolved_uncertainties: list[Type2UncertaintyRecord] = Field(default_factory=list)
    suggested_checks: list[Type2SuggestedCheckRecord] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    aggregation_rationale: dict[str, Any] = Field(default_factory=dict)
    upgrade_path: list[str] = Field(default_factory=list)
    provenance_records: list[str] = Field(default_factory=list)
    adjudication_records: list[str] = Field(default_factory=list)
    token_cost: int | None = Field(default=None, ge=0)
    coordination_metadata: dict[str, Any] = Field(default_factory=dict)


class ExternalAdjudicationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    adjudication_id: str = Field(min_length=1)
    target_resolution_id: str = Field(min_length=1)
    adjudication_source: str = Field(min_length=1)
    adjudication_type: Type2AdjudicationType
    outcome: Type2AdjudicationOutcome
    evidence_pointer: str | None = None
    timestamp: float
    provenance: dict[str, Any] = Field(default_factory=dict)
    checker_name: str | None = None
    certificate_pointer: str | None = None

    @model_validator(mode="after")
    def validate_adjudication_semantics(self) -> "ExternalAdjudicationRecord":
        compatible_outcomes = TYPE2_ADJUDICATION_COMPATIBILITY[self.adjudication_type]
        if self.outcome not in compatible_outcomes:
            raise ValueError(
                f"outcome {self.outcome.value!r} is incompatible with "
                f"adjudication_type {self.adjudication_type.value!r}"
            )
        if self.outcome in TYPE2_UPGRADING_OUTCOMES and not (
            self.evidence_pointer or self.certificate_pointer
        ):
            raise ValueError("upgrading adjudication outcomes require an evidence or certificate pointer")
        if self.adjudication_type == Type2AdjudicationType.FORMAL_CHECK and not (
            self.checker_name and (self.certificate_pointer or self.evidence_pointer)
        ):
            raise ValueError("formal adjudication requires checker_name and evidence or certificate pointer")
        if not math.isfinite(self.timestamp):
            raise ValueError("adjudication timestamp must be finite")
        return self


class ValidationReport(BaseModel):
    is_syntactically_valid: bool
    errors: list[str] = Field(default_factory=list)


class VerificationResult(BaseModel):
    is_semantically_correct: bool
    score: float = Field(ge=0.0)
    feedback_details: dict[str, Any] = Field(default_factory=dict)


class SelfAssessmentSignal(BaseModel):
    node_id: str
    detected_errors: list[str] = Field(default_factory=list)
    perceived_completeness: float = Field(default=0.0, ge=0.0, le=1.0)


class LearningRecord(BaseModel):
    genome_id: str
    generation: int
    attempt_successful: bool
    trace_log_path: str


class TraceEvent(BaseModel):
    event_id: str
    step: int
    event_type: str
    payload: dict[str, Any] = Field(default_factory=dict)


class RunTrace(BaseModel):
    run_id: str
    seed: int
    genome: Genome
    problem: ProblemSpecification
    records: list[BlackboardRecord] = Field(default_factory=list)
    token_usage: dict[str, int] = Field(default_factory=dict)
    execution_time_ms: float = 0.0
    worker_manifest: WorkerManifest | None = None
    completion_mode: Literal["fake", "live_ollama", "live_api"] = "fake"
    worker_client_config: dict[str, Any] = Field(default_factory=dict)
    token_count_source: Literal["provider", "estimated"] = "estimated"
    provider_metadata: ProviderRuntimeMetadata | None = None
    concurrency: ConcurrencyRuntimeMetadata | None = None
    run_status: RunStatusSnapshot | None = None
    events: list[TraceEvent] = Field(default_factory=list)
    final_candidate: CandidateSolution | None = None
    type2_resolution: Type2ResolutionPackage | None = None
    adjudication_records: list[ExternalAdjudicationRecord] = Field(default_factory=list)
    baseline_budget: int | None = None
    requested_token_budget: int | None = Field(default=None, ge=0)
    token_budget_exceeded: bool = False
    token_budget_overrun: int = Field(default=0, ge=0)
    termination_reason: str | None = None

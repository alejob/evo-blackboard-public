from __future__ import annotations

from evo_blackboard.experiments.v10h_confirmatory import (
    REPLICATE_SEEDS,
    validate_protocol,
)


def test_v10h_protocol_is_frozen_and_uses_ten_new_seeds() -> None:
    # The live preflight checks source hashes. Unit tests validate the frozen
    # declarative matrix without making normal future development fail merely
    # because V10H must then be launched from its recorded source revision.
    bundles = validate_protocol(check_implementation_lock=False)

    assert len(bundles) == 10
    assert len(set(REPLICATE_SEEDS)) == 10
    assert REPLICATE_SEEDS == tuple(range(2026082401, 2026082411))
    assert {bundle.config.seed for bundle in bundles} == set(REPLICATE_SEEDS)
    assert all(
        bundle.config.context_policy
        == "causal_frontier_minimal_hybrid_v10g_v1"
        for bundle in bundles
    )
    assert all(
        not bundle.config.continue_after_verified for bundle in bundles
    )

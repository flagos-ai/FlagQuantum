"""Execution adapters for the sharded chain kernels used by the runtime."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from ...kernels.triton.statevector.sharding import (
    chain_boundary,
    chain_cut,
    layer_pair,
)

if TYPE_CHECKING:
    from ...kernels.triton.statevector.sharding.chain_cut import Runs, Stages


def execute_chain(sweep: Any) -> tuple[int, int]:
    """Run the scalar chain-cut solver for one sweep."""
    return chain_cut.execute(sweep)


def chain_factors(
    runs: Runs,
    matrices: torch.Tensor,
    paths: int,
    m: int,
    n: int,
    stages: Stages | None = None,
) -> torch.Tensor:
    """Build branch factors with the provider's current implementation."""
    return chain_cut._factors(runs, matrices, paths, m, n, stages)


def local_product(
    runs: Runs,
    stages: Stages | None,
    matrices: torch.Tensor,
    paths: int,
    m: int,
    n: int,
    rank: int,
    world: int,
    vector: bool,
    slot: torch.Tensor | None,
    *,
    scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
    streaming: bool = False,
    wide: bool = False,
) -> torch.Tensor:
    """Build final rank-local columns from paired stages."""
    return chain_cut._local_product(
        runs,
        stages,
        matrices,
        paths,
        m,
        n,
        rank,
        world,
        vector,
        slot,
        scratch=scratch,
        streaming=streaming,
        wide=wide,
    )


def write_product(
    storage: torch.Tensor,
    state: torch.Tensor | None,
    rank: int,
    m: int,
    n: int,
    world: int,
    paths: int,
    vector: bool,
    slot: torch.Tensor | None = None,
    tail: int = 0,
    packed: bool = False,
    compact: bool = False,
    sectors: tuple[int, int] | None = None,
    *,
    streaming: bool = False,
) -> None:
    """Write the selected canonical shard through the provider writer."""
    chain_cut.write_product(
        storage,
        state,
        rank,
        m,
        n,
        world,
        paths,
        vector,
        slot,
        tail,
        packed,
        compact,
        sectors,
        streaming=streaming,
    )


def schedule_layer_pairs(
    runs: Runs, m: int, n: int, paths: int, bidirectional: bool = False
) -> Stages | None:
    """Recognize complete rotation layers for a product graph."""
    return layer_pair.schedule(runs, m, n, paths, bidirectional)


def chain_boundary_eligible(
    stages: Stages, paths: int, m: int, n: int, world: int
) -> bool:
    """Report whether the three-boundary factorization applies."""
    return chain_boundary.eligible(stages, paths, m, n, world)

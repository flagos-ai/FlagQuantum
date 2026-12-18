"""Public dense simulation entry point with call-time numerical dependencies."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from flagquantum.qec._surgery.planning.transport import _Hardware


def run_surgery(
    source: object,
    *,
    distance: int = 3,
    noise: float = 0.001,
    shots: int = 2000,
    seed: int = 42,
    factories: int = 1,
    factory_distance: int | None = None,
    factory_start: int = 0,
    wait_noise: bool = True,
    window: int = 0,
    commit: int | None = None,
    feedback_cycles: int = 0,
    full_pymatching: bool = False,
    route: bool = False,
    swap_error: float | None = None,
    blocked: tuple[tuple[int, int], ...] = (),
    tile_links: tuple[tuple[tuple[int, int], tuple[int, int]], ...] | None = None,
    couplings: tuple[tuple[int, int], ...] | None = None,
    syndrome_bytes: int | None = None,
    export: Path | None = None,
) -> dict[str, Any]:
    """Simulate a static Clifford+T program by lattice surgery from a circuit or CircuitIR.

    Set factory_start to delay the initial production batch by that many cycles.
    Set full_pymatching for offline PyMatching with window zero.
    Use a positive window for incremental matching. The optional syndrome_bytes
    limit caps retained detector bytes per batch, excluding simulator and graph
    memory. Set route, swap_error or undirected tile_links to enable transfers.
    Optional couplings constrain physical CX and SWAP pairs by probe qubit ID.
    Times are in modeled QEC cycles. Results include trajectories' mean output
    fidelity against the ideal zero-input circuit. Supports one to six qubits.

    Examples:
        >>> from importlib.util import find_spec
        >>> import flagquantum as fq
        >>> from flagquantum.experimental.qec import run_surgery
        >>> if find_spec("stim") is not None and find_spec("numpy") is not None:
        ...     result = run_surgery(fq.Circuit(1).h(0), noise=0, shots=2)
        ...     assert result["mean_cycles"] == 3.0
    """
    if any(
        type(x) is not int for x in (window, feedback_cycles, shots, seed, factories)
    ) or (commit is not None and type(commit) is not int):
        raise ValueError("counts and seeds must be integers")
    if type(full_pymatching) is not bool:
        raise ValueError("full_pymatching must be a boolean")
    from flagquantum.qec._surgery.execution.runtime import _run

    hardware = _Hardware(
        full_pymatching=full_pymatching,
        window=window,
        commit=commit if commit is not None else (max(1, window // 3) if window else 0),
        feedback_cycles=feedback_cycles,
        swap_error=(
            swap_error
            if swap_error is not None
            else (noise if route or tile_links is not None else None)
        ),
        blocked=frozenset((x, y) for x, y in blocked),
        links=(
            frozenset(((x, y), (u, v)) for (x, y), (u, v) in tile_links)
            if tile_links is not None
            else None
        ),
        couplings=(
            frozenset((a, b) for a, b in couplings) if couplings is not None else None
        ),
        syndrome_bytes=syndrome_bytes,
    )
    return _run(
        source,
        distance,
        noise,
        shots,
        seed,
        factories=factories,
        factory_distance=factory_distance,
        factory_start=factory_start,
        wait_noise=wait_noise,
        hardware=hardware,
        export=export,
    )

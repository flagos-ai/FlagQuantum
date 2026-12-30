"""Finite-chain two-site density matrix renormalization group."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING

import torch

from flagquantum.algorithms.primitives.hamiltonian import Hamiltonian
from flagquantum.simulation.numerics.matrix_free.lanczos import (
    RitzPair,
    lowest_ritz_pair,
    validate_krylov_dim,
)
from flagquantum.simulation.numerics.matrix_free.subspace import subspace_pair

from . import u1, u1_mpo
from .effective import centered_dmrg_actions, effective_hamiltonian, two_site_diagonal
from .factorization import _balanced_forward
from .models import MPSConfig
from .mpo import MPOEnvironment, local_mpo
from .state import MPSState

if TYPE_CHECKING:
    from .u1_sharded import Mesh


@dataclass(frozen=True)
class DMRGResult:
    """Post-truncation measurements and pre-truncation local solver diagnostics."""

    state: MPSState | u1.U1State = field(repr=False, compare=False)
    energy_history: tuple[float, ...]
    residual_history: tuple[float, ...]
    discarded_weights: tuple[float, ...]
    energy_variance: float
    converged: bool
    maximum_bond_dimension: int
    actual_device: str
    precision: str
    n_qubits: int
    max_bond: int
    cutoff: float
    max_sweeps: int
    tolerance: float
    max_iterations: int
    local_tolerance: float
    seed: int
    initial_state: str
    svd_driver: str
    split_counts: dict[str, int] = field(hash=False)
    krylov_dim: int | None = None
    solver: str = "lanczos"
    adaptive: bool = False
    bond_limits: tuple[int, ...] = ()
    cutoffs: tuple[float, ...] = ()
    local_tolerances: tuple[float, ...] = ()
    iteration_history: tuple[int, ...] = ()
    distribution_semantics: str = "single_device_fast_path"
    scalability_claim_allowed: bool = False
    n_particles: int | None = None
    peak_window_elements: int | None = None
    peak_dense_window_elements: int | None = None
    distribution: dict[str, object] | None = field(default=None, hash=False)

    @property
    def energy(self) -> float:
        return self.energy_history[-1]

    @property
    def sweeps(self) -> int:
        return len(self.energy_history)

    def to_dict(self) -> dict[str, object]:
        """Serialize diagnostics without copying the MPS."""
        storage = {}
        if isinstance(self.state, u1.U1State):
            storage = dict(
                stored_elements=self.state.stored_elements,
                dense_elements=self.state.dense_elements,
                final_bond=self.state.max_bond,
            )
        return {
            **storage,
            **(self.distribution or {}),
            **{
                f.name: getattr(self, f.name)
                for f in fields(self)
                if f.name not in ("state", "distribution")
            },
            "split_counts": self.split_counts.copy(),
            "energy": self.energy,
            "sweeps": self.sweeps,
            "backend": "mps_dmrg",
        }


def _coefficient(value: float | complex | torch.Tensor) -> float:
    if isinstance(value, torch.Tensor):
        if value.requires_grad or value.numel() != 1:
            raise ValueError("DMRG requires static scalar coefficients.")
        value = value.item()
    scalar = complex(value)
    if scalar.imag or not math.isfinite(scalar.real):
        raise ValueError("DMRG requires finite real coefficients.")
    return scalar.real


def _normalize(tensor: torch.Tensor) -> torch.Tensor:
    norm = torch.linalg.vector_norm(tensor)
    if not 0 < float(norm) < math.inf:
        raise ValueError("Invalid DMRG center norm.")
    result: torch.Tensor = tensor / norm
    return result


def _initialize(
    initial: str | MPSState,
    n: int,
    config: MPSConfig,
    like: torch.Tensor,
    generator: torch.Generator,
) -> MPSState:
    if isinstance(initial, MPSState):
        if initial.n_qubits != n or initial.bsz != 1:
            raise ValueError("Expected one MPS of the requested length.")
        left = 1
        for site in initial.tensors:
            if (
                site.ndim != 4
                or site.shape[:3] != (1, left, 2)
                or site.device != like.device
                or site.dtype != like.dtype
                or site.requires_grad
                or not site.shape[-1]
            ):
                raise ValueError(
                    "Incompatible MPS shape, device, precision or gradient."
                )
            left = site.shape[-1]
        if left != 1 or (
            config.max_bond is not None and initial.max_bond > config.max_bond
        ):
            raise ValueError("MPS boundary or bond cap mismatch.")
        state = MPSState([t.clone() for t in initial.tensors], config=config)
        state.orthogonalize_right()
        state.tensors[0] = _normalize(state.tensors[0])
    elif isinstance(initial, str) and initial == "random":
        sites = like.new_empty((n, 2)).normal_(generator=generator)
        sites = sites / torch.linalg.vector_norm(sites, dim=1, keepdim=True)
        state = MPSState([t.reshape(1, 1, 2, 1) for t in sites], config=config)
        state.orthogonality_center = 0
    else:
        raise ValueError("initial_state must be 'random' or an MPSState.")
    return state


def _split_driver(hardware: str, dtype: torch.dtype, rows: int, columns: int) -> str:
    """Use only the measured large single-precision A800 regime."""
    if (
        hardware.startswith("NVIDIA A800")
        and dtype == torch.complex64
        and 4096 <= rows <= 8192
        and rows == columns
    ):
        return "gram_eigh_fp64"
    return "gesvd"


def _solve_window(
    env: MPOEnvironment,
    i: int,
    theta: torch.Tensor,
    *,
    solver: str,
    max_iterations: int,
    krylov_dim: int | None,
    tolerance: float,
) -> RitzPair:
    verify = None
    if theta.dtype == torch.complex64:
        apply, verify = centered_dmrg_actions(env, i)
    else:
        apply = effective_hamiltonian(env, i, 2)
    diagonal = (
        two_site_diagonal(env, i, centered=verify is not None)
        if solver == "davidson"
        else None
    )
    return _solve_local(
        apply, theta, solver, max_iterations, krylov_dim, tolerance, verify, diagonal
    )


def _solve_local(
    apply: Callable[[torch.Tensor], torch.Tensor],
    theta: torch.Tensor,
    solver: str,
    max_iterations: int,
    krylov_dim: int | None,
    tolerance: float,
    verify: Callable[[torch.Tensor], torch.Tensor] | None,
    diagonal: torch.Tensor | None,
) -> RitzPair:
    if solver == "lanczos":
        return lowest_ritz_pair(
            apply,
            theta,
            max_iterations=max_iterations,
            tolerance=tolerance,
            verify=verify,
            krylov_dim=krylov_dim,
        )
    if solver not in ("thick_restart", "davidson"):
        raise ValueError("Unknown DMRG solver.")
    return subspace_pair(
        apply,
        theta,
        max_iterations=max_iterations,
        tolerance=tolerance,
        verify=verify,
        krylov_dim=krylov_dim,
        diagonal=diagonal,
    )


def _sweep(
    state: MPSState,
    env: MPOEnvironment,
    *,
    split_counts: dict[str, int],
    solver: str,
    iterations: list[int],
    auto_hardware: str | None,
    perturb: torch.Generator | None,
    krylov_dim: int | None,
    max_iterations: int,
    local_tolerance: float,
) -> tuple[float, float, int]:
    residual = 0.0
    discarded = 0.0
    peak = state.max_bond
    for move_left in (False, True):
        bonds = range(state.n_qubits - 1)
        for i in (reversed(bonds) if move_left else iter(bonds)):
            theta = torch.einsum(
                "aib,bjc->aijc", state.tensors[i][0], state.tensors[i + 1][0]
            )
            if perturb is not None and not move_left:
                # Escape invariant seeds such as a polarized Heisenberg pair.
                theta = theta + 0.01 * _normalize(
                    torch.empty_like(theta).normal_(generator=perturb)
                )
            pair = _solve_window(
                env,
                i,
                theta,
                solver=solver,
                max_iterations=max_iterations,
                krylov_dim=krylov_dim,
                tolerance=local_tolerance,
            )
            del theta
            iterations[-1] += pair.iterations
            if auto_hardware is not None:
                vector = pair.vector
                driver = _split_driver(
                    auto_hardware,
                    vector.dtype,
                    2 * vector.shape[0],
                    2 * vector.shape[-1],
                )
                if driver != state.config.svd_driver:
                    state.config = replace(state.config, svd_driver=driver)
                del vector
            residual = max(residual, pair.residual)
            info = state._split_pair(pair.vector.unsqueeze(0), i, move_left=move_left)
            del pair
            method = info.get("svd_driver", info["method"])
            split_counts[method] = split_counts.get(method, 0) + 1
            discarded += info["discarded_weight"]
            center = i if move_left else i + 1
            state.tensors[center] = _normalize(state.tensors[center])
            peak = max(peak, state.tensors[i].shape[-1])
            env.invalidate(i, i + 2)
    return residual, discarded, peak


def _sweep_blocks(
    state: u1.U1State,
    env: u1_mpo.Environments,
    *,
    solver: str,
    max_iterations: int,
    krylov_dim: int | None,
    perturb: torch.Generator | None,
    local_tolerance: float,
    split_counts: dict[str, int],
    iterations: list[int],
    peaks: list[int],
    mesh: Mesh | None,
    start_step: int = 0,
    progress: Callable[[int, int, float, float, int], bool] | None = None,
) -> tuple[float, float, int]:
    residual = discarded = 0.0
    peak = state.max_bond
    cap = state.config.max_bond
    assert cap is not None
    for move_left in (False, True):
        bonds = range(state.n_qubits - 1)
        for i in (reversed(bonds) if move_left else iter(bonds)):
            step = 2 * len(bonds) - 1 - i if move_left else i
            if step < start_step:
                continue
            window = u1.Window(state.bonds[i], state.bonds[i + 2])
            peaks[0] = max(peaks[0], window.size)
            peaks[1] = max(
                peaks[1], 4 * sum(window.left.values()) * sum(window.right.values())
            )
            if mesh is not None:
                from .u1_sharded import Shard
                from .u1_storage import SweepStorage

                assert isinstance(env, SweepStorage)
                shard = Shard(mesh, window, env, i)
                pair = shard.solve(
                    env,
                    i,
                    None if move_left else perturb,
                    max_iterations,
                    krylov_dim,
                    local_tolerance,
                )
                first, second, bond, loss = shard.split(
                    pair.vector,
                    cap,
                    state.config.cutoff,
                    move_left,
                    split_counts,
                    driver=state.config.svd_driver or "gesvd",
                )
            else:
                theta = window.join(state.blocks[i], state.blocks[i + 1])
                if perturb is not None and not move_left:
                    theta += 0.01 * _normalize(
                        torch.empty_like(theta).normal_(generator=perturb)
                    )
                action = u1_mpo.Action(window, env, i)
                pair = _solve_local(
                    action,
                    theta,
                    solver,
                    max_iterations,
                    krylov_dim,
                    local_tolerance,
                    action if theta.dtype == torch.complex64 else None,
                    action.diagonal(theta) if solver == "davidson" else None,
                )
                del action, theta
                first, second, bond, loss = window.split(
                    pair.vector,
                    cap,
                    state.config.cutoff,
                    move_left,
                    driver=state.config.svd_driver or "gesvd",
                    counts=split_counts,
                )
            iterations[-1] += pair.iterations
            residual = max(residual, pair.residual)
            del pair
            state.blocks[i : i + 2] = [first, second]
            state.bonds[i + 1] = bond
            env.invalidate(i)
            if mesh is not None:
                assert isinstance(env, SweepStorage)
                env.assign(i, shard.owner)
            discarded += loss
            peak = max(peak, sum(bond.values()))
            if progress is not None and progress(
                step + 1, i, residual, discarded, peak
            ):
                return residual, discarded, peak
    return residual, discarded, peak


def _variance(state: MPSState, cores: tuple[torch.Tensor, ...], energy: float) -> float:
    """QR sweep of (H - E)|psi> avoids subtracting extensive squared energies."""
    carry = cores[0].new_ones((1, 1, 1))
    for i, (site, core) in enumerate(zip(state.tensors, cores, strict=True)):
        site = site.to(dtype=core.dtype)
        if i == 0:
            # The starting-to-finished path contributes an on-site identity.
            core = core.clone()
            core[0, -1] -= energy * torch.eye(2, dtype=site.dtype, device=site.device)
        ket = torch.einsum("xla,aqb->xlqb", carry, site[0])
        block = torch.einsum("xlqb,lrpq->xprb", ket, core)
        matrix = block.reshape(block.shape[0] * 2, -1)
        if i + 1 == state.n_qubits:
            return float(matrix.abs().square().sum())
        # Q preserves the residual norm and is never used in the next site.
        r = torch.linalg.qr(matrix, mode="r").R
        carry = r.reshape(r.shape[0], core.shape[1], site.shape[-1])
    raise ValueError("An empty chain has no energy variance.")


@torch.no_grad()
def run_dmrg(
    hamiltonian: Hamiltonian,
    *,
    n_qubits: int,
    max_bond: int = 64,
    max_sweeps: int = 10,
    cutoff: float = 1e-12,
    tolerance: float = 1e-8,
    initial_state: str | MPSState | u1.U1State = "random",
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.complex128,
    seed: int = 0,
    max_iterations: int = 64,
    local_tolerance: float = 1e-10,
    svd_driver: str = "gesvd",
    krylov_dim: int | None = None,
    solver: str = "lanczos",
    adaptive: bool = False,
    n_particles: int | None = None,
    process_group: torch.distributed.ProcessGroup | None = None,
) -> DMRGResult:
    """Estimate a ground state of an open chain by two-site variational sweeps.

    Pass a caller-owned single-node process_group on all ranks with identical
    inputs to shard U(1) Lanczos vectors and charge factorizations. This mode
    requires double precision, Lanczos and an explicit split driver. The
    returned MPS is complete on each rank. For real Hamiltonians use
    dtype=torch.float64 to keep distributed work in real arithmetic.

    Each sweep includes both directions. Convergence requires an absolute energy
    change within tolerance and every local residual within local_tolerance.
    Energy and variance use normalized double-precision contractions on the same
    device. For complex64 states the local basis and repeated operator
    applications use complex64, with complex128 environments and verification.
    On CUDA, svd_driver="gram_eigh_fp64" opts into a projected split using
    a double-precision Gram matrix. Small singular values can lose accuracy.
    The result reports the requested driver and actual split counts.
    Set krylov_dim to restart local solves with a bounded basis while
    keeping max_iterations as the total budget per solve.
    solver="thick_restart" retains two Ritz vectors when space permits.
    solver="davidson" uses a diagonal preconditioner and caches basis images.
    Both default to 16 basis vectors. Adaptive sweeps can relax the initial
    bond cap, cutoff and local tolerance. Only final settings count for stopping.
    svd_driver="auto" selects FP64 Gram for large A800 complex64 square splits.
    Set n_particles to fix the number of computational-basis ones. The
    Hamiltonian must conserve this charge. The result then holds a block
    MPS with explicit to_mps() conversion for existing observables.
    Check the final variance and bond dependence before interpreting the result.

    Examples:
        >>> import flagquantum as fq
        >>> from flagquantum.algorithms import transverse_field_ising
        >>> h = transverse_field_ising(4)
        >>> result = fq.experimental.simulation.run_dmrg(h, n_qubits=4)
        >>> result.energy < 0
        True
    """
    if not isinstance(hamiltonian, Hamiltonian):
        raise TypeError("Expected a FlagQuantum Hamiltonian.")
    for name, value in (
        ("n_qubits", n_qubits),
        ("max_sweeps", max_sweeps),
        ("max_bond", max_bond),
        ("max_iterations", max_iterations),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if n_qubits < 2 or hamiltonian.n_qubits > n_qubits:
        raise ValueError("n_qubits must cover all terms and be at least two.")
    if not 0 <= cutoff < 1 or not all(
        0 < x < math.inf for x in (tolerance, local_tolerance)
    ):
        raise ValueError("Expected cutoff in [0,1) and positive finite tolerances.")
    target = torch.device(device)
    if target.type not in ("cpu", "cuda") or dtype not in (
        torch.complex64,
        torch.complex128,
        torch.float64,
    ):
        raise ValueError(
            "DMRG requires CPU or CUDA and complex64, complex128 or sharded float64."
        )
    if dtype == torch.float64 and process_group is None:
        raise ValueError("float64 requires a sharded U(1) solve.")
    validate_krylov_dim(krylov_dim)
    if solver not in ("lanczos", "thick_restart", "davidson"):
        raise ValueError("Unknown DMRG solver.")
    if not isinstance(adaptive, bool):
        raise ValueError("adaptive must be boolean.")
    if svd_driver not in ("gesvd", "gram_eigh_fp64", "auto"):
        raise ValueError("DMRG svd_driver must be gesvd, auto or gram_eigh_fp64.")
    if svd_driver == "gram_eigh_fp64" and target.type != "cuda":
        raise ValueError("DMRG Gram factorization requires CUDA.")
    if n_particles is not None:
        if (
            isinstance(n_particles, bool)
            or not isinstance(n_particles, int)
            or not 0 <= n_particles <= n_qubits
        ):
            raise ValueError(
                "n_particles must be an integer between zero and n_qubits."
            )
    automatic = svd_driver == "auto"
    hardware = (
        str(torch.get_device_module(target).get_device_name(target))
        if automatic and target.type == "cuda"
        else None
    )
    config = MPSConfig(
        max_bond=max_bond,
        cutoff=cutoff,
        svd_driver="gesvd" if automatic else svd_driver,
    )
    if _balanced_forward(config):
        raise ValueError("Balanced splitting does not preserve the DMRG center.")
    like = torch.empty((), device=target, dtype=dtype)
    generator = torch.Generator(device=like.device).manual_seed(seed)
    terms = [(_coefficient(t.coefficient), t.ops) for t in hamiltonian.terms]
    mesh = None
    if process_group is not None:
        from .u1_sharded import Mesh

        mesh = Mesh(
            process_group,
            like,
            (
                terms,
                n_qubits,
                n_particles,
                max_bond,
                max_sweeps,
                cutoff,
                tolerance,
                seed,
                max_iterations,
                local_tolerance,
                krylov_dim,
                adaptive,
                solver,
                svd_driver,
                dtype,
                target.type,
                type(initial_state).__name__,
            ),
        )
        if (
            n_particles is None
            or solver != "lanczos"
            or dtype not in (torch.float64, torch.complex128)
            or automatic
        ):
            raise ValueError(
                "Sharding requires n_particles, double precision, lanczos and an explicit split driver."
            )
    # Accumulate environments and measure the original coefficients in double
    # precision. Single-precision solves cast only the centered local operator.
    state: MPSState | u1.U1State
    env: MPOEnvironment | u1_mpo.Environments
    peaks = [0, 0]
    if n_particles is None:
        if isinstance(initial_state, u1.U1State):
            raise ValueError("Supply n_particles to resume a U(1) state.")
        cores, offset = local_mpo(terms, n_qubits, like.to(torch.complex128))
        state = _initialize(initial_state, n_qubits, config, like, generator)
        env = MPOEnvironment(state.tensors, cores)
    else:
        block_cores, offset = u1_mpo.compile_mpo(terms, n_qubits)
        if dtype == torch.float64:
            if any(edge.weight.imag for core in block_cores for edge in core):
                raise ValueError(
                    "float64 requires a real Hamiltonian. Use complex128 for imaginary hopping."
                )
            block_cores = [
                tuple(edge._replace(weight=edge.weight.real) for edge in core)
                for core in block_cores
            ]
        if isinstance(initial_state, u1.U1State):
            # The distributed warm route copies tensors at their destinations.
            prepare = (
                initial_state._validated_layout
                if mesh is not None
                else initial_state.copy_for_sweep
            )
            state = prepare(n_qubits, n_particles, like, config)
        elif isinstance(initial_state, str) and initial_state == "random":
            state = u1.random_state(n_qubits, n_particles, like, config, generator)
        else:
            raise ValueError("Expected 'random' or a matching U(1) state.")
        if mesh is not None:
            generator.manual_seed((seed + mesh.rank + 1) % (1 << 63))
            from .u1_storage import SweepStorage

            env = SweepStorage(
                state, block_cores, mesh, warm=isinstance(initial_state, u1.U1State)
            )
        else:
            env = u1_mpo.Environments(state, block_cores)
    energies: list[float] = []
    residuals = []
    weights = []
    peak = state.max_bond
    split_counts: dict[str, int] = {}
    converged = False
    limits: list[int] = []
    cutoffs: list[float] = []
    tolerances: list[float] = []
    iterations: list[int] = []
    limit = min(max_bond, max(8, state.max_bond)) if adaptive else max_bond
    for sweep in range(max_sweeps):
        # Finish with two comparable sweeps at the requested settings.
        if sweep >= max_sweeps - 2:
            limit = max_bond
        warming = adaptive and limit < max_bond
        current_cutoff = max(cutoff, 1e-7) if warming else cutoff
        current_tol = max(local_tolerance, 1e-5) if warming else local_tolerance
        state.config = replace(config, max_bond=limit, cutoff=current_cutoff)
        limits.append(limit)
        cutoffs.append(current_cutoff)
        tolerances.append(current_tol)
        iterations.append(0)
        if isinstance(state, u1.U1State):
            assert isinstance(env, u1_mpo.Environments)
            residual, discarded, bond = _sweep_blocks(
                state,
                env,
                solver=solver,
                max_iterations=max_iterations,
                krylov_dim=krylov_dim,
                perturb=generator if sweep == 0 else None,
                local_tolerance=current_tol,
                split_counts=split_counts,
                iterations=iterations,
                peaks=peaks,
                mesh=mesh,
            )
        else:
            assert isinstance(env, MPOEnvironment)
            residual, discarded, bond = _sweep(
                state,
                env,
                split_counts=split_counts,
                solver=solver,
                iterations=iterations,
                auto_hardware=hardware,
                krylov_dim=krylov_dim,
                perturb=generator if sweep == 0 else None,
                max_iterations=max_iterations,
                local_tolerance=current_tol,
            )
        # Exclude scalar offsets from both the Krylov problem and the stopping test.
        energy, norm_squared = env.local_energy_and_norm()
        if not math.isfinite(energy + offset) or not math.isfinite(discarded):
            raise RuntimeError("Non-finite DMRG energy or discarded weight.")
        energies.append(energy)
        residuals.append(residual)
        weights.append(discarded)
        peak = max(peak, bond)
        if (
            sweep
            and limits[-2] == max_bond
            and abs(energy - energies[-2]) <= tolerance
            and residual <= local_tolerance
        ):
            converged = True
            break
        if warming:
            # If the cap is inactive, drop the warm-up restrictions immediately.
            limit = (
                min(max_bond, 2 * limit)
                if bond >= limit and discarded > cutoff**2
                else max_bond
            )
    state.config = config
    if isinstance(state, u1.U1State):
        assert isinstance(env, u1_mpo.Environments)
        if mesh is not None:
            from .u1_residual import residual_norm_squared

            assert isinstance(env, SweepStorage)
            env.release()
            variance = residual_norm_squared(env, energies[-1]) / norm_squared
            env.restore()
        else:
            env.release()
            variance = u1_mpo.variance(state, env.cores, energies[-1]) / norm_squared
    else:
        assert isinstance(env, MPOEnvironment)
        variance = _variance(state, tuple(env.cores), energies[-1]) / norm_squared
    if not math.isfinite(variance):
        raise RuntimeError("Non-finite DMRG variance.")
    return DMRGResult(
        state=state,
        distribution_semantics=(
            "sharded_across_ranks" if mesh else "single_device_fast_path"
        ),
        distribution=mesh.report() if mesh else None,
        n_particles=n_particles,
        peak_window_elements=peaks[0] or None,
        peak_dense_window_elements=peaks[1] or None,
        solver=solver,
        adaptive=adaptive,
        bond_limits=tuple(limits),
        cutoffs=tuple(cutoffs),
        local_tolerances=tuple(tolerances),
        iteration_history=tuple(iterations),
        krylov_dim=krylov_dim,
        svd_driver=svd_driver,
        split_counts=split_counts,
        energy_history=tuple(e + offset for e in energies),
        residual_history=tuple(residuals),
        discarded_weights=tuple(weights),
        energy_variance=variance,
        converged=converged,
        maximum_bond_dimension=peak,
        actual_device=str(state.device),
        precision=str(dtype).removeprefix("torch."),
        n_qubits=n_qubits,
        max_bond=max_bond,
        cutoff=cutoff,
        max_sweeps=max_sweeps,
        tolerance=tolerance,
        max_iterations=max_iterations,
        local_tolerance=local_tolerance,
        seed=seed,
        initial_state="random" if isinstance(initial_state, str) else "mps",
    )

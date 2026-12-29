"""Single-device finite-chain two-site density matrix renormalization group."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields

import torch

from flagquantum.algorithms.primitives.hamiltonian import Hamiltonian
from flagquantum.simulation.numerics.matrix_free.lanczos import (
    lowest_ritz_pair,
    validate_krylov_dim,
)

from .effective import centered_dmrg_actions, effective_hamiltonian
from .factorization import _balanced_forward
from .models import MPSConfig
from .mpo import MPOEnvironment, local_energy_and_norm, local_mpo
from .state import MPSState


@dataclass(frozen=True)
class DMRGResult:
    """Post-truncation measurements and pre-truncation local solver diagnostics."""

    state: MPSState = field(repr=False, compare=False)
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
    distribution_semantics: str = "single_device_fast_path"
    scalability_claim_allowed: bool = False

    @property
    def energy(self) -> float:
        return self.energy_history[-1]

    @property
    def sweeps(self) -> int:
        return len(self.energy_history)

    def to_dict(self) -> dict[str, object]:
        """Serialize diagnostics without copying the MPS."""
        return {
            **{
                f.name: getattr(self, f.name) for f in fields(self) if f.name != "state"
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


def _sweep(
    state: MPSState,
    env: MPOEnvironment,
    *,
    split_counts: dict[str, int],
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
            verify = None
            if theta.dtype == torch.complex64:
                apply, verify = centered_dmrg_actions(env, i)
            else:
                apply = effective_hamiltonian(env, i, 2)
            pair = lowest_ritz_pair(
                apply,
                theta,
                max_iterations=max_iterations,
                tolerance=local_tolerance,
                verify=verify,
                krylov_dim=krylov_dim,
            )
            del apply, verify, theta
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
    initial_state: str | MPSState = "random",
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.complex128,
    seed: int = 0,
    max_iterations: int = 64,
    local_tolerance: float = 1e-10,
    svd_driver: str = "gesvd",
    krylov_dim: int | None = None,
) -> DMRGResult:
    """Estimate a ground state of an open chain by two-site variational sweeps.

    Each sweep includes both directions. Convergence requires an absolute energy
    change within tolerance and every local residual within local_tolerance.
    Energy and variance use normalized complex128 contractions on the same
    device. For complex64 states the local basis and repeated operator
    applications use complex64, with complex128 environments and verification.
    On CUDA, svd_driver="gram_eigh_fp64" opts into a projected split using
    a double-precision Gram matrix. Small singular values can lose accuracy.
    The result reports the requested driver and actual split counts.
    Set krylov_dim to restart local solves with a bounded basis while
    keeping max_iterations as the total budget per solve.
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
    ):
        raise ValueError("DMRG requires CPU or CUDA and complex64 or complex128.")
    validate_krylov_dim(krylov_dim)
    if svd_driver not in ("gesvd", "gram_eigh_fp64"):
        raise ValueError("DMRG svd_driver must be gesvd or gram_eigh_fp64.")
    if svd_driver != "gesvd" and target.type != "cuda":
        raise ValueError("DMRG Gram factorization requires CUDA.")
    config = MPSConfig(max_bond=max_bond, cutoff=cutoff, svd_driver=svd_driver)
    if _balanced_forward(config):
        raise ValueError("Balanced splitting does not preserve the DMRG center.")
    like = torch.empty((), device=target, dtype=dtype)
    generator = torch.Generator(device=like.device).manual_seed(seed)
    terms = [(_coefficient(t.coefficient), t.ops) for t in hamiltonian.terms]
    # Accumulate environments and measure the original coefficients in double
    # precision. Single-precision solves cast only the centered local operator.
    cores, offset = local_mpo(terms, n_qubits, like.to(torch.complex128))
    state = _initialize(initial_state, n_qubits, config, like, generator)
    env = MPOEnvironment(state.tensors, cores)
    energies: list[float] = []
    residuals = []
    weights = []
    peak = state.max_bond
    split_counts: dict[str, int] = {}
    converged = False
    for sweep in range(max_sweeps):
        residual, discarded, bond = _sweep(
            state,
            env,
            split_counts=split_counts,
            krylov_dim=krylov_dim,
            perturb=generator if sweep == 0 else None,
            max_iterations=max_iterations,
            local_tolerance=local_tolerance,
        )
        # Exclude scalar offsets from both the Krylov problem and the stopping test.
        energy, norm_squared = local_energy_and_norm(state.tensors, cores)
        if not math.isfinite(energy + offset) or not math.isfinite(discarded):
            raise RuntimeError("Non-finite DMRG energy or discarded weight.")
        energies.append(energy)
        residuals.append(residual)
        weights.append(discarded)
        peak = max(peak, bond)
        if (
            sweep
            and abs(energy - energies[-2]) <= tolerance
            and residual <= local_tolerance
        ):
            converged = True
            break
    variance = _variance(state, cores, energies[-1]) / norm_squared
    if not math.isfinite(variance):
        raise RuntimeError("Non-finite DMRG variance.")
    return DMRGResult(
        state=state,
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
        initial_state="mps" if isinstance(initial_state, MPSState) else "random",
    )

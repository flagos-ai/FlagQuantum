"""Checkpoint bidirectional FP64 Heisenberg sweeps."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import time
from contextlib import ExitStack
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from benchmarks.runners.tn.dmrg_u1_checkpoint import Checkpoint
from benchmarks.runners.tn.dmrg_u1_window import _initial_state
from benchmarks.src.flagquantum_benchmarks.contract import write_json_atomic
from flagquantum.algorithms.many_body.spin import heisenberg_chain_hamiltonian
from flagquantum.simulation.mps import u1_mpo
from flagquantum.simulation.mps.dmrg import _coefficient, _sweep_blocks
from flagquantum.simulation.mps.u1_sharded import Mesh
from flagquantum.simulation.mps.u1_storage import SweepStorage


@torch.no_grad()
def run(
    root: Path,
    group: dist.ProcessGroup,
    device: str,
    bond: int,
    iterations: int,
    krylov_dim: int,
    resume: bool = False,
    until: int | None = None,
    sweeps: int = 1,
) -> dict[str, object]:
    like = torch.empty((), device=device, dtype=torch.float64)
    settings: dict[str, object] = dict(
        schema=1,
        model="heisenberg",
        bond=bond,
        device=device,
        world_size=dist.get_world_size(group),
        iterations=iterations,
        krylov_dim=krylov_dim,
        torch=str(torch.__version__),
    )
    mesh = Mesh(group, like, (settings, resume, until, sweeps, str(root)))
    if iterations < 1 or krylov_dim < 2 or sweeps < 1:
        raise ValueError("Invalid local solver budget")
    state = _initial_state(bond, device, torch.float64)
    state.config = replace(state.config, svd_driver="gram_eigh_fp64")
    n = state.n_qubits
    stride = 2 * (n - 1)
    total = sweeps * stride
    h = heisenberg_chain_hamiltonian(n)
    cores, offset = u1_mpo.compile_mpo(
        [(_coefficient(t.coefficient), t.ops) for t in h.terms], n
    )
    cores = [
        tuple(edge._replace(weight=edge.weight.real) for edge in core) for core in cores
    ]
    rng = torch.Generator(device=like.device).manual_seed(mesh.rank + 1)
    env = SweepStorage(state, cores, mesh, warm=not resume)
    cp = Checkpoint(root, env, rng, settings)
    with ExitStack() as handles:

        def acquire() -> None:
            lock = handles.enter_context((root / f"writer-{mesh.rank}.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not resume and (root / "latest.json").exists():
                raise FileExistsError("Use --resume or a fresh directory")

        cp.collective_io(acquire)
        if resume:
            cp.restore(total)
        start = cp.step
        if until is not None and not start < until <= total:
            raise ValueError("Expected a later absolute stop step within the sweep")
        begin = time.monotonic()

        def log(event: str, **fields: object) -> None:
            record = dict(
                event=event, rank=mesh.rank, time=time.time(), step=cp.step, **fields
            )
            with (root / f"rank-{mesh.rank}.jsonl").open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            if mesh.rank == 0:
                print(json.dumps(record), flush=True)

        cp.collective_io(lambda: log("resume" if resume else "start", total=total))

        def measure() -> None:
            energy, norm = env.local_energy_and_norm()
            if (
                not all(
                    math.isfinite(v)
                    for v in (energy + offset, norm, cp.residual, cp.loss)
                )
                or norm <= 0
            ):
                raise RuntimeError("Invalid sweep measurement")
            cp.history.append(
                dict(
                    energy=energy + offset,
                    norm_squared=norm,
                    max_residual=cp.residual,
                    discarded_weight=cp.loss,
                )
            )

        # Older single-sweep snapshots predate the persisted energy history.
        if start == stride and not cp.history:
            measure()

        def commit(step: int, i: int, residual: float, loss: float, peak: int) -> bool:
            cp.residual = max(cp.residual, residual)
            cp.loss = prior_loss + loss
            cp.peak = max(cp.peak, peak)
            if step == stride:
                measure()
            cp.save(base + step, i)
            cp.collective_io(
                lambda: log(
                    "committed",
                    sweep=base // stride + 1,
                    window=i,
                    direction="right" if step < n else "left",
                    iterations=cp.iterations[0],
                    measurement=cp.history[-1] if step == stride else None,
                    peak_bytes=(
                        torch.cuda.max_memory_allocated() if like.is_cuda else None
                    ),
                )
            )
            return cp.step == until

        while cp.step < total and cp.step != until:
            base, cursor = divmod(cp.step, stride)
            base *= stride
            if cursor == 0:
                cp.residual = cp.loss = 0.0
            prior_loss = cp.loss
            _sweep_blocks(
                state,
                env,
                solver="lanczos",
                max_iterations=iterations,
                krylov_dim=krylov_dim,
                perturb=rng if base == 0 else None,
                local_tolerance=1e-9,
                split_counts=cp.counts,
                iterations=cp.iterations,
                peaks=cp.peaks,
                mesh=mesh,
                start_step=cursor,
                progress=commit,
            )
        report = mesh.report()
        if cp.step % stride == 0:
            report.update(cp.history[-1])
        report.update(
            sweep_history=cp.history,
            converged=cp.step % stride == 0
            and len(cp.history) > 1
            and abs(cp.history[-1]["energy"] - cp.history[-2]["energy"]) <= 1e-8
            and cp.residual <= 1e-9,
        )
        report.update(
            runner="dmrg_u1_resume",
            schema="flagquantum.dmrg_u1_resume.v1",
            settings=settings,
            completed_steps=cp.step,
            start_step=start,
            total_steps=total,
            sweep_complete=cp.step == total,
            seconds=time.monotonic() - begin,
            iterations=cp.iterations[0],
            split_counts=cp.counts,
            peak_bond=cp.peak,
            max_residual=cp.residual,
            discarded_weight=cp.loss,
            distribution_semantics="sharded_across_ranks",
            scalability_claim_allowed=False,
            blockers=[
                "Fixed sweep budget without a final variance check",
                "Memory and communication cover this invocation only",
            ],
        )
        cp.collective_io(
            lambda: write_json_atomic(
                str(root / f"report-{start}-{mesh.rank}.json"), report
            )
        )
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--bond", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--krylov-dim", type=int, default=2)
    parser.add_argument("--until", type=int)
    parser.add_argument("--sweeps", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cuda = args.device == "cuda"
    if cuda:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(minutes=30))
    try:
        group = dist.group.WORLD
        assert group is not None
        run(
            args.output,
            group,
            args.device,
            args.bond,
            args.iterations,
            args.krylov_dim,
            args.resume,
            args.until,
            args.sweeps,
        )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

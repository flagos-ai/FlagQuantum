"""Alternating parameter updates on resident CUDA graph and NetworkState MPS plans."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import torch

import flagquantum as fq
from benchmarks.mps_dual_graph import DualGraph, configure
from benchmarks.mps_forward_parity import (
    DRIVERS,
    Case,
    cycle_stop,
    gate_digest,
    run_cuquantum,
    stamp,
)
from benchmarks.mps_frozen_inputs import trial_gates
from benchmarks.mps_roundoff import GRID, PAIRS
from benchmarks.mps_sharded_forward import _rank_identity
from benchmarks.mps_small_bonds import REPEATS
from flagquantum.simulation.mps.precision_guard import run_guarded_mps

# Frozen prefixes, with one exact and one truncating depth per width.
# The longest input uses the exact depth to bound validation and GPU time.
WIDE_PAIRS = tuple(
    (source, replace(source, depth=depth, cap=8))
    for source in (
        Case("brickwork", 24, 10, 13, 123),
        Case("brickwork", 32, 14, 32, 302),
        Case("brickwork", 48, 12, 16, 777),
        Case("brickwork", 64, 16, 64, 302),
        Case("brickwork", 512, 10, 16, 302),
    )
    for depth in ((5, 8) if source.wires < 512 else (5,))
)


# Separate cohort so existing cap-8 captures retain their identity.
CAP16_PAIRS = tuple(
    (source, replace(source, depth=depth, cap=16))
    for source, original in WIDE_PAIRS
    if original.depth == 8 and original.wires in (24, 32)
    for depth in (8, 9)
)


def variants(source, *, prefix=None):
    base = trial_gates(source)
    if prefix is not None:
        if (source, prefix) not in WIDE_PAIRS + CAP16_PAIRS:
            raise ValueError("Unexpected wide circuit prefix")
        n = source.wires
        stop = sum(n + (n - layer % 2) // 2 for layer in range(prefix.depth))
        if len(base) <= stop or base[stop][0] != (0,):
            raise ValueError("Incomplete brickwork layers")
        base = base[:stop]
    return base, [(w, m.conj_physical()) for w, m in base]


def control_spec(case, inputs):
    """Keep the diagnostic distinct from fixed-cap, zero-cutoff scores."""
    if case.family == "random":
        return dict(kind="absolute-floor", cutoff=1e-14, stop=None)
    stops = [cycle_stop(case, gates) for gates in inputs]
    if len(stops) != 2 or stops[0] is None or stops[0] != stops[1]:
        raise ValueError("Expected matching proven diagonal cycle prefixes")
    return dict(kind="cycle", cutoff=None, stop=stops[0])


def control_cases():
    from benchmarks.mps_frame_diagnostic import CASES

    pairs = tuple(pair for pair in PAIRS + GRID if pair[1].name in CASES)
    if tuple(c.name for _, c in pairs) != CASES:
        raise ValueError("Control coverage changed")
    return pairs


def network(stack, case, driver, operands, *, cutoff=None):
    from cuquantum import tensornet
    from cuquantum.tensornet.experimental import MPSConfig, NetworkState

    options = {"blocking": "auto"}
    execution = {}
    if hasattr(tensornet, "ExecutionCUDA"):
        execution["execution"] = tensornet.ExecutionCUDA(device_id=0)
    else:
        options["device_id"] = 0
    net = NetworkState(
        [2] * case.wires,
        dtype="complex128",
        config=MPSConfig(
            max_extent=case.cap,
            algorithm=driver,
            canonical_center=None,
            abs_cutoff=cutoff,
            rel_cutoff=None,
            discarded_weight_cutoff=None,
        ),
        options=tensornet.NetworkOptions(**options),
        **execution,
    )
    stack.callback(net.free)
    ids = [
        net.apply_tensor_operator(
            list(w), m, immutable=False, unitary=True, gradient=False
        )
        for w, m in operands
    ]
    return net, ids


def update(net, ids, operands):
    for i, (_, m) in zip(ids, operands, strict=True):
        net.update_tensor_operator(i, m, unitary=True)
    return net.compute_output_state()


def cycle_update(net, ids, operands, case, driver, stop):
    """Charge prefix refresh, handoff, suffix construction, solve and release."""
    prefix = update(net, ids, operands[:stop])
    sites = [
        x.reshape(1 if i == 0 else x.shape[0], 2, -1).clone()
        for i, x in enumerate(prefix)
    ]
    _, result = run_cuquantum(
        case,
        [(list(w), m) for w, m in operands[stop:]],
        driver,
        True,
        initial=sites,
        double=True,
    )
    return result


def drivers_for(gesvdr):
    return (*DRIVERS, "gesvdr") if gesvdr else DRIVERS


def methods(gesvdr):
    return ("graph", "guard", *drivers_for(gesvdr))


def schedule(gesvdr=False):
    order = methods(gesvdr)
    for j in range(REPEATS + 1):
        for variant in (0, 1):
            # With six methods a stride of two would never visit half the
            # positions for a given variant. Keep the old five-way rotation.
            start = j + 3 * variant if gesvdr else 2 * j + variant
            off = start % len(order)
            yield j, variant, order[off:] + order[:off]


@torch.no_grad()
def capture_case(
    folder,
    source,
    case,
    *,
    early_check=False,
    routed=False,
    retry_interval=1,
    controls=False,
    wide=False,
    cap16=False,
    native_library=None,
    screen_tails=False,
    gesvdr=False,
    parallel_retry=False,
    retry_invalid=False,
    refine_screened=False,
    retain_backoff_hint=False,
    group_bonds=False,
    shared_jacobi=False,
    sweep_peak=False,
    fuse_layout=False,
    parallel_compile=False,
    overlap_probe=False,
    preview_suffix=False,
):
    if fuse_layout and not shared_jacobi:
        raise ValueError("Fused layout requires shared Jacobi")
    if sweep_peak and not shared_jacobi:
        raise ValueError("Sweep peak requires shared Jacobi")
    if refine_screened and not preview_suffix:
        raise ValueError("Screened refinement requires preview")
    if retry_invalid and not preview_suffix:
        raise ValueError("Invalid split retry requires preview")
    if retain_backoff_hint and native_library is None:
        raise ValueError("Retaining a backoff hint requires a native library")
    if parallel_retry and native_library is None:
        raise ValueError("Parallel retry requires a native library")
    if preview_suffix and native_library is None:
        raise ValueError("Preview requires a native library")
    import cuquantum

    device = torch.device("cuda:0")
    inputs = variants(source, prefix=case if wide or cap16 else None)
    spec = control_spec(case, inputs) if controls else {}
    stop = spec.get("stop")
    network_case = replace(case, cap=4) if stop else case
    circuits = []
    ops = []
    for gates in inputs:
        circuit = fq.Circuit(case.wires, device=device, dtype=torch.complex128)
        operands = []
        for w, m in gates:
            a = m.to(device=device, dtype=torch.complex128).contiguous()
            circuit.any(*w, matrix=a, name="prebuilt")
            operands.append((w, a.reshape([2] * 2 * len(w))))
        circuits.append(circuit)
        ops.append(operands)
    drivers = drivers_for(gesvdr)
    records = []
    errors = {}
    builds = {}
    with ExitStack() as stack:
        nets = {}
        for k in ("graph", *drivers):
            try:
                t = stamp()
                if k == "graph":
                    factory = DualGraph
                    if native_library is not None:
                        from functools import partial

                        from flagquantum.simulation.mps.native_prefix import (
                            NativePrefixGraph,
                        )

                        factory = partial(
                            NativePrefixGraph,
                            library=native_library,
                            parallel_retry=parallel_retry,
                            retry_invalid=retry_invalid,
                            refine_screened=refine_screened,
                            retain_backoff_hint=retain_backoff_hint,
                            preview_suffix=preview_suffix,
                        )
                    graph = factory(
                        circuits[1],
                        case.cap,
                        group_bonds=group_bonds,
                        shared_jacobi=shared_jacobi,
                        sweep_peak=sweep_peak,
                        fuse_layout=fuse_layout,
                        parallel_compile=parallel_compile,
                        overlap_probe=overlap_probe,
                        screen_tails=screen_tails,
                        skip_rejected=retry_interval == 1,
                        retry_interval=retry_interval,
                        early_check=early_check,
                        routed=routed,
                    )
                else:
                    nets[k] = network(
                        stack, network_case, k, ops[1][:stop], cutoff=spec.get("cutoff")
                    )
                builds[k] = stamp() - t
            except (RuntimeError, ValueError, TypeError) as e:
                errors[k] = str(e)
        for j, v, order in schedule(gesvdr):
            for k in order:
                if k in errors:
                    continue
                try:
                    start = stamp()
                    if k in drivers:
                        out = (
                            cycle_update(*nets[k], ops[v], case, k, stop)
                            if stop
                            else update(*nets[k], ops[v])
                        )
                        elapsed = stamp() - start
                        sites = [
                            x.reshape(1 if i == 0 else x.shape[0], 2, -1).cpu()
                            for i, x in enumerate(out)
                        ]
                        report = None
                        del out
                    else:
                        state, r = (
                            graph(circuits[v])
                            if k == "graph"
                            else run_guarded_mps(
                                circuits[v], case.cap, framed=True, routed=routed
                            )
                        )
                        elapsed = stamp() - start
                        sites = [x[0].cpu() for x in state.tensors]
                        report = vars(r)
                        if k == "graph" and native_library is not None:
                            report["native"] = graph.native_report
                            if refine_screened:
                                report["refined"] = graph.refinement_report
                            if preview_suffix:
                                report["preview"] = graph.preview_report
                                report["prefix_errors"] = graph.prefix_errors
                        if k == "graph" and early_check:
                            report["suffix_pending"] = graph._graph is None
                        del state
                    records.append((j, v, k, elapsed, report, sites))
                except (RuntimeError, ValueError, ArithmeticError, TypeError) as e:
                    errors[k] = str(e)
    name = case.name
    path = folder / (name + ".pt")
    torch.save(
        dict(
            name=name,
            digests=[gate_digest(g) for g in inputs],
            records=records,
            errors=errors,
            builds=builds,
            control=spec,
            wide=wide,
            cap16=cap16,
            gesvdr=gesvdr,
            parallel_retry=parallel_retry,
            retry_invalid=retry_invalid,
            refine_screened=refine_screened,
            retain_backoff_hint=retain_backoff_hint,
            group_bonds=group_bonds,
            shared_jacobi=shared_jacobi,
            sweep_peak=sweep_peak,
            fuse_layout=fuse_layout,
            parallel_compile=parallel_compile,
            overlap_probe=overlap_probe,
            preview_suffix=preview_suffix,
            screen_tails=screen_tails,
            native=native_library is not None,
            retry_interval=retry_interval,
            early_check=early_check,
            routed=routed,
            checkpoint=graph._stop if "graph" not in errors else None,
            suffix_pending=graph._graph is None if "graph" not in errors else None,
        ),
        path,
    )
    return dict(
        name=name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        errors=errors,
        cuquantum=str(cuquantum.__version__),
        **_rank_identity(device),
    )


def capture(
    folder,
    *,
    early_check=False,
    routed=False,
    retry_interval=1,
    controls=False,
    wide=False,
    cap16=False,
    native_library=None,
    screen_tails=False,
    gesvdr=False,
    parallel_retry=False,
    retry_invalid=False,
    refine_screened=False,
    retain_backoff_hint=False,
    group_bonds=False,
    shared_jacobi=False,
    sweep_peak=False,
    fuse_layout=False,
    parallel_compile=False,
    overlap_probe=False,
    preview_suffix=False,
):
    if type(retry_interval) is not int or retry_interval < 1:
        raise ValueError("Expected positive retry interval")
    if fuse_layout and not shared_jacobi:
        raise ValueError("Fused layout requires shared Jacobi")
    if sweep_peak and not shared_jacobi:
        raise ValueError("Sweep peak requires shared Jacobi")
    if parallel_compile and not shared_jacobi:
        raise ValueError("Parallel compilation requires shared Jacobi")
    if (wide or cap16) and (controls or not gesvdr or (wide and cap16)):
        raise ValueError("Choose one wide suite with four fixed drivers")
    configure()
    os.environ.update(FQ_MPS_PRODUCT_SWAP_RANK="1", FQ_TRITON_MPS_JACOBI_DOUBLE="1")
    folder.mkdir()
    with (folder / "rows.jsonl").open("x") as f:
        cases = control_cases() if controls else PAIRS + GRID
        if wide or cap16:
            cases = CAP16_PAIRS if cap16 else WIDE_PAIRS
        for source, case in cases:
            row = capture_case(
                folder,
                source,
                case,
                early_check=early_check,
                routed=routed,
                retry_interval=retry_interval,
                controls=controls,
                wide=wide,
                cap16=cap16,
                native_library=native_library,
                gesvdr=gesvdr,
                parallel_retry=parallel_retry,
                retry_invalid=retry_invalid,
                refine_screened=refine_screened,
                retain_backoff_hint=retain_backoff_hint,
                group_bonds=group_bonds,
                shared_jacobi=shared_jacobi,
                sweep_peak=sweep_peak,
                fuse_layout=fuse_layout,
                parallel_compile=parallel_compile,
                overlap_probe=overlap_probe,
                preview_suffix=preview_suffix,
                screen_tails=screen_tails,
            )
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(case.name, row["errors"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--early-check", action="store_true")
    parser.add_argument("--routed", action="store_true")
    parser.add_argument("--retry-interval", type=int, default=1)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--native-library", type=Path)
    parser.add_argument("--screen-tails", action="store_true")
    parser.add_argument("--refine-screened", action="store_true")
    parser.add_argument("--retain-backoff-hint", action="store_true")
    parser.add_argument("--retry-invalid", action="store_true")
    parser.add_argument("--preview-suffix", action="store_true")
    parser.add_argument("--gesvdr", action="store_true")
    parser.add_argument("--overlap-probe", action="store_true")
    parser.add_argument("--parallel-retry", action="store_true")
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--cap16", action="store_true")
    parser.add_argument("--group-bonds", action="store_true")
    parser.add_argument("--fuse-layout", action="store_true")
    parser.add_argument("--sweep-peak", action="store_true")
    parser.add_argument("--shared-jacobi", action="store_true")
    parser.add_argument("--parallel-compile", action="store_true")
    args = parser.parse_args()
    capture(
        args.folder,
        early_check=args.early_check,
        routed=args.routed,
        retry_interval=args.retry_interval,
        controls=args.controls,
        wide=args.wide,
        cap16=args.cap16,
        native_library=args.native_library,
        gesvdr=args.gesvdr,
        parallel_retry=args.parallel_retry,
        retry_invalid=args.retry_invalid,
        refine_screened=args.refine_screened,
        retain_backoff_hint=args.retain_backoff_hint,
        group_bonds=args.group_bonds,
        shared_jacobi=args.shared_jacobi,
        sweep_peak=args.sweep_peak,
        fuse_layout=args.fuse_layout,
        parallel_compile=args.parallel_compile,
        overlap_probe=args.overlap_probe,
        preview_suffix=args.preview_suffix,
        screen_tails=args.screen_tails,
    )

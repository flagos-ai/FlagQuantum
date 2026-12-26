"""Strict complete-forward distributed complex64 probe for main78 + tf32x3.

Both arms are FlagQuantum origin/main 78d3b76e. The candidate changes only the
existing _window_sum tl.dot precision from ieee to tf32x3 in chain_cut.py.
The fixture, correctness checks, output semantics, and timing region are frozen.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import socket
import statistics
import sys
import time
from datetime import timedelta
from pathlib import Path

import flagquantum as fq
import torch
import torch.distributed as dist

from flagquantum.runtime.executors.statevector import gather_distributed_statevector
from flagquantum.runtime.executors.statevector.forward_sweep import (
    _ShardedForwardSweep,
)
from monitor import Monitor


ROOT = Path(__file__).resolve().parent
SUITE = "suite"
FIXTURE = "suite-v1.json"
FIXTURE_SHA256 = "be932057480138c537f12b3c0bd77c722d26a3d5cc7dcf4b88e51e0ae8ab5025"
SCHEMA = "flagquantum-complex64-tf32x3-main78-v1"
PROBE_SHA256 = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
TIMING_PROTOCOL = {
    "id": "complex64-tf32x3-main78-v1",
    "state_dtype": "complex64",
    "input_preparation_inside_timed_region": False,
    "pre_timed_setup": [
        "fresh sweep and fresh empty rank shard",
        "dist.barrier",
        "torch.cuda.synchronize",
    ],
    "timed_region": [
        "timed_sweep.run() including full output write and completion ordering",
        "torch.cuda.synchronize",
    ],
    "auxiliary_end_event_inside_timed_region": False,
    "per_iteration_full_output_reverification": True,
    "host_timer": "time.perf_counter_ns",
}
DTYPE = torch.complex64
ACCURACY = 1e-5
LOCAL = int(os.environ["LOCAL_RANK"])
SIZE = int(os.environ["LOCAL_WORLD_SIZE"])
WORLD = int(os.environ["WORLD_SIZE"])
RANK = int(os.environ["RANK"])
INDEX = int(os.environ["CARDS"].split(",")[LOCAL])
DEVICE = torch.device("cuda", LOCAL)
WARMUPS = int(os.environ.get("WARMUPS", "8"))
REPETITIONS = int(os.environ.get("REPETITIONS", "30"))
CORRECTNESS = os.environ.get("CORRECTNESS", "1") == "1"
PROFILE = os.environ.get("PROFILE", "0") == "1"
MONITOR = Monitor()
torch.cuda.set_device(DEVICE)
assert "A800" in torch.cuda.get_device_name()
assert SIZE == 8 and WORLD in (8, 16)
dist.init_process_group("nccl", device_id=DEVICE, timeout=timedelta(hours=2))


def load_fixture() -> dict[str, object]:
    raw = (ROOT / FIXTURE).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == FIXTURE_SHA256
    data = json.loads(raw)
    assert data["dtype"] == "complex64"
    for key, entry in data["circuits"].items():
        gates = entry["gates"]
        digest = hashlib.sha256(
            json.dumps(gates, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        assert digest == entry["sha256"], key
    return data


FIXTURE_DATA = load_fixture()
CASE_MAP = {case["id"]: case for case in FIXTURE_DATA["cases"]}
if "CASES" in os.environ:
    CASES = tuple(item for item in os.environ["CASES"].split(",") if item)
else:
    CASES = tuple(
        case["id"] for case in FIXTURE_DATA["cases"] if case["gpus"] == WORLD
    )
EXPECT_MODES = dict(
    item.split("=", 1)
    for item in os.environ.get("EXPECT_MODES", "").split(",")
    if item
)
ARM_VARIANT = os.environ.get("ARM_VARIANT", "")
REQUIRE_WRITER_CONFIG = os.environ.get("REQUIRE_WRITER_CONFIG", "0") == "1"
REQUIRE_FAST_REPLAY = os.environ.get("REQUIRE_FAST_REPLAY", "0") == "1"
EXPECTED_SHORT_WRITER_CONFIG = {
    "row_major": True,
    "fp64": False,
    "tile_rows": 1,
    "tile_cols": 256,
    "num_warps": 1,
    "grid_divisor": 256,
}
EXPECTED_RUNTIME_SHA256_BY_ARM = {'baseline': {'chain_cut': '999d3db8fd119287a5eaa6e92d03e3d200972f1f9c19d81b1cce45d316e6b998',
              'product_graph': '7fe76cc8329712de7d33d8650cd3a78fd373d53b613a10dc6a52eb2d95e74592',
              'product': 'bcdbbf0c1d6aef2c6745372e838ab82dc0ebbbb3cc0031cc6a5b85f8e25f65a6',
              'layers': 'a05d19dd61ebb76e6541dbb104869a32dd40b6837cbe3bf670daf1fa821df98a',
              'forward_sweep': '00519ed9fe17f3746f504c4c246f82abcdb45705588229656ed496f3947bd4fc',
              'sweep_result': 'f30d7b1b98e37858e5dcc700aee24d240e5df44ae4688edea3a64a67acf0cbe2',
              'layer_pair': '4119b184ba389b451724ba0f184ad0d9b399cc026c60c75413255a15a4a59b7f',
              'sharding_execution': 'b45c7602c79554cc45296a033c102d5858d3bf3229e1d71060a67390fcc388e2',
              'pytorch': 'a9529d08bbb1b4b6c9035892cbb8bfdeb9f1239845071659e600e74cb0e035bf'},
 'candidate': {'chain_cut': '4b5c1b3cb4dddbdd7dcecd5707022fa9140a95a4020071ab785a886901cf8bc4',
               'product_graph': '7fe76cc8329712de7d33d8650cd3a78fd373d53b613a10dc6a52eb2d95e74592',
               'product': 'bcdbbf0c1d6aef2c6745372e838ab82dc0ebbbb3cc0031cc6a5b85f8e25f65a6',
               'layers': 'a05d19dd61ebb76e6541dbb104869a32dd40b6837cbe3bf670daf1fa821df98a',
               'forward_sweep': '00519ed9fe17f3746f504c4c246f82abcdb45705588229656ed496f3947bd4fc',
               'sweep_result': 'f30d7b1b98e37858e5dcc700aee24d240e5df44ae4688edea3a64a67acf0cbe2',
               'layer_pair': '4119b184ba389b451724ba0f184ad0d9b399cc026c60c75413255a15a4a59b7f',
               'sharding_execution': 'b45c7602c79554cc45296a033c102d5858d3bf3229e1d71060a67390fcc388e2',
               'pytorch': 'a9529d08bbb1b4b6c9035892cbb8bfdeb9f1239845071659e600e74cb0e035bf'}}
assert ARM_VARIANT in EXPECTED_RUNTIME_SHA256_BY_ARM, ARM_VARIANT
EXPECTED_RUNTIME_SHA256 = EXPECTED_RUNTIME_SHA256_BY_ARM[ARM_VARIANT]


def case_record(name: str) -> dict[str, object]:
    if name in CASE_MAP:
        case = CASE_MAP[name]
    else:
        circuit_key = name
        declared_gpus = WORLD
        if circuit_key not in FIXTURE_DATA["circuits"]:
            for suffix in ("-8", "-16"):
                candidate = name.removesuffix(suffix)
                if name.endswith(suffix) and candidate in FIXTURE_DATA["circuits"]:
                    circuit_key = candidate
                    declared_gpus = int(suffix[1:])
                    break
        if circuit_key not in FIXTURE_DATA["circuits"]:
            raise KeyError(f"unknown case {name}")
        assert declared_gpus == WORLD, (
            f"{name} declares {declared_gpus} GPUs but WORLD_SIZE={WORLD}"
        )
        suffix = circuit_key.rsplit("-", 1)[-1]
        case = {
            "id": name,
            "circuit": circuit_key,
            "name": circuit_key.rsplit("-", 1)[0],
            "n": int(suffix),
            "gpus": declared_gpus,
        }
    assert int(case["gpus"]) == WORLD or name not in CASE_MAP, (
        f"{name} declares {case['gpus']} GPUs but WORLD_SIZE={WORLD}"
    )
    return case


def build(case: dict[str, object]) -> fq.Circuit:
    gates = FIXTURE_DATA["circuits"][case["circuit"]]["gates"]
    circuit = fq.Circuit(int(case["n"]), device=DEVICE, dtype=DTYPE)
    for op, wires, params in gates:
        circuit.gate(op, wires, **params)
    assert [
        [gate.name, list(gate.wires), dict(gate.params)]
        for gate in circuit.to_ir().instructions
    ] == gates
    return circuit


def guard() -> None:
    info = [None] * WORLD
    dist.all_gather_object(info, (socket.gethostname(), INDEX, MONITOR()[INDEX]))
    assert len(set(info)) == WORLD
    assert len({row[0] for row in info}) == WORLD // SIZE
    assert all(row[2] == 1 for row in info), (
        "NVML compute-process guard requires exactly one process per GPU, got "
        f"{[(row[0], row[1], row[2]) for row in info]}"
    )


@torch.no_grad()
def make_sweep(circuit: fq.Circuit) -> _ShardedForwardSweep:
    return _ShardedForwardSweep(
        circuit,
        device=DEVICE,
        dtype=DTYPE,
        local_world_size=SIZE,
    )


def mode_of(sweep: _ShardedForwardSweep) -> str:
    return (
        "product"
        if sweep.product_plan is not None
        else "chain"
        if sweep.chain_directions
        else "none"
    )


def exchange_record(sweep: _ShardedForwardSweep) -> dict[str, object]:
    last = getattr(sweep, "last_exchange", None)
    record: dict[str, object] = {
        "persistent_plan": sweep.persistent_plan is not None,
        "last_exchange": type(last).__name__,
    }
    if WORLD > 1:
        from flagquantum.runtime.executors.statevector.sharding.communication.hierarchical import (
            HierarchicalExchange,
            configured_intra_dtype,
            hierarchical_cross_dtype,
            hierarchical_dynamic_int8,
        )

        dynamic = bool(hierarchical_dynamic_int8(sweep))
        cross = hierarchical_cross_dtype(sweep)
        intra = configured_intra_dtype() if dynamic else sweep.dtype
        record.update(
            {
                "expected_dynamic_int8": dynamic,
                "expected_cross_dtype": str(cross),
                "expected_intra_dtype": str(intra),
            }
        )
        assert not dynamic, "dynamic int8 would change the comparison semantics"
        assert cross == DTYPE and intra == DTYPE
        if isinstance(last, HierarchicalExchange):
            record.update(
                {
                    "hierarchical_state_dtype": str(last.state_dtype),
                    "hierarchical_cross_dtype": str(last.cross_dtype),
                    "hierarchical_intra_dtype": str(last.intra_dtype),
                    "hierarchical_dynamic_int8": bool(last.dynamic_int8),
                }
            )
            assert last.state_dtype == DTYPE
            assert last.cross_dtype == DTYPE
            assert last.intra_dtype == DTYPE
            assert not last.dynamic_int8
    return record


def plan_record(sweep: _ShardedForwardSweep) -> dict[str, object]:
    plan = sweep.product_plan
    return {
        "auto_layout": bool(sweep.auto_layout),
        "chain_directions": len(sweep.chain_directions),
        "product_plan": None
        if plan is None
        else {
            "split": int(plan.split),
            "paths": int(plan.paths),
            "tail": int(plan.tail),
            "complex_path": bool(plan.complex_path),
            "steps": len(plan.steps),
        },
        "full_cut": bool(getattr(sweep, "full_cut", False)),
        "cut_graph": bool(getattr(sweep, "cut_graph", False)),
        "cut_fusion": bool(getattr(sweep, "cut_fusion", False)),
        "cut_vector_write": bool(getattr(sweep, "cut_vector_write", False)),
        "product_init": bool(getattr(sweep, "product_init", False)),
        "pair_layers": bool(getattr(sweep, "pair_layers", False)),
        "wide_rotations": bool(getattr(sweep, "wide_rotations", False)),
        "window_sectors": bool(getattr(sweep, "window_sectors", False)),
        "streaming_store": bool(getattr(sweep, "streaming_store", False)),
        "compact_columns": bool(getattr(sweep, "compact_columns", False)),
        "packed_complex": bool(getattr(sweep, "packed_complex", False)),
        "fuse_complex": bool(getattr(sweep, "fuse_complex", False)),
        "origin_workspace": bool(getattr(sweep, "origin_workspace", False)),
        "local_end": bool(getattr(sweep, "local_end", False)),
        "logical_to_physical": list(sweep.logical_to_physical),
        "plan_world_size": int(sweep.plan.world_size),
        "plan_local_world_size": int(sweep.plan.local_world_size),
        "local_compilation": bool(getattr(sweep, "local_compilation", False)),
    }


def env_record() -> dict[str, str]:
    return {
        key: value
        for key, value in sorted(os.environ.items())
        if key.startswith("FQ_STATEVECTOR_")
    }


def runtime_source_record() -> dict[str, dict[str, str]]:
    """Bind result metadata to the source files actually imported."""
    modules = {
        "chain_cut": "flagquantum.simulation.kernels.triton.statevector.sharding.chain_cut",
        "product_graph": "flagquantum.runtime.executors.statevector.sharding.execution.product_graph",
        "product": "flagquantum.runtime.executors.statevector.sharding.execution.product",
        "layers": "flagquantum.runtime.executors.statevector.sharding.execution.layers",
        "forward_sweep": "flagquantum.runtime.executors.statevector.forward_sweep",
        "sweep_result": "flagquantum.runtime.executors.statevector.sweep_result",
        "layer_pair": "flagquantum.simulation.kernels.triton.statevector.sharding.layer_pair",
        "sharding_execution": "flagquantum.simulation.statevector.triton.sharding_execution",
        "pytorch": "flagquantum.compute.local.pytorch",
    }
    record: dict[str, dict[str, str]] = {}
    for label, module_name in modules.items():
        module = sys.modules.get(module_name)
        if module is None:
            module = importlib.import_module(module_name)
        source = Path(module.__file__).resolve()
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        expected = EXPECTED_RUNTIME_SHA256[label]
        assert digest == expected, (label, str(source), digest, expected)
        record[label] = {
            "module": module_name,
            "path": str(source),
            "sha256": digest,
        }
    assert set(record) == set(EXPECTED_RUNTIME_SHA256)
    return record


def install_writer_trace():
    """Trace actual Triton writer launches without modifying source files."""
    module_name = (
        "flagquantum.simulation.kernels.triton.statevector.sharding.chain_cut"
    )
    module = sys.modules.get(module_name)
    if module is None:
        module = importlib.import_module(module_name)
    original_short = getattr(module, "_write_short", None)
    original_pairs = getattr(module, "_write_short_pairs", None)
    counters = {
        "_write_short_defined": original_short is not None,
        "_write_short_calls": 0,
        "_write_short_configs": [],
        "_write_short_pairs_defined": original_pairs is not None,
        "_write_short_pairs_calls": 0,
    }

    def normalize_grid(grid):
        if isinstance(grid, (tuple, list)):
            return [int(item) for item in grid]
        try:
            return [int(grid)]
        except (TypeError, ValueError):
            return [str(grid)]

    def short_config(args, kwargs, grid):
        def pick(index, kwarg, default):
            if kwarg in kwargs:
                return kwargs[kwarg]
            if len(args) > index:
                return args[index]
            return default

        row_major = bool(pick(9, "row_major", False))
        streaming = bool(pick(10, "streaming", False))
        fp64 = bool(pick(11, "fp64", False))
        tile_rows = int(pick(12, "tile_rows", 8))
        tile_cols = int(pick(13, "tile_cols", 64))
        return {
            "grid": normalize_grid(grid),
            "m": int(args[4]) if len(args) > 4 else None,
            "n": int(args[5]) if len(args) > 5 else None,
            "world": int(args[6]) if len(args) > 6 else None,
            "paths": int(args[7]) if len(args) > 7 else None,
            "indirect": bool(pick(8, "indirect", False)),
            "row_major": row_major,
            "streaming": streaming,
            "fp64": fp64,
            "tile_rows": tile_rows,
            "tile_cols": tile_cols,
            "num_warps": kwargs.get("num_warps", "default"),
        }

    class _LaunchProxy:
        def __init__(self, target, counter_name):
            self.target = target
            self.counter_name = counter_name

        def __getitem__(self, grid):
            launch = self.target[grid]

            def traced_launch(*args, **kwargs):
                counters[self.counter_name] += 1
                if self.counter_name == "_write_short_calls":
                    counters["_write_short_configs"].append(
                        short_config(args, kwargs, grid)
                    )
                return launch(*args, **kwargs)

            return traced_launch

    if original_short is not None:
        module._write_short = _LaunchProxy(original_short, "_write_short_calls")
    if original_pairs is not None:
        module._write_short_pairs = _LaunchProxy(
            original_pairs, "_write_short_pairs_calls"
        )

    def restore() -> None:
        if original_short is not None:
            module._write_short = original_short
        if original_pairs is not None:
            module._write_short_pairs = original_pairs

    return counters, restore


def install_fast_replay_trace():
    """Count candidate fast cut-replay hits outside the timed region."""
    module_name = (
        "flagquantum.runtime.executors.statevector.sharding.execution.product_graph"
    )
    module = sys.modules.get(module_name)
    if module is None:
        module = importlib.import_module(module_name)
    cls = getattr(module, "_FastCutReplay", None)
    counters = {
        "_fast_cut_replay_class_defined": cls is not None,
        "_fast_cut_replay_calls": 0,
        "_fast_cut_replay_hits": 0,
        "_fast_cut_replay_misses": 0,
    }
    original_run = None
    if cls is not None:
        original_run = cls.run

        def traced_run(self, sweep):
            counters["_fast_cut_replay_calls"] += 1
            result = original_run(self, sweep)
            if result is None:
                counters["_fast_cut_replay_misses"] += 1
            else:
                counters["_fast_cut_replay_hits"] += 1
            return result

        cls.run = traced_run

    def restore() -> None:
        if cls is not None and original_run is not None:
            cls.run = original_run

    return counters, restore


@torch.no_grad()
def check(case_name: str) -> None:
    case = case_record(case_name)
    n = int(case["n"])
    guard()
    dist.barrier()
    circuit = build(case)
    validation_sweep = make_sweep(circuit)
    planned = plan_record(validation_sweep)
    local_runtime_sources = runtime_source_record()
    local_runtime_signature = {
        label: entry["sha256"] for label, entry in local_runtime_sources.items()
    }
    runtime_signatures = [None] * WORLD
    dist.all_gather_object(runtime_signatures, local_runtime_signature)
    assert all(signature == runtime_signatures[0] for signature in runtime_signatures)
    planned["runtime_sources"] = local_runtime_sources
    planned["runtime_source_all_ranks_match"] = True
    exchange = exchange_record(validation_sweep)
    actual_mode = mode_of(validation_sweep)
    if case_name in EXPECT_MODES:
        assert actual_mode == EXPECT_MODES[case_name], (
            actual_mode,
            EXPECT_MODES[case_name],
            planned,
        )
    assert validation_sweep.dtype == DTYPE
    writer_trace, restore_writers = install_writer_trace()
    try:
        validation_output = validation_sweep.run()
        torch.cuda.synchronize()
    finally:
        restore_writers()
    writer_trace_all_ranks = [None] * WORLD
    dist.all_gather_object(writer_trace_all_ranks, writer_trace)
    short_config_counts: dict[str, int] = {}
    for item in writer_trace_all_ranks:
        for config in item.get("_write_short_configs", []):
            key = json.dumps(config, sort_keys=True)
            short_config_counts[key] = short_config_counts.get(key, 0) + 1
    short_configs = [
        {**json.loads(key), "count": count}
        for key, count in sorted(short_config_counts.items())
    ]
    expected = EXPECTED_SHORT_WRITER_CONFIG
    expected_writer_config_seen = any(
        config["row_major"] == expected["row_major"]
        and config["fp64"] == expected["fp64"]
        and config["tile_rows"] == expected["tile_rows"]
        and config["tile_cols"] == expected["tile_cols"]
        and config["num_warps"] == expected["num_warps"]
        and config["m"] is not None
        and config["n"] is not None
        and config["grid"]
        == [config["m"] * config["n"] // expected["grid_divisor"]]
        for config in short_configs
    )
    planned["writer_dispatch_trace"] = {
        "ranks": writer_trace_all_ranks,
        "_write_short_calls_total": sum(
            int(item["_write_short_calls"]) for item in writer_trace_all_ranks
        ),
        "_write_short_configs": short_configs,
        "expected_writer_config": expected,
        "expected_writer_config_seen": expected_writer_config_seen,
        "_write_short_pairs_calls_total": sum(
            int(item["_write_short_pairs_calls"]) for item in writer_trace_all_ranks
        ),
        "_write_short_pairs_defined_on_any_rank": any(
            bool(item["_write_short_pairs_defined"]) for item in writer_trace_all_ranks
        ),
    }
    assert planned["writer_dispatch_trace"]["_write_short_pairs_calls_total"] == 0
    if REQUIRE_WRITER_CONFIG:
        assert expected_writer_config_seen, planned["writer_dispatch_trace"]
    assert validation_output.shard_state.amplitudes.dtype == DTYPE
    planned["captured_graph"] = validation_sweep.layers.factor_graph is not None
    planned["cut_replays"] = int(validation_sweep.layers.cut_replays)
    planned["paired_stages"] = len(validation_sweep.layers.paired_stages or ())
    planned["dispatch"] = validation_sweep.kernel_dispatch_evidence.summary()
    validation_shard = validation_output.shard_state.amplitudes.clone()
    validation_bytes = int(validation_output.communication_bytes)
    validation_count = int(validation_output.communication_count)

    metrics: dict[str, object] = {}
    if CORRECTNESS:
        gathered = gather_distributed_statevector(validation_output)
        vector = gathered.state.flatten()
        assert vector.dtype == DTYPE and vector.numel() == 1 << n
        if RANK == 0:
            with torch.no_grad():
                reference = circuit.state(refresh=True).flatten()
            assert reference.dtype == DTYPE
            delta = vector - reference
            rel_l2 = float(delta.norm()) / float(reference.norm())
            norm = float(vector.norm())
            max_abs = float(delta.abs().max())
            passed = max(rel_l2, abs(norm - 1.0), max_abs) < ACCURACY
            metrics = {
                "relative_l2": rel_l2,
                "max_abs": max_abs,
                "norm": norm,
                "correctness_passed": passed,
                "gather_bytes_per_rank": int(gathered.gather_bytes_per_rank),
                "reference_dtype": str(reference.dtype),
            }
            del reference, delta
        metrics_box = [metrics if RANK == 0 else None]
        dist.broadcast_object_list(metrics_box, src=0)
        metrics = metrics_box[0]
        assert metrics is not None and metrics["correctness_passed"], metrics
        del vector, gathered

    # A second sweep with a distinct live shard checks graph replay pointer
    # rebinding before timing.
    rebind_sweep = make_sweep(circuit)
    rebind_output = rebind_sweep.run()
    torch.cuda.synchronize()
    assert (
        rebind_output.shard_state.amplitudes.data_ptr()
        != validation_output.shard_state.amplitudes.data_ptr()
    )
    torch.testing.assert_close(
        rebind_output.shard_state.amplitudes, validation_shard, rtol=0, atol=0
    )
    del rebind_output, rebind_sweep, validation_output

    # Each warmup and the measured call receive fresh shards. Prepared kernels
    # and captured graphs remain reusable in the process-local layer cache.
    for _ in range(WARMUPS):
        warmup = make_sweep(circuit)
        warmup.run()
        torch.cuda.synchronize()
        del warmup

    # Record whether the candidate's already-bound steady-state replay handled
    # one additional warmed sweep. This instrumentation stays outside timing.
    replay_probe = make_sweep(circuit)
    fast_trace, restore_fast = install_fast_replay_trace()
    try:
        replay_probe.run()
        torch.cuda.synchronize()
    finally:
        restore_fast()
    fast_trace_all_ranks = [None] * WORLD
    dist.all_gather_object(fast_trace_all_ranks, fast_trace)
    fast_trace_summary = {
        "ranks": fast_trace_all_ranks,
        "_fast_cut_replay_calls_total": sum(
            int(item["_fast_cut_replay_calls"]) for item in fast_trace_all_ranks
        ),
        "_fast_cut_replay_hits_total": sum(
            int(item["_fast_cut_replay_hits"]) for item in fast_trace_all_ranks
        ),
        "_fast_cut_replay_misses_total": sum(
            int(item["_fast_cut_replay_misses"]) for item in fast_trace_all_ranks
        ),
        "_fast_cut_replay_class_defined_on_any_rank": any(
            bool(item["_fast_cut_replay_class_defined"])
            for item in fast_trace_all_ranks
        ),
    }
    planned["fast_replay_trace"] = fast_trace_summary
    if REQUIRE_FAST_REPLAY:
        assert fast_trace_summary["_fast_cut_replay_hits_total"] > 0, (
            fast_trace_summary
        )
        assert fast_trace_summary["_fast_cut_replay_misses_total"] == 0, (
            fast_trace_summary
        )
    del replay_probe

    rank_elapsed_us: list[list[float]] = [[] for _ in range(WORLD)]
    rank_dispatch_us: list[list[float]] = [[] for _ in range(WORLD)]
    rank_event_us: list[list[float]] = [[] for _ in range(WORLD)]
    rank_make_us: list[list[float]] = [[] for _ in range(WORLD)]
    rank_run_us: list[list[float]] = [[] for _ in range(WORLD)]
    timed_summary: dict[str, object] = {}
    for _ in range(REPETITIONS):
        construct_start = time.perf_counter_ns()
        timed_sweep = make_sweep(circuit)
        construct_end = time.perf_counter_ns()
        assert mode_of(timed_sweep) == actual_mode
        if _ == 0:
            timed_fast_cut_replay_bound = (
                getattr(timed_sweep, "_fast_cut_replay", None) is not None
            )
        dist.barrier()
        torch.cuda.synchronize()
        if PROFILE and RANK == 0:
            torch.cuda.cudart().cudaProfilerStart()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        start = time.perf_counter_ns()
        output = timed_sweep.run()
        dispatched = time.perf_counter_ns()
        torch.cuda.synchronize()
        elapsed = time.perf_counter_ns() - start
        end_event.record()
        end_event.synchronize()
        event_us = float(start_event.elapsed_time(end_event)) * 1000.0
        if PROFILE and RANK == 0:
            torch.cuda.cudart().cudaProfilerStop()
        rank_make_us[RANK].append((construct_end - construct_start) / 1000)
        rank_run_us[RANK].append((dispatched - start) / 1000)
        rank_dispatch_us[RANK].append((dispatched - start) / 1000)
        rank_event_us[RANK].append(event_us)
        rank_elapsed_us[RANK].append(elapsed / 1000)
        dist.barrier()

        # A fresh output allocation also validates pointer rebinding for graph
        # replay on complex64 kernels.
        torch.testing.assert_close(
            output.shard_state.amplitudes, validation_shard, rtol=0, atol=0
        )
        timed_summary = {
            "timed_captured_graph": timed_sweep.layers.factor_graph is not None,
            "timed_cut_replays": int(timed_sweep.layers.cut_replays),
            "timed_paired_stages": len(timed_sweep.layers.paired_stages or ()),
            "timed_fast_cut_replay_bound": bool(
                timed_fast_cut_replay_bound
            ),
            "timed_dispatch": timed_sweep.kernel_dispatch_evidence.summary(),
        }
        del output, timed_sweep

    gathered_lists = [None] * WORLD
    for payload in (
        rank_elapsed_us,
        rank_dispatch_us,
        rank_event_us,
        rank_make_us,
        rank_run_us,
    ):
        dist.all_gather_object(gathered_lists, payload[RANK])
        payload[:] = gathered_lists

    elapsed_per_rank = [statistics.median(samples) for samples in rank_elapsed_us]
    dispatch_per_rank = [
        statistics.median(samples) for samples in rank_dispatch_us
    ]
    event_per_rank = [statistics.median(samples) for samples in rank_event_us]
    make_per_rank = [statistics.median(samples) for samples in rank_make_us]
    run_per_rank = [statistics.median(samples) for samples in rank_run_us]
    elapsed_us = max(elapsed_per_rank)
    iteration_elapsed_us = [
        max(rank_elapsed_us[rank][iteration] for rank in range(WORLD))
        for iteration in range(REPETITIONS)
    ]
    iteration_dispatch_us = [
        max(rank_dispatch_us[rank][iteration] for rank in range(WORLD))
        for iteration in range(REPETITIONS)
    ]
    iteration_event_us = [
        max(rank_event_us[rank][iteration] for rank in range(WORLD))
        for iteration in range(REPETITIONS)
    ]
    guard()
    if RANK == 0:
        record = {
            "schema": SCHEMA,
            "probe_sha256": PROBE_SHA256,
            "timing_protocol": TIMING_PROTOCOL,
            "case": case_name,
            "circuit": case["circuit"],
            "suite": SUITE,
            "fixture": FIXTURE,
            "fixture_sha256": FIXTURE_SHA256,
            "n": n,
            "world": WORLD,
            "local_world_size": SIZE,
            "dtype": str(DTYPE),
            "mode": actual_mode,
            "planned": planned,
            "exchange": exchange,
            "environment": env_record(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "device": torch.cuda.get_device_name(),
            "communication_bytes": validation_bytes,
            "communication_count": validation_count,
            "warmups": WARMUPS,
            "repetitions": REPETITIONS,
            "single_elapsed_us": elapsed_us,
            "median_rank_elapsed_us": statistics.median(elapsed_per_rank),
            "min_rank_elapsed_us": min(elapsed_per_rank),
            "max_rank_elapsed_us": elapsed_us,
            "slowest_rank": elapsed_per_rank.index(elapsed_us),
            "rank_medians_us": elapsed_per_rank,
            "median_dispatch_us": statistics.median(dispatch_per_rank),
            "min_dispatch_us": min(dispatch_per_rank),
            "max_dispatch_us": max(dispatch_per_rank),
            "dispatch_rank_medians_us": dispatch_per_rank,
            "median_event_us": statistics.median(event_per_rank),
            "min_event_us": min(event_per_rank),
            "max_event_us": max(event_per_rank),
            "event_rank_medians_us": event_per_rank,
            "make_rank_medians_us": make_per_rank,
            "run_rank_medians_us": run_per_rank,
            "median_make_us": statistics.median(make_per_rank),
            "max_make_us": max(make_per_rank),
            "median_run_us": statistics.median(run_per_rank),
            "max_run_us": max(run_per_rank),
            "iteration_elapsed_us": iteration_elapsed_us,
            "iteration_dispatch_us": iteration_dispatch_us,
            "iteration_event_us": iteration_event_us,
            **timed_summary,
            **metrics,
        }
        print(json.dumps(record, sort_keys=True), flush=True)


def main() -> None:
    try:
        for case_name in CASES:
            check(case_name)
    finally:
        MONITOR.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

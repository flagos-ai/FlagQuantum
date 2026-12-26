"""Verify dependency-free path-search workers and their safe fallback."""

from __future__ import annotations

import os
import pickle

import pytest
import torch

from flagquantum.simulation.tensor_network.models import (
    TensorNetworkContractionPlan,
    TensorNetworkNode,
)
from flagquantum.simulation.tensor_network.triton import (
    _binary_search,
    _search_worker_pool,
    path_search,
)

pytestmark = pytest.mark.unit

MASKS = (10, 5, 19, 0, 28)
INCUMBENT = ((0, 1), (0, 1), (0, 1), (0, 1))
CANDIDATE = ((0, 2), (2, 3), (0, 2), (0, 1))


class _OneByteReader:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = len(self._payload)
        take = min(size, 1)
        chunk = self._payload[:take]
        self._payload = self._payload[take:]
        return chunk


@pytest.fixture(autouse=True)
def _clean_search_workers() -> None:
    _binary_search._close_worker_pool()
    yield
    _binary_search._close_worker_pool()


def _chain_masks(count: int) -> tuple[int, ...]:
    masks = [0] * count
    for index in range(count - 1):
        bit = 1 << index
        masks[index] |= bit
        masks[index + 1] |= bit
    return tuple(masks)


def _speculative_plan() -> TensorNetworkContractionPlan:
    nodes = [
        TensorNetworkNode(torch.empty(4), (index,), f"node-{index}")
        for index in range(127)
    ]
    nodes.append(TensorNetworkNode(torch.empty(1 << 16), (127,), "large"))
    return TensorNetworkContractionPlan(
        n_qubits=0,
        bsz=1,
        nodes=tuple(nodes),
        output_labels=(),
        path=(),
    )


def _use_two_worker_speculation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(path_search, "BINARY_SEARCH_WORKERS", 2)
    monkeypatch.setattr(path_search, "BINARY_SEARCH_TRIALS", 2)
    monkeypatch.setattr(path_search, "BINARY_SEARCH_EARLY_STOP_TRIALS", 0)


def _trial_rows(
    masks: tuple[int, ...],
    seeds: tuple[int, ...],
) -> list[
    tuple[
        int,
        tuple[tuple[int, int], ...],
        tuple[int, int, int],
        tuple[tuple[int, int], ...],
        tuple[int, int, int],
    ]
]:
    state = path_search._prepare_binary_search(masks)
    return [
        _binary_search._trial_result(
            masks,
            state,
            seed,
            refine=True,
            pool_size=4,
            min_rotation_peak_elements=1,
        )
        for seed in seeds
    ]


def test_worker_messages_reassemble_short_pipe_reads() -> None:
    message = ("ack", tuple(range(257)))
    reader = _OneByteReader(pickle.dumps(message, protocol=5))

    assert _search_worker_pool._read_message(reader) == message  # type: ignore[arg-type]


def test_parallel_search_matches_exact_serial_rows_and_reuses_pool() -> None:
    masks = _chain_masks(10)
    state = path_search._prepare_binary_search(masks)
    seeds = tuple(range(24))
    serial = _trial_rows(masks, seeds)

    parallel = _binary_search.run_parallel_trials(
        masks,
        state,
        seeds,
        refine=True,
        pool_size=4,
        min_rotation_peak_elements=1,
        workers=2,
    )
    assert parallel == serial
    pool = _binary_search._WORKER_POOL
    assert pool is not None
    pids = [process.pid for process in pool.processes]

    repeated = _binary_search.run_parallel_trials(
        masks,
        state,
        seeds,
        refine=True,
        pool_size=4,
        min_rotation_peak_elements=1,
        workers=2,
    )
    assert repeated == serial
    assert _binary_search._WORKER_POOL is pool
    assert [process.pid for process in pool.processes] == pids
    assert pool._state_send_count == 1
    assert pool._run_send_count == 2


def test_worker_accepts_queued_followup_jobs_before_state_ack() -> None:
    masks = _chain_masks(10)
    state = path_search._prepare_binary_search(masks)
    state_tuple = (
        state.owner0,
        state.owner1,
        state.sizes,
        state.heap,
        state.node_bits,
        state.below,
        state.powers,
    )
    pool = _binary_search._WorkerPool(1)
    pool.ready()
    process = pool.processes[0]
    assert process.stdin is not None and process.stdout is not None

    pool._write_message(
        process,
        pickle.dumps(("state", 7, masks, state_tuple), protocol=5),
    )
    for seed in (3, 5):
        _binary_search._WorkerPool._write_message(
            process,
            pickle.dumps(("run_one", 7, seed, True, 4, 1), protocol=5),
        )

    assert _search_worker_pool._read_message(process.stdout) == ("ack", 7)
    assert _search_worker_pool._read_message(
        process.stdout
    ) == _binary_search._trial_result(
        masks,
        state,
        3,
        refine=True,
        pool_size=4,
        min_rotation_peak_elements=1,
    )
    assert _search_worker_pool._read_message(
        process.stdout
    ) == _binary_search._trial_result(
        masks,
        state,
        5,
        refine=True,
        pool_size=4,
        min_rotation_peak_elements=1,
    )


def test_worker_pool_refreshes_cached_state_when_inputs_change() -> None:
    masks = _chain_masks(10)
    state = path_search._prepare_binary_search(masks)
    seeds = tuple(range(8))
    kwargs = {
        "refine": True,
        "pool_size": 4,
        "min_rotation_peak_elements": 1,
        "workers": 2,
    }
    first = _binary_search.run_parallel_trials(masks, state, seeds, **kwargs)
    assert first == _trial_rows(masks, seeds)
    pool = _binary_search._WORKER_POOL
    assert pool is not None
    assert pool._state_send_count == 1
    assert pool._run_send_count == 1

    second_masks = _chain_masks(11)
    second_state = path_search._prepare_binary_search(second_masks)
    second = _binary_search.run_parallel_trials(
        second_masks,
        second_state,
        seeds,
        **kwargs,
    )
    assert second == _trial_rows(second_masks, seeds)
    assert _binary_search._WORKER_POOL is pool
    assert pool._state_send_count == 2
    assert pool._run_send_count == 2

    repeated = _binary_search.run_parallel_trials(
        second_masks,
        second_state,
        seeds,
        **kwargs,
    )
    assert repeated == second
    assert pool._state_send_count == 2
    assert pool._run_send_count == 3


def test_prewarmed_workers_finish_handshake_and_are_reused() -> None:
    assert _binary_search.prewarm_worker_pool(2)
    pool = _binary_search._WORKER_POOL
    assert pool is not None
    assert not pool._ready

    masks = _chain_masks(10)
    state = path_search._prepare_binary_search(masks)
    seeds = tuple(range(8))
    rows = _binary_search.run_parallel_trials(
        masks,
        state,
        seeds,
        refine=True,
        pool_size=4,
        min_rotation_peak_elements=1,
        workers=2,
    )
    assert rows == _trial_rows(masks, seeds)
    assert pool._ready
    assert _binary_search._WORKER_POOL is pool


def test_rejected_speculative_prewarm_closes_all_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_two_worker_speculation(monkeypatch)
    plan = _speculative_plan()
    token = path_search.prewarm_binary_search_from_plan(plan)
    assert token is not None
    assert _binary_search._WORKER_POOL is token
    processes = tuple(token.processes)

    assert path_search.finish_binary_search_prewarm(plan, (), token) is False
    assert _binary_search._WORKER_POOL is None
    assert all(process.poll() is not None for process in processes)
    assert all(
        stream is None or stream.closed
        for process in processes
        for stream in (process.stdin, process.stdout)
    )


def test_speculative_prewarm_leaves_existing_pool_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_two_worker_speculation(monkeypatch)
    plan = _speculative_plan()
    existing = _binary_search._prewarm_new_worker_pool(2)
    assert existing is not None
    pids = [process.pid for process in existing.processes]

    token = path_search.prewarm_binary_search_from_plan(plan)
    assert token is None
    assert _binary_search._WORKER_POOL is existing
    assert path_search.finish_binary_search_prewarm(plan, (), token) is False
    assert _binary_search._WORKER_POOL is existing
    assert [process.pid for process in existing.processes] == pids
    assert all(process.poll() is None for process in existing.processes)


def test_accepted_speculative_prewarm_is_kept_and_reused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_two_worker_speculation(monkeypatch)
    plan = _speculative_plan()
    monkeypatch.setattr(
        path_search, "_binary_search_prewarm_eligible", lambda plan, path: True
    )
    token = path_search.prewarm_binary_search_from_plan(plan)
    assert token is not None
    assert _binary_search._WORKER_POOL is token
    pids = [process.pid for process in token.processes]

    assert path_search.finish_binary_search_prewarm(plan, (), token) is True
    assert _binary_search._WORKER_POOL is token

    masks = _chain_masks(10)
    state = path_search._prepare_binary_search(masks)
    seeds = tuple(range(8))
    rows = _binary_search.run_parallel_trials(
        masks,
        state,
        seeds,
        refine=True,
        pool_size=4,
        min_rotation_peak_elements=1,
        workers=2,
    )
    assert rows == _trial_rows(masks, seeds)
    assert _binary_search._WORKER_POOL is token
    assert token._ready
    assert [process.pid for process in token.processes] == pids


def test_stale_prewarm_token_cannot_close_replacement_pool() -> None:
    first = _binary_search._prewarm_new_worker_pool(2)
    assert first is not None
    first_processes = tuple(first.processes)
    _binary_search._close_worker_pool()
    assert _binary_search._WORKER_POOL is None
    replacement = _binary_search._prewarm_new_worker_pool(2)
    assert replacement is not None
    assert replacement is not first

    plan = _speculative_plan()
    assert path_search.finish_binary_search_prewarm(plan, (), first) is False
    assert _binary_search._WORKER_POOL is replacement
    assert all(process.poll() is None for process in replacement.processes)
    assert all(process.poll() is not None for process in first_processes)


def test_search_workers_do_not_call_python_fork_and_close_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if hasattr(os, "fork"):
        monkeypatch.setattr(os, "fork", pytest.fail)
    masks = _chain_masks(10)
    state = path_search._prepare_binary_search(masks)
    rows = _binary_search.run_parallel_trials(
        masks,
        state,
        tuple(range(8)),
        refine=True,
        pool_size=4,
        min_rotation_peak_elements=1,
        workers=2,
    )
    assert rows is not None
    pool = _binary_search._WORKER_POOL
    assert pool is not None
    processes = tuple(pool.processes)
    _binary_search._close_worker_pool()
    assert _binary_search._WORKER_POOL is None
    assert all(process.poll() is not None for process in processes)
    assert all(
        stream is None or stream.closed
        for process in processes
        for stream in (process.stdin, process.stdout)
    )


def test_dead_worker_falls_back_without_leaving_processes() -> None:
    masks = _chain_masks(10)
    state = path_search._prepare_binary_search(masks)
    seeds = tuple(range(8))
    kwargs = {
        "refine": True,
        "pool_size": 4,
        "min_rotation_peak_elements": 1,
        "workers": 2,
    }
    first = _binary_search.run_parallel_trials(masks, state, seeds, **kwargs)
    assert first is not None
    pool = _binary_search._WORKER_POOL
    assert pool is not None
    pool.processes[0].kill()
    pool.processes[0].wait(timeout=2)

    failed = _binary_search.run_parallel_trials(masks, state, seeds, **kwargs)
    assert failed is None
    assert _binary_search._WORKER_POOL is None
    assert all(process.poll() is not None for process in pool.processes)

    recovered = _binary_search.run_parallel_trials(masks, state, seeds, **kwargs)
    assert recovered == first


def test_worker_generation_mismatch_falls_back_to_serial() -> None:
    masks = _chain_masks(10)
    state = path_search._prepare_binary_search(masks)
    seeds = tuple(range(8))
    kwargs = {
        "refine": True,
        "pool_size": 4,
        "min_rotation_peak_elements": 1,
        "workers": 2,
    }
    assert _binary_search.prewarm_worker_pool(2)
    pool = _binary_search._WORKER_POOL
    assert pool is not None
    # Finish both handshakes up front so the first batch reaches worker 0 even
    # when its sibling would otherwise finish every small trial on its own.
    pool.ready()
    first = _binary_search.run_parallel_trials(masks, state, seeds, **kwargs)
    assert first is not None
    assert _binary_search._WORKER_POOL is pool
    process = pool.processes[0]
    assert process.stdin is not None and process.stdout is not None
    state_tuple = (
        state.owner0,
        state.owner1,
        state.sizes,
        state.heap,
        state.node_bits,
        state.below,
        state.powers,
    )
    _binary_search._WorkerPool._write_message(
        process,
        pickle.dumps(("state", 99, masks, state_tuple), protocol=5),
    )
    assert _search_worker_pool._read_message(process.stdout) == ("ack", 99)

    failed = _binary_search.run_parallel_trials(masks, state, seeds, **kwargs)
    assert failed is None
    assert _binary_search._WORKER_POOL is None
    assert all(worker.poll() is not None for worker in pool.processes)

    recovered = _binary_search.run_parallel_trials(masks, state, seeds, **kwargs)
    assert recovered == first


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
def test_forked_child_abandons_inherited_worker_pipes() -> None:
    masks = _chain_masks(10)
    state = path_search._prepare_binary_search(masks)
    seeds = tuple(range(8))
    kwargs = {
        "refine": True,
        "pool_size": 4,
        "min_rotation_peak_elements": 1,
        "workers": 2,
    }
    rows = _binary_search.run_parallel_trials(masks, state, seeds, **kwargs)
    assert rows is not None
    pool = _binary_search._WORKER_POOL
    assert pool is not None
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read_fd)
        try:
            abandoned = _binary_search._WORKER_POOL is None and all(
                stream is None or stream.closed
                for process in pool.processes
                for stream in (process.stdin, process.stdout)
            )
            os.write(write_fd, b"1" if abandoned else b"0")
        finally:
            os._exit(0)
    os.close(write_fd)
    _, status = os.waitpid(pid, 0)
    report = os.read(read_fd, 1)
    os.close(read_fd)
    assert os.waitstatus_to_exitcode(status) == 0
    assert report == b"1"

    # The parent retains a usable pool after the child drops its references.
    assert _binary_search.run_parallel_trials(masks, state, seeds, **kwargs) == rows


def test_adaptive_parallel_search_stages_seeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    incumbent_cost = path_search._path_cost(MASKS, INCUMBENT)
    candidate_cost = path_search._path_cost(MASKS, CANDIDATE)
    batches: list[tuple[int, ...]] = []

    def rows_for(
        seeds: tuple[int, ...],
        *,
        include_candidate: bool,
    ):
        rows = []
        for seed in seeds:
            if include_candidate and seed == 5:
                path = CANDIDATE
                cost = candidate_cost
            else:
                path = INCUMBENT
                cost = incumbent_cost
            rows.append((seed, path, cost, path, cost))
        return rows

    def unchanged(_masks, _state, seeds, **_kwargs):
        batches.append(tuple(seeds))
        return rows_for(seeds, include_candidate=False)

    monkeypatch.setattr(path_search, "BINARY_SEARCH_TRIALS", 64)
    monkeypatch.setattr(path_search, "BINARY_SEARCH_EARLY_STOP_TRIALS", 24)
    monkeypatch.setattr(path_search, "BINARY_SEARCH_PARALLEL_MIN_NODES", 1)
    monkeypatch.setattr(path_search, "BINARY_SEARCH_PARALLEL_MIN_TRIALS", 16)
    monkeypatch.setattr(path_search, "BINARY_SEARCH_WORKERS", 2)
    monkeypatch.setattr(path_search, "run_parallel_trials", unchanged)
    monkeypatch.setattr(
        path_search,
        "_select_search_masks",
        lambda _masks, path: (path, "quality_greedy"),
    )

    result, changed = path_search._search_cached.__wrapped__(MASKS, INCUMBENT, False)
    assert result == INCUMBENT
    assert not changed
    assert batches == [tuple(range(24))]

    batches.clear()
    calls = 0

    def improved(_masks, _state, seeds, **_kwargs):
        nonlocal calls
        batches.append(tuple(seeds))
        calls += 1
        return rows_for(seeds, include_candidate=calls == 1)

    monkeypatch.setattr(path_search, "run_parallel_trials", improved)
    result, changed = path_search._search_cached.__wrapped__(MASKS, INCUMBENT, False)
    assert result == CANDIDATE
    assert changed
    assert batches == [tuple(range(24)), tuple(range(24, 64))]


def test_parallel_protocol_failure_falls_back_to_serial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(path_search, "BINARY_SEARCH_TRIALS", 16)
    monkeypatch.setattr(path_search, "BINARY_SEARCH_EARLY_STOP_TRIALS", 24)
    monkeypatch.setattr(path_search, "BINARY_SEARCH_PARALLEL_MIN_NODES", 1)
    monkeypatch.setattr(path_search, "BINARY_SEARCH_PARALLEL_MIN_TRIALS", 16)
    monkeypatch.setattr(path_search, "BINARY_SEARCH_WORKERS", 2)
    monkeypatch.setattr(
        path_search,
        "_select_search_masks",
        lambda _masks, path: (path, "quality_greedy"),
    )
    expected = path_search._search_cached.__wrapped__(MASKS, INCUMBENT, False)

    monkeypatch.setattr(path_search, "run_parallel_trials", lambda *_a, **_k: None)
    actual = path_search._search_cached.__wrapped__(MASKS, INCUMBENT, False)
    assert actual == expected


@pytest.mark.parametrize("patched_name", ["_randomized_binary_path", "_refine_masks"])
def test_monkeypatch_stays_on_serial_reference_path(
    monkeypatch: pytest.MonkeyPatch,
    patched_name: str,
) -> None:
    original = getattr(path_search, patched_name)

    def wrapper(*args, **kwargs):
        return original(*args, **kwargs)

    monkeypatch.setattr(path_search, "BINARY_SEARCH_TRIALS", 16)
    monkeypatch.setattr(path_search, "BINARY_SEARCH_EARLY_STOP_TRIALS", 24)
    monkeypatch.setattr(path_search, "BINARY_SEARCH_PARALLEL_MIN_NODES", 1)
    monkeypatch.setattr(path_search, "BINARY_SEARCH_PARALLEL_MIN_TRIALS", 16)
    monkeypatch.setattr(path_search, "BINARY_SEARCH_WORKERS", 2)
    monkeypatch.setattr(path_search, patched_name, wrapper)
    monkeypatch.setattr(
        path_search,
        "run_parallel_trials",
        pytest.fail,
    )
    monkeypatch.setattr(
        path_search,
        "_select_search_masks",
        lambda _masks, path: (path, "quality_greedy"),
    )

    result, changed = path_search._search_cached.__wrapped__(MASKS, INCUMBENT, False)
    assert result in (INCUMBENT, CANDIDATE)
    assert isinstance(changed, bool)

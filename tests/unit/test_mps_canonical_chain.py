"""Correctness and rejection checks for checked local canonical chains."""

from types import SimpleNamespace

import pytest
import torch

from flagquantum.runtime.executors.mps import canonicalization as sweep
from flagquantum.runtime.executors.mps.p2p_transport import (
    TorchDistributedMPSTensorTransport,
)
from flagquantum.simulation.mps import canonical_chain as chain
from flagquantum.simulation.mps.canonical_chain import ChainFactorization
from flagquantum.simulation.mps.canonicalization import (
    absorb_left_canonical_transfer,
    absorb_right_canonical_transfer,
    factor_left_canonical_site,
    factor_right_canonical_site,
    local_mixed_canonical_residual,
    mps_center_norms,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("length", [2, 5, 8])
@torch.no_grad()
def test_prefix_chain_matches_sequential_qr(right: bool, length: int) -> None:
    generator = torch.Generator().manual_seed(58)
    sites = [
        (
            torch.randn(1, 8, 2, 8, dtype=torch.complex64, generator=generator) / 12
        ).conj()
        for _ in range(length)
    ]

    valid, canonical, transfer = chain._prefix_chain(sites, right=right)

    assert bool(valid)
    expected_transfer = None
    for site, actual in zip(sites, canonical.split(1, dim=0), strict=True):
        matrix = site.to(torch.complex128)
        if right:
            if expected_transfer is not None:
                matrix = absorb_right_canonical_transfer(matrix, expected_transfer)
            expected_transfer, reference = factor_right_canonical_site(matrix)
        else:
            if expected_transfer is not None:
                matrix = absorb_left_canonical_transfer(expected_transfer, matrix)
            reference, expected_transfer = factor_left_canonical_site(matrix)
        torch.testing.assert_close(
            actual.to(torch.complex128),
            reference,
            atol=2e-6,
            rtol=2e-5,
        )
    assert expected_transfer is not None
    torch.testing.assert_close(
        transfer.to(torch.complex128),
        expected_transfer,
        atol=2e-6,
        rtol=2e-5,
    )


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("bad", [0.0, float("nan"), float("inf")])
def test_bad_site_rejects_entire_chain(right: bool, bad: float) -> None:
    first = torch.randn(1, 8, 2, 8, dtype=torch.complex64)
    before = first.clone()

    result = chain._factor_chain([first, torch.full_like(first, bad)], right=right)

    assert result is None
    torch.testing.assert_close(first, before, atol=0, rtol=0)


def test_bad_triangular_solve_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    solve = torch.linalg.solve_triangular
    monkeypatch.setattr(
        torch.linalg,
        "solve_triangular",
        lambda *args, **kwargs: -solve(*args, **kwargs),
    )
    site = torch.randn(1, 8, 2, 8, dtype=torch.complex64)

    assert chain._factor_chain([site, site], right=False) is None


def test_single_nonfinite_entry_rejects_chain() -> None:
    first = torch.randn(1, 8, 2, 8, dtype=torch.complex64)
    first[0, 0, 0, 0] = float("inf")

    assert chain._factor_chain([first, torch.randn_like(first)], right=False) is None


def test_supported_entry_requires_cuda_and_exact_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FQ_MPS_CHAIN_QR", "1")
    sites = [torch.randn(1, 64, 2, 64, dtype=torch.complex64) for _ in range(2)]

    assert chain.try_canonical_chain(sites, right=False) is None


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("reject", [False, True])
def test_local_steps_group_runs_after_incoming_edge(
    right: bool,
    reject: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local_tensors = {wire: torch.zeros(1, 64, 2, 64) for wire in range(1, 11)}
    state = SimpleNamespace(local_tensors=local_tensors)
    attempts: list[tuple[int, bool]] = []

    def attempt(sites: list[torch.Tensor], *, right: bool) -> ChainFactorization | None:
        attempts.append((len(sites), right))
        if reject:
            return None
        return ChainFactorization(
            tuple(sites),
            torch.eye(64, dtype=torch.complex64),
            12_345,
        )

    monkeypatch.setattr(sweep, "try_canonical_chain", attempt)
    order = range(12, 0, -1) if right else range(13)

    steps = list(sweep._local_steps(state, order, right=right, grouped=True))

    assert attempts == [(8, right), (2, right)]
    ready = [(wire, item is not None) for wire, item, _ in steps]
    if reject:
        assert [wire for wire, _, _ in steps] == list(order)
        assert all(item is None for _, item, _ in steps)
    else:
        expected_wires = [12, 11, 3, 1] if right else [0, 8, 10, 11, 12]
        assert [wire for wire, _, _ in steps] == expected_wires
        assert ready == (
            [(12, False), (11, False), (3, True), (1, True)]
            if right
            else [(0, False), (8, True), (10, True), (11, False), (12, False)]
        )
        assert all(extra in (0, 12_345) for _, _, extra in steps)


@torch.no_grad()
def test_grouped_local_sweep_preserves_canonical_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = torch.Generator().manual_seed(302)
    local = {
        0: torch.randn(1, 64, 2, 64, dtype=torch.complex64, generator=generator) / 12,
        1: torch.randn(1, 64, 2, 64, dtype=torch.complex64, generator=generator) / 12,
        2: torch.randn(1, 64, 2, 64, dtype=torch.complex64, generator=generator) / 12,
        3: torch.randn(1, 64, 2, 64, dtype=torch.complex64, generator=generator) / 12,
        4: torch.randn(1, 64, 2, 2, dtype=torch.complex64, generator=generator) / 12,
    }
    state = SimpleNamespace(
        local_tensors=local,
        rank=0,
        n_qubits=5,
        ownership=(tuple(range(5)),),
        owner=lambda wire: 0,
    )
    baseline = {wire: tensor.clone() for wire, tensor in local.items()}
    baseline_state = SimpleNamespace(
        local_tensors=baseline,
        rank=0,
        n_qubits=5,
        ownership=(tuple(range(5)),),
        owner=lambda wire: 0,
    )
    transport = TorchDistributedMPSTensorTransport()
    for wire, ready, _extra in sweep._local_steps(
        baseline_state,
        range(4),
        right=False,
        grouped=False,
    ):
        sweep._left_step(
            baseline_state,
            wire,
            transport=transport,
            ready=ready,
        )
    expected_norms = mps_center_norms(baseline[4])
    attempts = []

    def grouped_factor(
        sites: list[torch.Tensor], *, right: bool
    ) -> ChainFactorization | None:
        attempts.append(len(sites))
        return chain._factor_chain(sites, right=right)

    monkeypatch.setattr(
        sweep,
        "try_canonical_chain",
        grouped_factor,
    )

    for wire, ready, _extra in sweep._local_steps(
        state,
        range(4),
        right=False,
        grouped=True,
    ):
        sweep._left_step(state, wire, transport=transport, ready=ready)

    assert attempts == [4]
    torch.testing.assert_close(
        mps_center_norms(local[4]),
        expected_norms,
        atol=2e-6,
        rtol=2e-5,
    )
    assert float(local_mixed_canonical_residual(local, 4)) < 2e-5
    torch.testing.assert_close(local[4], baseline[4], atol=3e-5, rtol=3e-5)


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("bond", sorted(chain.ALIGNMENT_LIMIT))
@pytest.mark.parametrize("singular", [False, True])
@pytest.mark.parametrize("square_gauges", [False, True])
@torch.no_grad()
def test_alignment_segment_sends_one_checked_transfer(
    right: bool,
    bond: int,
    singular: bool,
    square_gauges: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run an entire shard between an incoming gauge and a remote projection."""
    rng = torch.Generator().manual_seed(291)

    def sample() -> torch.Tensor:
        return (
            torch.randn(1, bond, 2, bond, dtype=torch.complex64, generator=rng)
            / (2 * bond) ** 0.5
        )

    local = {wire: sample() for wire in range(10, 18)}
    if singular:
        local[12].zero_()
    incoming = sample()[:, :, 0, :].unsqueeze(-1)
    ownership = (tuple(range(10)), tuple(local), tuple(range(18, 28)))
    results = []
    factor = sweep.try_alignment_segment

    def checked(sites, *, right):
        result = factor(sites, right=right)
        results.append(result is not None)
        return result

    monkeypatch.setattr(sweep, "try_alignment_segment", checked)

    def run(width):
        sent = []

        def receive(*, src, reference):
            assert src == (2 if right else 0)
            return incoming

        def send(value, *, dst):
            assert dst == (0 if right else 2)
            sent.append(value)

        state = SimpleNamespace(
            local_tensors=local.copy(),
            ownership=ownership,
            rank=1,
            owner=lambda wire: 0 if wire < 10 else 2 if wire >= 18 else 1,
        )
        plan = sweep._TruncationSweep(
            28, bond, SimpleNamespace(receive=receive, send=send)
        )
        plan.bonds = [min(2**i, 2 ** (28 - i), bond) for i in range(29)]
        plan.first, plan.last = 9, 18
        plan.square_gauges = square_gauges
        plan.segment = width
        plan.prepare(state, 8 if right else 18)
        assert plan.messages == 2 and len(sent) == 1
        return state.local_tensors, sent[0].squeeze(-1)

    expected, reference = run(0)
    actual, transfer = run(bond)
    assert results == [not singular]
    if singular:
        torch.testing.assert_close(transfer, reference)
        for wire in local:
            torch.testing.assert_close(actual[wire], expected[wire])
    else:
        # The outgoing QR phase can differ. Compare the outgoing Gram matrix.
        def gram(value):
            return value @ value.mH if right else value.mH @ value

        torch.testing.assert_close(
            gram(transfer), gram(reference), atol=2e-5, rtol=2e-5
        )
        assert float(local_mixed_canonical_residual(actual, 8 if right else 18)) < 2e-5


@pytest.mark.parametrize("bond", sorted(chain.ALIGNMENT_LIMIT))
def test_alignment_segment_bounds_and_policy(bond: int) -> None:
    site = torch.zeros(1, bond, 2, bond, dtype=torch.complex64)
    with torch.no_grad():
        assert chain.alignment_width(site, bond) == 0
    for sites in (
        [site] * 5,
        [site] * (chain.ALIGNMENT_LIMIT[bond] + 1),
        [site] * 7 + [site[..., :1]],
        [site] * 7 + [site.to(torch.complex128)],
        [site] * 7 + [site.clone().requires_grad_()],
    ):
        assert chain.try_alignment_segment(sites, right=False) is None


@torch.no_grad()
def test_alignment_default_respects_device_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site = SimpleNamespace(
        is_cuda=True, device=torch.device("cuda"), dtype=torch.complex64
    )
    keys = ("FQ_MPS_CHAIN_QR", "FQ_MPS_AUTO", "FQ_MPS_SVD_DRIVER")
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    module = SimpleNamespace(get_device_name=lambda device: "NVIDIA A100-SXM4-40GB")
    monkeypatch.setattr(chain, "cuda_stream_is_capturing", lambda device: False)
    monkeypatch.setattr(torch, "get_device_module", lambda device: module)
    assert chain.alignment_width(site, 64) == 64
    assert chain.alignment_width(site, 128) == 128
    for width, limit in chain.ALIGNMENT_LIMIT.items():
        assert chain.alignment_width(site, width) == width
        assert limit * width**2 * 2 * 8 <= 8 * 1024**2
    assert chain.alignment_width(site, 512) == 0
    for key in keys:
        monkeypatch.setenv(key, "0")
        assert chain.alignment_width(site, 64) == 0
        monkeypatch.delenv(key)
    module.get_device_name = lambda device: "other"
    assert chain.alignment_width(site, 64) == 0


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("singular", [False, True])
@torch.no_grad()
def test_final_center_segment_after_boundary_receive(
    right: bool, singular: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare the final center and local isometries after a remote transfer."""
    rng = torch.Generator().manual_seed(515)
    bond = 64
    local = {
        i: torch.randn(1, bond, 2, bond, dtype=torch.complex64, generator=rng) / 12
        for i in range(8, 16)
    }
    if singular:
        local[11].zero_()
    incoming = torch.randn(1, bond, bond, 1, dtype=torch.complex64, generator=rng) / 8
    target = 8 if right else 15
    ownership = (tuple(range(8)), tuple(local), tuple(range(16, 24)))

    def receive(*, src, reference):
        assert src == (2 if right else 0)
        return incoming

    transport = SimpleNamespace(receive=receive)
    monkeypatch.setattr(sweep, "_collect_metrics", lambda *args: args[-3:])

    def run(width):
        state = SimpleNamespace(
            n_qubits=24,
            local_tensors=local.copy(),
            ownership=ownership,
            rank=1,
            world_size=3,
            owner=lambda i: i // 8,
        )
        plan = sweep._TruncationSweep(24, bond, transport)
        plan.first, plan.last = (8, 16) if right else (7, 15)
        plan.segment = width
        metrics = sweep.canonicalize_rank_owned_mps(
            state, center=target, truncation_sweep=plan, transport=transport
        )
        return state.local_tensors, metrics

    baseline, ordinary = run(0)
    actual, checked = run(bond)
    assert (
        ordinary[:2] == checked[:2] == (1, incoming.numel() * incoming.element_size())
    )
    if singular:
        assert ordinary == checked
    else:
        assert checked[2] > ordinary[2]
    for i in local:
        torch.testing.assert_close(actual[i], baseline[i], atol=3e-5, rtol=3e-5)
    assert float(local_mixed_canonical_residual(actual, target)) < 2e-5


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("singular", [False, True])
@torch.no_grad()
def test_alignment_rebalances_short_tail_with_local_fallback(
    right: bool, singular: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A remote transfer must follow both blocks, including a rejected second block."""
    bond = 128
    count = chain.ALIGNMENT_LIMIT[bond] + 1
    rng = torch.Generator().manual_seed(731)
    wires = list(range(1, count + 1))
    if right:
        wires.reverse()
    local = {
        i: torch.randn(1, bond, 2, bond, dtype=torch.complex64, generator=rng) / 16
        for i in wires
    }
    if singular:
        local[wires[-3]].zero_()
    sizes = []

    def checked(sites, *, right):
        result = chain.try_alignment_segment(sites, right=right)
        sizes.append((len(sites), result is not None))
        return result

    monkeypatch.setattr(sweep, "try_alignment_segment", checked)
    sent = []
    state = SimpleNamespace(
        local_tensors=local.copy(),
        rank=1,
        owner=lambda wire: 1 if wire in local else (0 if right else 2),
    )
    transport = SimpleNamespace(send=lambda value, dst: sent.append(value.squeeze(-1)))
    step = sweep._right_step if right else sweep._left_step
    for wire, ready, _ in sweep._local_steps(
        state,
        range(count, 0, -1) if right else range(1, count + 1),
        right=right,
        grouped=True,
        segment=bond,
    ):
        step(state, wire, transport=transport, ready=ready, normalize_phase=False)
    assert sizes == [(11, True), (6, not singular)]
    assert len(sent) == 1
    assert (
        float(
            local_mixed_canonical_residual(
                state.local_tensors, 0 if right else count + 1
            )
        )
        < 2e-5
    )

    # Contract against a product basis without materializing the full state.
    def contract(sites):
        value = torch.eye(bond, dtype=torch.complex128)
        for i in sorted(sites):
            value = value @ sites[i][0, :, i % 2, :].to(torch.complex128)
        return value

    transfer = sent[0][0].to(torch.complex128)
    result = contract(state.local_tensors)
    result = transfer @ result if right else result @ transfer
    torch.testing.assert_close(result, contract(local), atol=1e-8, rtol=2e-5)


@pytest.mark.parametrize("limit", sorted(set(chain.ALIGNMENT_LIMIT.values())))
def test_alignment_chunk_avoids_unnecessary_serial_sites(limit: int) -> None:
    minimum = chain.MIN_ALIGNMENT_SITES
    assert sweep._alignment_chunk(0, limit) == 0
    for length in range(1, 257):
        remaining = length
        chunks = []
        while remaining:
            take = sweep._alignment_chunk(remaining, limit)
            assert 0 < take <= min(remaining, limit)
            chunks.append(take)
            remaining -= take
        assert len(chunks) == (length + limit - 1) // limit
        if length >= minimum * len(chunks):
            assert min(chunks) >= minimum
        else:
            assert chunks[:-1] == [limit] * (len(chunks) - 1)

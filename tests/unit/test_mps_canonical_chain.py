"""Correctness and rejection checks for grouped inward canonicalization."""

from types import SimpleNamespace

import pytest
import torch

from flagquantum.runtime.executors.mps import canonicalization as sweep
from flagquantum.simulation.mps import canonical_chain as chain
from flagquantum.simulation.mps.canonicalization import (
    absorb_left_canonical_transfer,
    absorb_right_canonical_transfer,
    factor_left_canonical_site,
    factor_right_canonical_site,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("length", [2, 8])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
@torch.no_grad()
def test_chain_matches_positive_diagonal_qr(
    right: bool, length: int, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    generator = torch.Generator().manual_seed(302)
    sites = [
        (torch.randn(1, 64, 2, 64, dtype=torch.complex64, generator=generator) / 12).to(
            device
        )
        for _ in range(length)
    ]
    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "1")
    if device == "cuda":
        result = chain.try_canonical_chain(sites, right=right)
    else:
        assert chain.try_canonical_chain(sites, right=right) is None
        result = chain._factor_chain(sites, right=right)
    assert result is not None
    canonical, transfer = result
    expected = None
    for x, q in zip(sites, canonical, strict=True):
        x = x.to(torch.complex128)
        if right:
            if expected is not None:
                x = absorb_right_canonical_transfer(x, expected)
            expected, ref = factor_right_canonical_site(x)
        else:
            if expected is not None:
                x = absorb_left_canonical_transfer(expected, x)
            ref, expected = factor_left_canonical_site(x)
        torch.testing.assert_close(q.to(ref.dtype), ref, atol=2e-6, rtol=2e-5)
    assert expected is not None
    torch.testing.assert_close(
        transfer.to(expected.dtype), expected, atol=2e-6, rtol=2e-5
    )


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("bad", [0.0, float("nan"), float("inf")])
def test_bad_final_site_rejects_entire_run(right: bool, bad: float) -> None:
    first = torch.randn(1, 8, 2, 8, dtype=torch.complex64)
    before = first.clone()
    assert (
        chain._factor_chain([first, torch.full_like(first, bad)], right=right) is None
    )
    assert torch.equal(before, first)


def test_bad_triangular_solve_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    solve = torch.linalg.solve_triangular
    monkeypatch.setattr(
        torch.linalg,
        "solve_triangular",
        lambda *args, **kwargs: -solve(*args, **kwargs),
    )
    site = torch.randn(1, 8, 2, 8, dtype=torch.complex64)
    assert chain._factor_chain([site, site], right=False) is None


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("reject", [False, True])
def test_runs_respect_incoming_edges_and_center(
    right: bool, reject: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    local = {i: torch.randn(1, 64, 2, 64, dtype=torch.complex64) for i in range(1, 12)}
    state = SimpleNamespace(local_tensors=local)
    order = range(12, 1, -1) if right else range(11)
    seen = []

    def attempt(sites: list[torch.Tensor], *, right: bool, checks=None, polar=False):
        assert checks is None
        seen.append((len(sites), right))
        return None if reject else (tuple(sites), torch.eye(64).unsqueeze(0))

    monkeypatch.setattr(sweep, "try_canonical_chain", attempt)
    steps = sweep._steps(state, order, True)
    assert next(steps) == (order[0], None, 0)
    assert not seen
    remaining = list(steps)
    assert seen == [(8, right), (2, right)]
    assert [w for w, _, _ in remaining] == (
        list(order[1:]) if reject else [order[8], order[-1]]
    )
    assert all((ready is None) == reject for _, ready, _ in remaining)


def test_single_infinite_entry_rejects_otherwise_full_rank_chain() -> None:
    first = torch.randn(1, 8, 2, 8, dtype=torch.complex64)
    first[0, 0, 0, 0] = float("inf")
    second = torch.randn_like(first)
    assert chain._factor_chain([first, second], right=False) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("right", [False, True])
@torch.no_grad()
def test_chain_replay_storage_and_guards(
    monkeypatch: pytest.MonkeyPatch, right: bool
) -> None:
    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "1")
    monkeypatch.setenv("FQ_MPS_CHAIN_GRAPHS", "1")
    cache = chain._ChainCache()
    monkeypatch.setattr(chain, "_cache", cache)

    def inputs() -> list[torch.Tensor]:
        return [
            torch.randn(1, 64, 64, 2, device="cuda", dtype=torch.complex64).mT.conj()
            / 12
            for _ in range(8)
        ]

    def run(xs: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        expected = chain._factor_chain(xs, right=right)
        result = chain.try_canonical_chain(xs, right=right)
        assert result is not None and expected is not None
        values = (*result[0], result[1])
        for a, b in zip(values, (*expected[0], expected[1]), strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        return values

    x = inputs()
    first = run(x)
    before = [v.clone() for v in first]
    y = [v.contiguous().conj() for v in inputs()]
    run(y)
    assert len(cache.entries) == 1
    for bad in (0.0, float("nan"), float("inf")):
        assert (
            chain.try_canonical_chain(
                y[:-1] + [torch.full_like(y[-1], bad)], right=right
            )
            is None
        )
    run(x)
    run(x[:2])
    assert chain.chain_replays() == 7 and len(cache.entries) == 2
    for a, b in zip(first, before, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(x)
    stream.synchronize()
    monkeypatch.setenv("FQ_MPS_CHAIN_GRAPHS", "0")
    run(x)
    assert chain.chain_replays() == 7


def test_chain_cache_is_thread_local_and_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    cache = chain._ChainCache()
    monkeypatch.setattr(chain, "_cache", cache)
    cache.replays = 7
    with ThreadPoolExecutor(max_workers=1) as worker:
        assert worker.submit(chain.chain_replays).result() == 0
    assert chain.chain_replays() == 7
    # No allocation or capture should occur for a new key after saturation.
    keys = [(torch.device("cuda", index), 64, 2, False, False) for index in range(8)]
    monkeypatch.setattr(cache, "entries", dict.fromkeys(keys))
    sites = [torch.randn(1, 8, 2, 8, dtype=torch.complex64) for _ in range(2)]
    result = chain._replay(sites, False)
    assert result is not None and chain.chain_replays() == 7
    assert len(cache.entries) == 8


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("length", [2, 5, 8, 9, 12])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("width", [16, 32, 64])
@torch.no_grad()
def test_prefix_chain_matches_qr(right, length, device, width):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    gen = torch.Generator().manual_seed(58)
    sites = [
        (torch.randn(1, width, 2, width, dtype=torch.complex64, generator=gen) / 12)
        .to(device)
        .conj()
        for _ in range(length)
    ]
    valid, out, last = chain._prefix_chain(sites, right=right)
    assert valid
    transfer = None
    for x, y in zip(sites, out.split(1), strict=True):
        a = x.cdouble()
        if right:
            if transfer is not None:
                a = absorb_right_canonical_transfer(a, transfer)
            transfer, ref = factor_right_canonical_site(a)
        else:
            if transfer is not None:
                a = absorb_left_canonical_transfer(transfer, a)
            ref, transfer = factor_left_canonical_site(a)
        torch.testing.assert_close(y.cdouble(), ref, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(last.cdouble(), transfer, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("right", [False, True])
@torch.no_grad()
def test_square_transfer_and_singular_chain(right):
    site = torch.randn(1, 4, 2, 8, dtype=torch.complex64).conj()
    if right:
        site = site.transpose(1, 3)
    for a in (site, site * 0):
        result = chain.square_transfer(a, right=right)
        assert result is not None
        q, r = result
        assert not r.is_conj() and r.is_contiguous()
        torch.testing.assert_close(q.reshape(8, 8), torch.eye(8, dtype=a.dtype))
        actual = (
            absorb_left_canonical_transfer(r, q)
            if right
            else absorb_right_canonical_transfer(q, r)
        )
        torch.testing.assert_close(actual, a, atol=0, rtol=0)
    assert chain.square_transfer(site, right=not right) is None
    assert chain.square_transfer(site.cdouble(), right=right) is None
    assert chain.square_transfer(site.detach().requires_grad_(), right=right) is None
    x = torch.randn(1, 8, 2, 8, dtype=torch.complex64)
    for value in (float("inf"), float("nan"), 0.0):
        assert not chain._prefix_chain(
            [x, torch.full_like(x, value), x], right=right
        ).valid


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("right", [False, True])
@torch.no_grad()
def test_prefix_graph_switch_and_rejection(right, monkeypatch):
    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "1")
    monkeypatch.setenv("FQ_MPS_CHAIN_GRAPHS", "1")
    cache = chain._ChainCache()
    monkeypatch.setattr(chain, "_cache", cache)
    xs = [
        torch.randn(1, 64, 2, 64, dtype=torch.complex64, device="cuda") / 12
        for _ in range(3)
    ]
    monkeypatch.setenv("FQ_MPS_FAST_SWEEP", "0")
    assert chain.try_canonical_chain(xs, right=right) is not None
    monkeypatch.setenv("FQ_MPS_FAST_SWEEP", "1")
    prior = chain.try_canonical_chain(xs, right=right)
    assert prior is not None and len(cache.entries) == 2
    copies = [x.clone() for x in (*prior[0], prior[1])]
    for value in (float("nan"), float("inf"), 0.0):
        assert (
            chain.try_canonical_chain(
                [xs[0], torch.full_like(xs[1], value), xs[2]], right=right
            )
            is None
        )
    assert chain.try_canonical_chain([x * 2 for x in xs], right=right) is not None
    for before, after in zip(copies, (*prior[0], prior[1]), strict=True):
        torch.testing.assert_close(after, before, atol=0, rtol=0)


def test_extended_sweep_requires_all_switches(monkeypatch):
    for mask in range(8):
        for i, key in enumerate(
            ("FQ_MPS_LONG_SWEEP", "FQ_MPS_FAST_SWEEP", "FQ_MPS_CHAIN_GRAPHS")
        ):
            monkeypatch.setenv(key, str((mask >> i) & 1))
        assert chain.chain_limit() == (12 if mask == 7 else 8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
@pytest.mark.parametrize("right", [False, True])
def test_extended_sweep_replay_boundary(monkeypatch, right):
    for key in ("FQ_MPS_FAST_SWEEP", "FQ_MPS_CHAIN_GRAPHS", "FQ_MPS_SHARD_STREAMS"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setattr(chain, "_cache", chain._ChainCache())
    xs = [
        torch.randn(1, 64, 2, 64, device="cuda", dtype=torch.complex64) / 12
        for _ in range(13)
    ]
    monkeypatch.setenv("FQ_MPS_LONG_SWEEP", "0")
    assert chain.try_canonical_chain(xs[:9], right=right) is None
    monkeypatch.setenv("FQ_MPS_LONG_SWEEP", "1")
    assert chain.try_canonical_chain(xs, right=right) is None
    for n in (9, 12):
        assert chain.try_canonical_chain(xs[:n], right=right) is not None
        assert chain.try_canonical_chain(xs[: n - 1] + [xs[0] * 0], right=right) is None
    assert chain.chain_replays() == 4


@pytest.mark.parametrize("right", [False, True])
def test_narrow_sweep_stops_at_shape_changes(
    monkeypatch: pytest.MonkeyPatch, right: bool
) -> None:
    for mask in range(8):
        for i, key in enumerate(
            ("FQ_MPS_NARROW_SWEEP", "FQ_MPS_FAST_SWEEP", "FQ_MPS_CHAIN_GRAPHS")
        ):
            monkeypatch.setenv(key, str((mask >> i) & 1))
        assert chain.chain_widths() == ((16, 32, 64) if mask == 7 else (64,))
    widths = [16, 16, 32, 32, 32, 8, 8, 64, 64]
    local = {
        i: torch.randn(1, w, 2, w, dtype=torch.complex64) for i, w in enumerate(widths)
    }
    order = range(len(widths))[::-1] if right else range(len(widths))
    seen = []

    def reject(
        sites: list[torch.Tensor], *, right: bool, checks: object, polar: bool
    ) -> None:
        assert len({site.shape for site in sites}) == 1
        seen.append((sites[0].shape[1], len(sites)))

    monkeypatch.setattr(sweep, "try_canonical_chain", reject)
    steps = list(sweep._steps(SimpleNamespace(local_tensors=local), order, True))
    assert steps == [(wire, None, 0) for wire in order]
    expected = [(16, 2), (32, 3), (64, 2)]
    assert seen == (expected[::-1] if right else expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("right", [False, True])
@torch.no_grad()
def test_narrow_graph_width_isolation(
    monkeypatch: pytest.MonkeyPatch, right: bool
) -> None:
    for flag in ("FAST_SWEEP", "CHAIN_GRAPHS", "SHARD_STREAMS", "NARROW_SWEEP"):
        monkeypatch.setenv("FQ_MPS_" + flag, "1")
    cache = chain._ChainCache()
    monkeypatch.setattr(chain, "_cache", cache)
    checks: list[torch.Tensor] = []
    for width in (16, 64, 32, 16):
        sites = [
            torch.randn(1, width, 2, width, dtype=torch.complex64, device="cuda") / 12
            for _ in range(3)
        ]
        actual = chain.try_canonical_chain(sites, right=right, checks=checks)
        assert actual is not None
        expected = chain._prefix_chain(sites, right=right)
        torch.testing.assert_close(torch.cat(actual[0]), expected.sites)
        torch.testing.assert_close(actual[1], expected.transfer)
        assert (
            chain.try_canonical_chain([*sites[:2], sites[2] * 0], right=right) is None
        )
    assert len(cache.entries) == 3 and chain.chain_replays() == 8
    assert torch.stack(checks).all()


@pytest.mark.parametrize("right", [False, True])
def test_width16_prefix_extension(monkeypatch, right):
    for mask in range(64):
        for i, name in enumerate(
            (
                "CHAIN_GRAPHS",
                "FAST_SWEEP",
                "LONG_SWEEP",
                "NARROW_SWEEP",
                "EXTENDED_PREFIX",
                "WIDE_PREFIX",
            )
        ):
            monkeypatch.setenv("FQ_MPS_" + name, str((mask >> i) & 1))
        standard = 12 if mask & 7 == 7 else 8
        expected = {31: 24, 63: 64}.get(mask, standard)
        assert chain.chain_limit(16) == expected
        for width in (None, 8, 32, 64):
            assert chain.chain_limit(width) == standard
    test_prefix_chain_matches_qr(right, 64, "cpu", 16)
    monkeypatch.setenv("FQ_MPS_WIDE_PREFIX", "0")
    test_prefix_chain_matches_qr(right, 24, "cpu", 16)
    local = {i: torch.randn(1, 16, 2, 16, dtype=torch.complex64) for i in range(51)}
    lengths = []

    def reject(sites, *, right, checks, polar):
        lengths.append(len(sites))

    monkeypatch.setattr(sweep, "try_canonical_chain", reject)
    order = range(51)[::-1] if right else range(51)
    steps = list(sweep._steps(SimpleNamespace(local_tensors=local), order, True))
    assert lengths == [24, 24, 3]
    assert steps == [(i, None, 0) for i in order]
    monkeypatch.setenv("FQ_MPS_WIDE_PREFIX", "1")
    lengths.clear()
    local.update(dict.fromkeys(range(51, 131), local[0]))
    order = range(131)[::-1] if right else range(131)
    steps = list(sweep._steps(SimpleNamespace(local_tensors=local), order, True))
    assert lengths == [64, 64, 3]
    assert steps == [(i, None, 0) for i in order]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("right", [False, True])
@torch.no_grad()
@pytest.mark.parametrize("length", [24, 64])
def test_width16_extended_graph_guard(monkeypatch, right, length):
    monkeypatch.setenv("FQ_MPS_WIDE_PREFIX", str(int(length == 64)))
    for name in (
        "CHAIN_GRAPHS",
        "FAST_SWEEP",
        "LONG_SWEEP",
        "NARROW_SWEEP",
        "EXTENDED_PREFIX",
        "SHARD_STREAMS",
    ):
        monkeypatch.setenv("FQ_MPS_" + name, "1")
    monkeypatch.setattr(chain, "_cache", chain._ChainCache())
    test_prefix_chain_matches_qr(right, length, "cuda", 16)
    xs = [
        torch.randn(1, 16, 2, 16, device="cuda", dtype=torch.complex64) / 6
        for _ in range(length)
    ]
    assert chain.try_canonical_chain([*xs, xs[0]], right=right) is None
    result = chain.try_canonical_chain(xs, right=right)
    assert result is not None
    copies = [x.clone() for x in (*result[0], result[1])]
    checks = []
    broken = chain.try_canonical_chain(
        [*xs[:-1], torch.zeros_like(xs[-1])], right=right, checks=checks
    )
    assert len(checks) == 1 and not checks[0]
    assert broken is not None and not torch.count_nonzero(broken[1])
    assert chain.chain_replays() == 2
    for x, y in zip(copies, (*result[0], result[1]), strict=True):
        torch.testing.assert_close(x, y, atol=0, rtol=0)


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("width", [16, 32, 64])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.no_grad()
def test_polar_prefix_reconstructs_weak_directions(
    right: bool, width: int, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    generator = torch.Generator().manual_seed(81)
    xs = [
        torch.randn(1, width, 2, width, dtype=torch.complex64, generator=generator)
        / width**0.5
        for _ in range(3)
    ]
    xs[-1][..., -1] = xs[-1][..., -2] + 1e-5 * xs[-1][..., -1]
    sites = [(x.transpose(1, 3) if right else x).to(device) for x in xs]
    assert not chain._prefix_chain(sites, right=right).valid
    result = chain._prefix_chain(sites, right=right, polar=True)
    assert result.valid
    canonical = result.sites.transpose(1, 3) if right else result.sites
    transfer = result.transfer.mT if right else result.transfer
    q = canonical.cdouble().reshape(3, 2 * width, width)
    eye = torch.eye(width, device=device, dtype=q.dtype).expand(3, -1, -1)
    torch.testing.assert_close(q.mH @ q, eye, rtol=0, atol=1e-6)

    def contract(batch: torch.Tensor) -> torch.Tensor:
        a, b, c = batch.cdouble().unbind()
        return torch.einsum("aib,bjc,ckd->aijkd", a, b, c)

    actual = contract(canonical.cpu()) @ transfer[0].cpu().cdouble()
    expected = contract(torch.cat(xs))
    assert torch.linalg.vector_norm(
        actual - expected
    ) <= 1e-6 * torch.linalg.vector_norm(expected)
    for bad in (0.0, float("inf"), float("nan")):
        broken = [sites[0], torch.full_like(sites[1], bad), sites[2]]
        assert not chain._prefix_chain(broken, right=right, polar=True).valid
    if device == "cuda":
        for flag in ("SHARD_STREAMS", "CHAIN_GRAPHS", "FAST_SWEEP", "NARROW_SWEEP"):
            monkeypatch.setenv("FQ_MPS_" + flag, "1")
        cache = chain._ChainCache()
        monkeypatch.setattr(chain, "_cache", cache)
        assert chain.try_canonical_chain(sites, right=right) is None
        assert chain.try_canonical_chain(sites, right=right, polar=True) is not None
        assert len(cache.entries) == 2
        assert chain.try_canonical_chain(broken, right=right, polar=True) is None


@pytest.mark.parametrize("right", [False, True])
@torch.no_grad()
def test_long_polar_retries_after_absorption(monkeypatch, right):
    for name in (
        "FAST_SWEEP",
        "CHAIN_GRAPHS",
        "LONG_SWEEP",
        "NARROW_SWEEP",
        "LONG_POLAR",
    ):
        monkeypatch.setenv("FQ_MPS_" + name, "1")
    assert chain.chain_limit(32, polar=True) == 64
    assert chain.chain_limit(32) == chain.chain_limit(64, polar=True) == 12
    order = range(67)[::-1] if right else range(67)
    local = {i: torch.randn(1, 32, 2, 32, dtype=torch.complex64) for i in order}
    state = SimpleNamespace(local_tensors=local)
    calls = []
    incoming = local[order[0]]

    def attempt(sites, *, right, checks, polar):
        assert sites[0] is incoming and polar and checks is None
        calls.append(len(sites))
        if len(sites) == 64:
            return None
        return tuple(sites), torch.eye(32, dtype=torch.complex64).unsqueeze(0)

    monkeypatch.setattr(sweep, "try_canonical_chain", attempt)
    ends = []
    for wire, ready, _ in sweep._steps(state, order, True, polar=True):
        assert ready is not None
        ends.append(order.index(wire))
        if wire != order[-1]:
            incoming = local[wire + order.step] = torch.zeros_like(incoming)
    assert calls == [64, 12, 12, 12, 12, 12, 4, 3]
    assert ends == [11, 23, 35, 47, 59, 63, 66]
    for key in (
        "FAST_SWEEP",
        "CHAIN_GRAPHS",
        "LONG_SWEEP",
        "NARROW_SWEEP",
        "LONG_POLAR",
    ):
        with monkeypatch.context() as patch:
            patch.setenv("FQ_MPS_" + key, "0")
            assert chain.chain_limit(32, polar=True) <= 12


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.no_grad()
def test_long_polar_prefix(right, device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    gen = torch.Generator().manual_seed(83)
    sites = [
        (torch.randn(1, 32, 2, 32, dtype=torch.complex64, generator=gen) / 8).to(device)
        for _ in range(64)
    ]
    result = chain._prefix_chain(sites, right=right, polar=True)
    assert result.valid
    broken = [*sites[:-1], torch.zeros_like(sites[-1])]
    assert not chain._prefix_chain(broken, right=right, polar=True).valid
    if device == "cuda":
        for name in (
            "FAST_SWEEP",
            "CHAIN_GRAPHS",
            "LONG_SWEEP",
            "NARROW_SWEEP",
            "LONG_POLAR",
            "SHARD_STREAMS",
        ):
            monkeypatch.setenv("FQ_MPS_" + name, "1")
        monkeypatch.setattr(chain, "_cache", chain._ChainCache())
        assert chain.try_canonical_chain(sites, right=right) is None
        assert chain.try_canonical_chain(sites, right=right, polar=True) is not None
        assert chain.try_canonical_chain(broken, right=right, polar=True) is None
        assert chain.chain_replays() == 2

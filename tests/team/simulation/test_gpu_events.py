"""Exercise fused event sampling on real hardware."""

from __future__ import annotations

import pytest
import torch

from flagquantum.simulation.stabilizer._dem_sampling import _EmbeddedStream
from flagquantum.simulation.stabilizer._embedded_sampler import (
    _EmbeddedDetectorSampler,
    _EmbeddedSampler,
)

pytestmark = [pytest.mark.integration, pytest.mark.gpu]
pytest.importorskip("flagquantum.simulation.stabilizer._embedded_stim")


@pytest.fixture(autouse=True, params=["mps", "cuda"])
def accelerator(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not (
        torch.backends.mps.is_available()
        if request.param == "mps"
        else torch.cuda.is_available()
    ):
        pytest.skip("device unavailable")
    monkeypatch.setenv("FQ_STABILIZER_DEVICE", request.param)


def test_exclusive_and_feedback() -> None:
    ops = (
        ("H", (0,), None),
        ("M", (0,), None),
        ("CX", (-1, 1), None),
        ("E", ((1, "X"),), 0.25),
        ("ELSE_CORRELATED_ERROR", ((2, "Y"),), 0.5),
        ("X", (3,), None),
        ("M", (1, 2, 3), None),
    )
    a, b, c, d = _EmbeddedSampler(ops, 81, 4).sample(32769).T
    assert d.all() and not ((a ^ b) & c).any()
    for x, p in [(a, 0.5), (a ^ b, 0.25), (c, 0.375)]:
        assert abs(x.float().mean().item() - p) < 0.015


def test_two_qubit_packing() -> None:
    probs = (0.3, 0.0, 0.0, 0.7) + 11 * (0.0,)
    ops = (("PAULI_CHANNEL_2", (0, 1), probs), ("M", (0, 1), None))
    left, right = _EmbeddedSampler(ops, 19, 2), _EmbeddedSampler(ops, 19, 2)
    for n in (1, 16385):
        a, b = left.sample(n).T
        assert (a ^ b).all()
        assert torch.equal(
            right.sample(n, bit_packed=True)[:, 0], a.byte() + 2 * b.byte()
        )
    assert abs(a.float().mean().item() - 0.7) < 0.02


@pytest.mark.parametrize("packed", [True, False])
def test_replay(packed: bool) -> None:
    model = "error(0) D8\nerror(0.2) D8 D0 L0\nerror(1) D0\n" + "error(0.2) D1\n" * 7

    def stream() -> _EmbeddedStream:
        return _EmbeddedStream(model, 12, (9, 1, 10))

    s = stream()
    d, o, e = s.sample(8193, packed=packed, return_errors=True, errors=None)
    assert e is not None
    assert abs(o.float().mean().item() - 0.2) < 0.02
    same = s.sample(8193, packed=packed, return_errors=True, errors=e)
    for x, y in zip((d, o, e), same, strict=True):
        assert y is not None and torch.equal(x, y)
    e.zero_()
    e[:, 0] = 1
    e[:, -1] = 2 if packed else True
    d, o, _ = s.sample(8193, packed=packed, return_errors=False, errors=e)
    assert not o.any()
    assert (d[:, -1] == 1).all() and (
        d[:, 0 if packed else 1] == (2 if packed else 1)
    ).all()
    fresh = stream()
    fresh.sample(8193, packed=packed, return_errors=False, errors=None)
    assert torch.equal(
        s.sample(127, packed=packed, return_errors=False, errors=None)[0],
        fresh.sample(127, packed=packed, return_errors=False, errors=None)[0],
    )


def test_detector_groups() -> None:
    text = "R 0\nX_ERROR(0.125) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    det, obs = _EmbeddedDetectorSampler(text, 71, 1, 1).sample(32769)
    assert torch.equal(det, obs)
    assert abs(det.float().mean().item() - 0.125) < 0.01


def test_unaligned_tiles(monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.simulation.stabilizer import _gpu_events

    monkeypatch.setattr(_gpu_events, "_TILE_BYTES", 33)
    stream = _EmbeddedStream("error(1) D8 L0", 123, (9, 1, 1))
    d, o, e = stream.sample(13, packed=False, errors=None, return_errors=True)
    assert e is not None and e.all() and d[:, 8].all() and o.all()
    e[::2] = False
    d, o, _ = stream.sample(13, packed=False, errors=e, return_errors=False)
    assert torch.equal(d[:, 8], e[:, 0]) and torch.equal(o, e)


def test_tile_independent_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.simulation.stabilizer import _gpu_events

    def sample(packed: bool) -> torch.Tensor:
        s = _EmbeddedStream("error(0.4) D8 L0", 91, (9, 1, 1))
        return s.sample(101, packed=packed, errors=None, return_errors=packed)[1]

    large = sample(False)
    monkeypatch.setattr(_gpu_events, "_TILE_BYTES", 39)
    assert torch.equal(large, sample(True).bool())


def test_large_host_transfer_keeps_prior_draws() -> None:
    """Keep the first result live while a second draw reuses the kernel."""
    import os
    from contextlib import nullcontext

    use_cuda = os.environ["FQ_STABILIZER_DEVICE"] == "cuda"
    context = torch.cuda.stream(torch.cuda.Stream()) if use_cuda else nullcontext()
    with context:
        model = "error(0.5) D8 L0"
        sampler = _EmbeddedStream(model, 310, (9, 1, 1))
        d, o, _ = sampler.sample(16385, packed=False, errors=None, return_errors=False)
        assert d.device.type == o.device.type == "cpu"
        assert torch.equal(d[:, 8], o[:, 0])
        snapshot = d.clone()
        next_d, _, _ = sampler.sample(
            16385, packed=False, errors=None, return_errors=False
        )
        assert torch.equal(d, snapshot)
        assert not torch.equal(d, next_d)


@pytest.mark.parametrize("packed", [False, True])
def test_cuda_single_logical_matches_general(
    packed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from flagquantum.simulation.stabilizer import _gpu_events as events

    if os.environ["FQ_STABILIZER_DEVICE"] != "cuda":
        pytest.skip("CUDA only")
    # Exercise long gaps, short gaps, multiple events in a group and a
    # support larger than the unroll factor. Use a partial final block.
    n = 193
    wires = " ".join(map(str, range(n)))
    text = [f"R {wires}"]
    for lo, hi, p in [(0, 79, 0.00001), (79, 151, 0.14), (151, 192, 0.91)]:
        text.append(f"X_ERROR({p}) " + " ".join(map(str, range(lo, hi))))
    text.extend(["X_ERROR(1) 192", f"M {wires}"])
    text.extend(f"DETECTOR rec[-{k}]" for k in range(1, n + 1))
    text.extend(f"DETECTOR rec[-2] rec[-{k}]" for k in range(3, 10))
    text.append("OBSERVABLE_INCLUDE(0) rec[-2] rec[-100]")
    fast, ref = (
        _EmbeddedDetectorSampler("\n".join(text), 87, n + 7, 1)._gpu for _ in range(2)
    )
    assert fast is not None and ref is not None and fast._single_logical
    ref.kernel = events._kernel(ref.device)
    ref._single_logical = False
    for shots in (1, 65, 4097):
        expected = ref.run(shots, packed=packed)
        with monkeypatch.context() as patch:
            patch.setattr(events, "_TILE_BYTES", 137 * (n + 8))
            actual = fast.run(shots, packed=packed)
        for x, y in zip(actual[:2], expected[:2], strict=True):
            assert torch.equal(x, y)

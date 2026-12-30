"""Integration checks for the private accelerator sampler and BP path."""

from __future__ import annotations

import pytest
import torch

from flagquantum.errors import CapabilityError
from flagquantum.qec.decoders import _batch_bp as bp
from flagquantum.qec.dem import DetectorErrorModel
from flagquantum.qec.execution._resident_bp import ResidentBP

pytestmark = [pytest.mark.gpu, pytest.mark.integration]
pytest.importorskip("flagquantum.simulation.stabilizer._embedded_stim")


@pytest.fixture(params=["cuda", "mps"])
def device(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    dev = str(request.param)
    if not (
        torch.cuda.is_available()
        if dev == "cuda"
        else torch.backends.mps.is_available()
    ):
        pytest.skip("unavailable accelerator")
    monkeypatch.setenv("FQ_STABILIZER_DEVICE", dev)
    return dev


def model() -> DetectorErrorModel:
    return DetectorErrorModel.from_stim_text(
        "error(0.15) D0 L0\nerror(0.15) D0 D1\nerror(0.15) D1 L1\ndetector D0\ndetector D1"
    )


@pytest.mark.parametrize("lookup", [False, True])
def test_resident_draws(
    device: str, lookup: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flagquantum.simulation.stabilizer import _gpu_events

    monkeypatch.setattr(_gpu_events, "_TILE_BYTES", 83)
    m = model()
    pipe = ResidentBP(m, seed=97, lookup=lookup, max_iterations=1)
    ref = ResidentBP(m, seed=97, max_iterations=1)
    assert pipe.counts(0).tolist() == [0, 0, 0]
    d, o, _ = ref.engine.run(113)
    pred, ok, steps, _ = bp._run_chunk(ref.plan, d.to(ref.engine.device))
    batches = list(pipe.batches(113))
    assert len(batches) > 1
    for key, expected in (
        ("observables", o),
        ("predictions", pred),
        ("converged", ok),
        ("iterations", steps),
    ):
        actual = torch.cat([getattr(b, key) for b in batches])
        assert actual.device.type == device and torch.equal(
            actual.cpu(), expected.cpu()
        )
    stats = ResidentBP(m, seed=97, lookup=lookup, max_iterations=1).counts(113)
    assert stats.device.type == device
    wrong = (pred.cpu() != o).any(1)
    assert stats.tolist() == [
        int((~wrong & ok.cpu()).sum()),
        int((wrong & ok.cpu()).sum()),
        int((~ok).sum()),
    ]


def test_unresolved(device: str) -> None:
    m = DetectorErrorModel.from_stim_text(
        "error(0.25) D0 L0\nerror(0.25) D0\ndetector D0"
    )
    stats = ResidentBP(m, seed=3, max_iterations=1).counts(257).tolist()
    assert sum(stats) == 257 and stats[2] > 0


def test_cpu_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_STABILIZER_DEVICE", "cpu")
    with pytest.raises(CapabilityError, match="Resident BP"):
        ResidentBP(model())


@pytest.mark.parametrize("lookup", [False, True])
def test_graph_tail_and_fresh_keys(device: str, lookup: bool) -> None:
    from flagquantum.qec.execution._resident_bp import CapturedCounts

    pipe = ResidentBP(model(), seed=23, lookup=lookup)
    if device != "cuda":
        with pytest.raises(CapabilityError):
            CapturedCounts(pipe, 17)
        return
    assert CapturedCounts.for_shots(pipe, 31).rows == 31
    with pytest.raises(ValueError):
        CapturedCounts.for_shots(pipe, 0)
    graph = CapturedCounts(pipe, 17)
    ref = ResidentBP(model(), seed=23)
    previous = []
    for shots in (0, 137, 33, 17, 1, 256):
        previous.append((graph.counts(shots), ref.counts(shots)))
    for actual, expected in previous:
        assert torch.equal(actual, expected)
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        pytest.raises(RuntimeError, match="creating CUDA stream"),
    ):
        graph.counts(1)


@pytest.mark.triton
def test_cuda_osd(device: str) -> None:
    from pathlib import Path

    from flagquantum.qec.execution._resident_bp import CapturedCounts

    if device != "cuda" or not Path(bp.__file__).with_name("_osd_kernels.so").exists():
        pytest.skip("requires optional CUDA OSD kernels")
    pytest.importorskip("triton")
    m = DetectorErrorModel.from_stim_text(
        "error(0.25) D0 L0\nerror(0.25) D0\ndetector D0"
    )

    def make(lookup: bool) -> ResidentBP:
        return ResidentBP(
            m,
            seed=31,
            precision=torch.float64,
            fuse_checks=True,
            osd=True,
            lookup=lookup,
            max_iterations=1,
        )

    direct = make(False)
    batch = next(direct.batches(129))
    assert batch.valid.all() and not batch.converged.all()
    assert torch.equal(batch.counts(), CapturedCounts(make(False), 32).counts(129))
    assert torch.equal(batch.counts(), make(True).counts(129))


def test_resident_from_circuit(device: str) -> None:
    text = "R 0\nX_ERROR(0.125) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    pipe = ResidentBP(text, seed=701, max_iterations=3)
    assert pipe.engine.device.type == device
    assert pipe.counts(127).tolist() == [127, 0, 0]


@pytest.mark.triton
@pytest.mark.parametrize(
    "degree", [1, 31, 32, 33, 63, 64, 65, 89, 95, 96, 97, 127, 128, 129]
)
def test_large_check_order_and_parity(device: str, degree: int) -> None:
    if device != "cuda":
        pytest.skip("CUDA only")
    pytest.importorskip("triton")
    from flagquantum.qec.dem import DemError

    # Empty checks, degree boundaries, irregular columns and logical-only errors.
    m = DetectorErrorModel(
        513,
        1,
        tuple(DemError(0.03, (0, 1 + i, 151 + i, 281 + i)) for i in range(degree))
        + (DemError(0.1, (), (0,)), DemError(0.07, (499,), (0,))),
    )
    plan = bp.prepare_bp(
        m,
        device=device,
        kernel="native",
        precision=torch.float64,
        fuse_checks=True,
        max_iterations=3,
    )
    fast = bp._wide_plan(plan)
    if degree > 128:
        assert fast is plan
        return
    assert fast._ordered_edges is not None
    g = torch.Generator().manual_seed(628)
    bits = torch.randint(0, 2, (7, 513), dtype=torch.bool, generator=g).cuda()
    messages = torch.randn(
        (7, plan._variables.numel()), generator=g, dtype=torch.float64
    ).cuda()
    messages[0, ::2] = 0
    messages[1].fill_(30)
    messages[2].fill_(-30)
    # A single zero in the last tile leaves exactly its own excluded
    # product nonzero, including when the tile has just one edge.
    messages[3].fill_(7)
    messages[3, degree - 1] = 0
    assert torch.equal(
        bp._exchange(plan, messages.clone(), bits),
        bp._exchange(fast, messages.clone(), bits),
    )
    for a, b in zip(bp._run_chunk(plan, bits), bp._run_chunk(fast, bits), strict=True):
        assert torch.equal(a, b)


@pytest.mark.triton
@pytest.mark.parametrize(
    "iterations,singleton", [(1, False), (2, False), (5, False), (5, True)]
)
def test_cached_initial_rounds(device: str, iterations: int, singleton: bool) -> None:
    if device != "cuda" or not hasattr(torch.cuda, "_compile_kernel"):
        pytest.skip("requires CUDA runtime compilation")
    pytest.importorskip("triton")
    from flagquantum.qec.dem import DemError

    # Include an empty check, a zero prior and a negative prior. A singleton
    # invalidates the shortcut because its excluded product is nonzero.
    errors = [
        DemError(p, tuple(sorted((k, (k + 1) % 510))), (0,))
        for k in range(510)
        for p in (0.03, 0.2, 0.65)
    ]
    errors.append(DemError(0.5, (0, 1)))
    if singleton:
        errors.append(DemError(0.1, (510,)))
    plan = bp.prepare_bp(
        DetectorErrorModel(512, 1, tuple(errors)),
        kernel="native",
        device=device,
        fuse_checks=True,
        max_iterations=iterations,
    )
    fast = bp._wide_plan(plan)
    assert (fast._prior_messages is not None) == (iterations >= 2 and not singleton)
    rng = torch.Generator().manual_seed(360)
    bits = torch.randint(2, (17, 512), generator=rng, dtype=torch.bool).cuda()
    bits[0].zero_()
    bits[1].fill_(True)
    expected = bp._run_chunk(plan, bits)
    for _ in range(2):
        actual = bp._run_chunk(fast, bits)
        for a, b in zip(actual, expected, strict=True):
            assert torch.equal(a, b)

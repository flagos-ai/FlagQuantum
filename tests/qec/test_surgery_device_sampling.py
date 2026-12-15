"""Tensor proposal laws and exact replay of device-generated fault IDs."""

import numpy as np
import pytest
import torch

from flagquantum.qec._surgery import strata
from flagquantum.qec._surgery.device_sampling import _DeviceSampler, _select

pytestmark = pytest.mark.unit


def test_conditional_cdf() -> None:
    cdf = torch.tensor(
        [[0.0, 0.3, 0.3, 0.5, 1.0], [0.2, 0.2, 0.8, 1.0, 1.0]], dtype=torch.double
    )
    u = torch.tensor([0.0, 0.3, 0.5, 0.999], dtype=torch.double)
    for i in range(2):
        assert torch.equal(
            _select(cdf, torch.full((4,), i), u),
            torch.searchsorted(cdf[i], u, right=True),
        )


def _options():
    return dict(
        expected="0",
        noise=1e-6,
        shots_by_order=(1, 32, 32, 64, 1025, 2049),
        direct_five=True,
        batch_shots=255,
        seed=2041,
    )


def test_tensor_law(monkeypatch):
    from tests.qec.test_surgery_checkpoint import _plan

    plan = _plan(7, 2)
    opts = _options()
    run = strata.estimate_surgery_stratified
    with pytest.raises(ValueError, match="sampling_kernel"):
        run(plan, **opts, sampling_kernel="triton")
    for invalid in (
        dict(sampling_workers=2),
        dict(adaptive=True),
        dict(refine_four=True),
        dict(decoder_devices=(0,)),
    ):
        with pytest.raises(ValueError, match="sampling_device"):
            run(
                plan,
                **opts,
                matching_backend="native",
                sampling_device="cuda",
                decoder_device="cuda",
                **invalid,
            )

    build = strata._build_five
    laws = []

    def capture(*args):
        law = build(*args)
        laws.append(law)
        return law

    from flagquantum.qec._surgery import preparation
    from flagquantum.qec._surgery.byte_cache import _ByteCache

    monkeypatch.setattr(preparation, "_preparations", _ByteCache())
    monkeypatch.setattr(strata, "_build_five", capture)
    run(plan, **opts)
    five = laws[0]
    four = five.four
    effects = np.random.default_rng(123).integers(
        0, 256, (len(four.ids), 5), dtype=np.uint8
    )
    sampler = _DeviceSampler(four, five, effects, torch.device("cpu"))
    sampler.generator.manual_seed(21)
    for order, group in [(4, 1), (4, 3), (5, 1)]:
        ids = sampler.draw(2048, order, group).numpy()
        assert ids.shape == (2048, order)
        edges = four.ids[ids]
        assert (np.diff(np.sort(edges, axis=1), axis=1) > 0).all()
        if order == 5:
            hidden = edges[:, -1] < 0
            assert abs(hidden.mean() - five.mix[1:].sum() / five.mix.sum()) < 0.03
            assert (five.eight.terminal(edges[~hidden]) < 0).all()
        elif group == 3:
            assert five.eight.contains(edges).all()
        else:
            assert four.support.contains(edges).all()
            assert not five.eight.contains(edges).any()
            path = np.take_along_axis(
                edges, np.argsort(four.steps[edges], axis=1), axis=1
            )
            assert not four.after[path[:, :-1], path[:, 1:]].all(axis=1).any()


@pytest.mark.gpu
@pytest.mark.parametrize("mixed", [False, True])
def test_cuda_replay(monkeypatch, mixed):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    from tests.qec.test_surgery_checkpoint import _plan

    plan = _plan(7, 2)
    opts = dict(_options(), matching_backend="native", decoder_workers=2)
    if not mixed:
        opts.update(
            direct_five=False,
            direct_four=True,
            shots_by_order=opts["shots_by_order"][:-1],
        )
    run = strata.estimate_surgery_stratified
    draw = _DeviceSampler.draw
    saved = []

    def record(self, *args):
        ids = draw(self, *args)
        assert ids.is_cuda
        saved.append(ids.cpu().numpy())
        return ids

    monkeypatch.setattr(_DeviceSampler, "draw", record)
    gpu = dict(decoder_device="cuda", sampling_device="cuda", decoder_pipeline=True)
    state = torch.cuda.get_rng_state()
    result = run(plan, **opts, **gpu)
    first = saved.copy()
    saved.clear()
    assert result == run(plan, **opts, **gpu)
    for a, b in zip(first, saved, strict=True):
        np.testing.assert_array_equal(a, b)
    saved.clear()
    fused = run(plan, **opts, **gpu, sampling_kernel="triton")
    assert fused.pop("sampling_kernel") == "triton"
    assert fused == result
    assert torch.equal(state, torch.cuda.get_rng_state())
    assert len(first) == len(saved)
    for a, b in zip(first, saved, strict=True):
        np.testing.assert_array_equal(a, b)

    def replay(draw, n, batch, *args):
        for start in range(0, n, batch):
            ids = saved.pop(0)
            assert len(ids) == min(batch, n - start)
            yield ids

    monkeypatch.setattr(strata, "_draw_batches", replay)
    ref = run(plan, **opts)
    assert not saved
    # The single-device decoder also evaluates the exact zero-fault row.
    assert result.pop("sampling_records") == ref["total_shots"] - 1
    assert result.pop("decoder_records") == ref["total_shots"]
    assert result.pop("sampling_stream") == "torch-cuda-group-v1"
    for key in (
        "decoder_device",
        "sampling_device",
        "decoder_pipeline",
        "decoder_fallback_records",
    ):
        result.pop(key)
    assert result == ref


@pytest.mark.gpu
def test_stable_device_groups_and_compaction():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    triton = pytest.importorskip("triton")
    from flagquantum.qec._surgery.triton_sampling import _compact, _TritonSampler

    for values in ([2], [0, 0, 0], [2, 0, 2, 0], [1, 2, 0, 1, 2] * 53):
        kind = torch.tensor(values, device="cuda")
        for k, rows in enumerate(_TritonSampler._groups(kind)):
            assert rows.tolist() == [i for i, x in enumerate(values) if x == k]
    for order in (4, 5):
        for counts in ([0], [1], [128], [0, 128, 0, 37, 1], [128, 0, 1]):
            n = (len(counts) - 1) * 128 + max(counts[-1], 1)
            ids = torch.arange(n * order, device="cuda").view(n, order)
            ends = torch.tensor(counts, device="cuda").cumsum(0)
            result = torch.full_like(ids, -1)
            _compact[(triton.cdiv(n, 128),)](ids, ends, result, order, 128)
            expected = torch.cat(
                [ids[i * 128 : i * 128 + c] for i, c in enumerate(counts)]
            )
            assert torch.equal(result[: len(expected)], expected)
            assert (result[len(expected) :] == -1).all()

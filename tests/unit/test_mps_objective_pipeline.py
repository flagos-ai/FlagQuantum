"""Local numerical and preflight checks for objective pipeline slots."""

import pytest
import torch

from flagquantum.runtime.executors.mps import reverse_z_observables as objectives
from flagquantum.runtime.executors.mps.reverse_observables import (
    mps_expectation_and_adjoints,
)
from flagquantum.runtime.executors.mps.state import RankOwnedMPSState
from flagquantum.simulation.mps.models import MPSConfig

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("axis", ["x", "y", "z"])
@pytest.mark.parametrize("target", [None, 0.3])
def test_pauli_adjoint_matches_direct_tensor_calculation(
    monkeypatch: pytest.MonkeyPatch, axis: str, target: float | None
) -> None:
    def broadcast(
        tensor: torch.Tensor, *, src: int, group: object | None = None
    ) -> None:
        assert src == 0
        assert group is None

    monkeypatch.setattr(objectives.dist, "broadcast", broadcast)
    tensor = torch.tensor([[1.0, 0.5j], [0.3j, 0.7]], dtype=torch.complex128).reshape(
        2, 1, 2, 1
    )
    tensor.requires_grad_(True)
    state = RankOwnedMPSState(1, 2, 0, 1, MPSConfig(), {0: tensor}, ((0,),))
    matrix = torch.tensor(
        {
            "x": [[0, 1], [1, 0]],
            "y": [[0, -1j], [1j, 0]],
            "z": [[1, 0], [0, -1]],
        }[axis],
        dtype=torch.complex128,
    )
    vector = tensor.reshape(2, 2)
    values = torch.einsum("bi,ij,bj->b", vector.conj(), matrix, vector).real
    expected = values.mean() if target is None else (values - target).square().mean()
    (gradient,) = torch.autograd.grad(expected, tensor)
    actual, adjoints = mps_expectation_and_adjoints(state, {0: axis}, target)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(adjoints[0], gradient)


def test_two_site_observable_scan_walks_a_chain_whose_bonds_differ(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reverse scan must survive the shape its own first step presents.

    The walk starts at the rightmost site with the trivial environment
    ``(batch, 1, 1)``, so the first tensor it reaches is ``(chi, physical, 1)``:
    the two bond legs differ whenever the chain carries any correlation at all.
    A transfer that fuses a bond leg with the physical leg and folds it against
    the environment therefore has to say which leg it fused, and this test drives
    the real scan rather than the transfer in isolation so that a caller which
    hands it a square tensor cannot hide the difference. The dense expectation
    below is computed straight from the two site tensors, so it does not share
    the scan's contraction order.
    """

    def broadcast(
        tensor: torch.Tensor, *, src: int, group: object | None = None
    ) -> None:
        assert src == 0
        assert group is None

    monkeypatch.setattr(objectives.dist, "broadcast", broadcast)
    generator = torch.Generator().manual_seed(29)
    left = torch.randn(1, 1, 2, 2, generator=generator, dtype=torch.complex128)
    right = torch.randn(1, 2, 2, 1, generator=generator, dtype=torch.complex128)
    left.requires_grad_(True)
    right.requires_grad_(True)
    state = RankOwnedMPSState(2, 1, 0, 1, MPSConfig(), {0: left, 1: right}, ((0, 1),))
    operator = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128)

    # The chain as a dense state, then Z on wire 0 against it.
    dense = torch.einsum("apb,bqc->pqac", left[0], right[0]).reshape(4)
    operator = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128)
    identity = torch.eye(2, dtype=torch.complex128)
    expected = torch.real(torch.vdot(dense, torch.kron(operator, identity) @ dense))
    expected_left, expected_right = torch.autograd.grad(expected, (left, right))

    actual, adjoints = mps_expectation_and_adjoints(state, {0: "z"})
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(adjoints[0], expected_left)
    torch.testing.assert_close(adjoints[1], expected_right)


def test_parameterized_observable_is_rejected_before_scan() -> None:
    tensor = torch.ones(1, 1, 2, 1, dtype=torch.complex128)
    state = RankOwnedMPSState(1, 1, 0, 1, MPSConfig(), {0: tensor}, ((0,),))
    with pytest.raises(ValueError, match="requires a fixed gate matrix"):
        mps_expectation_and_adjoints(state, {0: "rx"})


def test_pipeline_preserves_slot_values_and_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broadcast(
        tensor: torch.Tensor, *, src: int, group: object | None = None
    ) -> None:
        assert src == 0
        assert group is None

    def all_reduce(
        tensor: torch.Tensor, *, op: object, group: object | None = None
    ) -> None:
        assert tensor.numel() == 1
        assert group is None

    monkeypatch.setattr(objectives.dist, "broadcast", broadcast)
    monkeypatch.setattr(objectives.dist, "all_reduce", all_reduce)
    generator = torch.Generator().manual_seed(17)
    states = []
    for _ in range(3):
        tensors = {}
        for wire in range(2):
            tensor = torch.randn(
                2, 1, 2, 1, generator=generator, dtype=torch.complex128
            )
            tensors[wire] = tensor / torch.linalg.vector_norm(
                tensor, dim=2, keepdim=True
            )
        states.append(RankOwnedMPSState(2, 2, 0, 1, MPSConfig(), tensors, ((0, 1),)))
    terms = [(({0: "z"}, 0.1 * slot), ({0: "z", 1: "z"}, -0.2)) for slot in range(3)]
    expected = [
        objectives.mps_multi_observable_mse_and_adjoints(state, slot_terms)
        for state, slot_terms in zip(states, terms, strict=True)
    ]
    drained = []
    actual = objectives.site_sharded_z_zz_objective_pipeline(
        states, terms, max_pipeline_slots=2, on_window_drained=drained.append
    )
    assert drained == [2, 3]
    assert len(actual) == len(expected)
    for (loss, adjoints), (expected_loss, expected_adjoints) in zip(
        actual, expected, strict=True
    ):
        torch.testing.assert_close(loss, expected_loss)
        assert adjoints.keys() == expected_adjoints.keys()
        for wire, gradient in adjoints.items():
            torch.testing.assert_close(gradient, expected_adjoints[wire])

    with pytest.raises(ValueError, match="only Z and adjacent-ZZ"):
        objectives.site_sharded_z_zz_objective_pipeline(
            states[:2], (terms[0], (({0: "x"}, 0.0),))
        )


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("custom", [False, True])
def test_sparse_pauli_scan_matches_dense_batch(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, custom: bool
) -> None:
    from flagquantum.runtime.executors.mps import reverse_observables as scan
    from flagquantum.simulation.mps import observables

    original = scan.gate_entry
    action = observables._left_operator_action
    actions: list[torch.Tensor] = []

    def trace_action(
        env: torch.Tensor, site: torch.Tensor, operator: torch.Tensor
    ) -> torch.Tensor:
        actions.append(operator)
        return action(env, site, operator)

    monkeypatch.setattr(observables, "_left_operator_action", trace_action)
    master = torch.eye(2, dtype=torch.complex128)
    if custom:
        master[1, 1] = -1
    monkeypatch.setattr(
        scan, "gate_entry", lambda name: master if name == "i" else original(name)
    )
    transfer = scan.transfer_identity_environment
    directions: list[bool] = []

    def counted(
        env: torch.Tensor, site: torch.Tensor, *, from_right: bool
    ) -> torch.Tensor:
        directions.append(from_right)
        return transfer(env, site, from_right=from_right)

    monkeypatch.setattr(scan, "transfer_identity_environment", counted)
    generator = torch.Generator().manual_seed(93)
    sites = [
        torch.randn(2, a, 2, b, generator=generator, dtype=dtype, requires_grad=True)
        for a, b in ((1, 2), (2, 3), (3, 2), (2, 1))
    ]
    state = RankOwnedMPSState(
        4, 2, 0, 1, MPSConfig(), dict(enumerate(sites)), ((0, 1, 2, 3),)
    )
    dense = torch.einsum("bipa,baqc,bcrd,bdse->bpqrsie", *sites).reshape(2, 16)
    eye = master.to(dtype)
    y = torch.tensor([[0, -1j], [1j, 0]], dtype=dtype)
    op = torch.kron(torch.kron(eye, y), torch.kron(eye, eye))
    expected = torch.einsum("bi,ij,bj->b", dense.conj(), op, dense).real.mean()
    gradients = torch.autograd.grad(expected, sites)
    actual, adjoints = mps_expectation_and_adjoints(
        state, {1: "Y", 2: "i"}, adjoint_qubits=(0, 2, 3)
    )
    assert directions == ([] if custom else [False] * 3 + [True] * 3)
    # Y always acts during the inward sweep. A custom I also acts on
    # three other sites and all three requested adjoints.
    assert len(actions) == (7 if custom else 1)
    assert set(adjoints) == {0, 2, 3}
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-4)
    for index, grad in adjoints.items():
        torch.testing.assert_close(grad, gradients[index], rtol=1e-5, atol=1e-4)


def test_untouched_site_honors_custom_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.runtime.executors.mps import reverse_observables as scan

    zero = torch.tensor([1, 0], dtype=torch.complex128).reshape(1, 1, 2, 1)
    state = RankOwnedMPSState(2, 1, 0, 1, MPSConfig(), {0: zero, 1: zero}, ((0, 1),))
    original = scan.gate_entry
    x = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)
    monkeypatch.setattr(
        scan, "gate_entry", lambda name: x if name == "i" else original(name)
    )
    value, gradients = mps_expectation_and_adjoints(
        state, {0: "z"}, adjoint_qubits=(0,), _untouched_zero=True
    )
    assert value.item() == 0
    assert set(gradients) == {0}
    torch.testing.assert_close(gradients[0], torch.zeros_like(zero))


@pytest.mark.parametrize("from_right", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("count", [8, 16, 24, 32])
def test_identity_replay_refreshes_inputs(
    device: str, from_right: bool, count: int
) -> None:
    from flagquantum.runtime.executors.mps import identity_replay as replay
    from flagquantum.simulation.mps.observables import transfer_identity_environment

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    generator = torch.Generator(device=device).manual_seed(98)
    results = []
    for _ in range(2):
        data = (
            torch.randn(
                count + 1,
                2,
                4,
                2,
                4,
                generator=generator,
                device=device,
                dtype=torch.complex64,
            )
            / 3
        )
        first, *sites = data.unbind()
        incoming = first[:, :, 0, :].contiguous()
        expected = incoming
        for site in sites:
            expected = transfer_identity_environment(
                expected, site, from_right=from_right
            )
        if device == "cuda":
            actual = replay._replay_identity_block(
                incoming, sites, from_right=from_right
            )
            assert actual is not None
        else:
            # Poison the unused graph storage to expose any suffix dependency.
            buffer = data.new_full((replay.BLOCK + 1, *first.shape), float("nan"))
            buffer[: count + 1].copy_(replay._pack_inputs(incoming, sites))
            actual = replay._transfer_prefixes(buffer, from_right)[count // 8 - 1]
        results.append((actual, expected))
        sites[1] = sites[1].detach().requires_grad_()
        assert (
            replay._replay_identity_block(incoming, sites, from_right=from_right)
            is None
        )
    for actual, expected in results:
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("from_right", [False, True])
def test_identity_tail_keeps_order_across_blocks(
    monkeypatch: pytest.MonkeyPatch, from_right: bool
) -> None:
    from flagquantum.runtime.executors.mps import identity_replay as replay
    from flagquantum.simulation.mps.observables import transfer_identity_environment

    generator = torch.Generator().manual_seed(102)
    sites = [
        torch.randn(2, 3, 2, 3, generator=generator, dtype=torch.complex128).transpose(
            1, 3
        )
        / 2.5
        for _ in range(27)
    ]
    seed = torch.randn(2, 3, 3, generator=generator, dtype=torch.complex128)
    calls: list[int] = []

    def run(
        environment: torch.Tensor, chunk: list[torch.Tensor], *, from_right: bool
    ) -> torch.Tensor:
        calls.append(len(chunk))
        return replay._transfer_prefixes(
            replay._pack_inputs(environment, chunk), from_right
        )[-1]

    monkeypatch.setattr(replay, "_replay_identity_block", run)
    expected = seed
    for site in sites:
        expected = transfer_identity_environment(expected, site, from_right=from_right)
    actual = replay.transfer_identity_run(seed, sites, from_right=from_right)
    assert calls == [24]
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("requests", [(), (2,), (1, 3), (0, 3)])
def test_shared_return_stops_before_last_contraction(
    requests: tuple[int, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    from flagquantum.runtime.executors.mps import reverse_observables as scan

    site = torch.tensor([1, 0], dtype=torch.complex128).reshape(1, 1, 2, 1)
    state = RankOwnedMPSState(
        4, 1, 0, 1, MPSConfig(), dict.fromkeys(range(4), site), ((0, 1, 2, 3),)
    )
    expected = mps_expectation_and_adjoints(state, {}, adjoint_qubits=requests)
    directions: list[bool] = []
    transfer = scan.transfer_identity_environment

    def trace(
        env: torch.Tensor, tensor: torch.Tensor, *, from_right: bool
    ) -> torch.Tensor:
        directions.append(from_right)
        return transfer(env, tensor, from_right=from_right)

    monkeypatch.setattr(scan, "transfer_identity_environment", trace)
    actual = mps_expectation_and_adjoints(
        state, {}, adjoint_qubits=requests, _shared_requests=True
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert directions == [False] * 4 + [True] * (3 - min(requests, default=3))


@pytest.mark.parametrize("from_right", [True, False])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_repeated_identity_refreshes_seed_and_site(
    device: str, from_right: bool, dtype: torch.dtype
) -> None:
    from flagquantum.runtime.executors.mps import identity_replay as replay
    from flagquantum.simulation.mps.observables import transfer_identity_environment

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    generator = torch.Generator(device=device).manual_seed(138)
    results = []
    for _ in range(2):
        site = (
            torch.randn(2, 4, 2, 4, device=device, dtype=dtype, generator=generator) / 3
        )
        seed = torch.randn(2, 4, 4, device=device, dtype=dtype, generator=generator)
        sites = [site] * replay.BLOCK
        expected = seed
        for s in sites:
            expected = transfer_identity_environment(expected, s, from_right=from_right)
        if device == "cuda":
            actual = replay._replay_identity_block(seed, sites, from_right=from_right)
            assert actual is not None
        else:
            actual = replay.transfer_identity_run(seed, sites, from_right=from_right)
            packed = replay._pack_inputs(seed, [site])
            assert packed.shape == (2, *site.shape)
            unpacked = replay._repeat_environment(
                packed[0, :, :, 0, :].contiguous(), packed[1], replay.BLOCK, from_right
            )
            torch.testing.assert_close(unpacked, actual, rtol=0, atol=0)
        results.append((actual, expected))
    for actual, expected in results:
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("from_right", [False, True])
def test_repeated_identity_keeps_mixed_block_and_gradient_path(
    monkeypatch: pytest.MonkeyPatch, from_right: bool
) -> None:
    from flagquantum.runtime.executors.mps import identity_replay as replay
    from flagquantum.simulation.mps.observables import transfer_identity_environment

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("unexpected repeated block")

    monkeypatch.setattr(replay, "_repeat_environment", unexpected)
    generator = torch.Generator().manual_seed(12)
    site = torch.randn(1, 3, 2, 3, dtype=torch.complex128, generator=generator) / 3
    seed = torch.eye(3, dtype=site.dtype).unsqueeze(0)
    for sites in (
        [site] * 15 + [site.conj()] + [site] * 16,
        [site.detach().requires_grad_()] * 9,
    ):
        expected = seed
        for tensor in sites:
            expected = transfer_identity_environment(
                expected, tensor, from_right=from_right
            )
        actual = replay.transfer_identity_run(seed, sites, from_right=from_right)
        torch.testing.assert_close(actual, expected)
        if sites[0].requires_grad:
            torch.testing.assert_close(
                torch.autograd.grad(actual.real.sum(), sites[0])[0],
                torch.autograd.grad(expected.real.sum(), sites[0])[0],
            )


@pytest.mark.parametrize("from_right", [False, True])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("uniform", [True, False])
def test_single_batch_identity_sweep(
    from_right: bool, dtype: torch.dtype, uniform: bool
) -> None:
    from flagquantum.runtime.executors.mps.identity_replay import transfer_identity_run
    from flagquantum.simulation.mps.observables import transfer_identity_environment

    generator = torch.Generator().manual_seed(114)
    bonds = (8,) * 10 if uniform else (1, 2, 4, 3, 2, 3, 5, 4, 3, 2)
    sites = [
        (torch.randn(1, right, 2, left, generator=generator, dtype=dtype) / 3)
        .transpose(1, 3)
        .requires_grad_()
        for left, right in zip(bonds, bonds[1:], strict=False)
    ]
    if from_right:
        sites.reverse()
    seed = (
        torch.eye(bonds[-1] if from_right else bonds[0], dtype=dtype)
        .unsqueeze(0)
        .requires_grad_()
    )
    actual = transfer_identity_run(seed, sites, from_right=from_right)
    expected = seed
    for site in sites:
        expected = transfer_identity_environment(expected, site, from_right=from_right)
    torch.testing.assert_close(actual, expected)
    actual_grads = torch.autograd.grad(actual.real.sum(), [seed, *sites])
    expected_grads = torch.autograd.grad(expected.real.sum(), [seed, *sites])
    torch.testing.assert_close(actual_grads, expected_grads)


@pytest.mark.parametrize("from_right", [False, True])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize(("batch", "bond"), [(1, 3), (1, 8), (2, 8)])
def test_repeated_cpu_private_outputs(
    monkeypatch: pytest.MonkeyPatch,
    from_right: bool,
    dtype: torch.dtype,
    batch: int,
    bond: int,
) -> None:
    from flagquantum.runtime.executors.mps import identity_replay as replay

    generator = torch.Generator().manual_seed(119)
    site = (
        torch.randn(batch, bond, 2, bond, generator=generator, dtype=dtype)
        / (2 * bond) ** 0.5
    )
    seed = torch.randn(batch, bond, bond, generator=generator, dtype=dtype).mT
    inputs = seed.clone(), site.clone()
    ref = replay._repeat_environment(seed, site, 17, from_right)
    outputs: list[torch.Tensor] = []
    name = "mm" if batch == 1 and bond >= 8 else "bmm"
    product = getattr(torch, name)

    def record(
        left: torch.Tensor, right: torch.Tensor, *, out: torch.Tensor
    ) -> torch.Tensor:
        outputs.append(out)
        product(left, right, out=out)
        return out

    monkeypatch.setattr(torch, name, record)
    actual = replay.transfer_identity_run(seed, [site] * 17, from_right=from_right)
    assert len(outputs) == 34
    assert all(output is outputs[i % 2] for i, output in enumerate(outputs))
    assert len({t.data_ptr() for t in (seed, site, *outputs)}) == 4
    torch.testing.assert_close((seed, site), inputs, rtol=0, atol=0)
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)


@pytest.mark.parametrize("from_right", [False, True])
def test_repeated_cpu_preserves_forward_derivatives(from_right: bool) -> None:
    from flagquantum.runtime.executors.mps import identity_replay as replay

    generator = torch.Generator().manual_seed(120)
    site = torch.randn(1, 8, 2, 8, generator=generator, dtype=torch.complex128) / 4
    seed = torch.eye(8, dtype=site.dtype).unsqueeze(0)
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(site, torch.ones_like(site))
        ref = replay._repeat_environment(seed, dual, 8, from_right)
        actual = replay.transfer_identity_run(seed, [dual] * 8, from_right=from_right)
        torch.testing.assert_close(
            torch.autograd.forward_ad.unpack_dual(actual),
            torch.autograd.forward_ad.unpack_dual(ref),
        )


@pytest.mark.parametrize("custom", [False, True])
def test_zero_scan_uses_only_local_insertions_and_requested_sites(custom: bool) -> None:
    from unittest.mock import patch

    from flagquantum.runtime.executors.mps import reverse_observables as scan

    class Custom(dict[int, str]):
        def get(self, key: int, default: str = "i") -> str:
            return "x" if key == 4 else super().get(key, default)

    seed = torch.tensor([1, 0], dtype=torch.complex128).reshape(1, 1, 2, 1)
    sites = dict.fromkeys(range(64), seed)
    sites[3] = torch.tensor([0, 1], dtype=seed.dtype).reshape_as(seed)
    state = RankOwnedMPSState(64, 1, 0, 1, MPSConfig(), sites, (tuple(sites),))
    operators = {12: "i", 3: "Z", 1: "z"}
    observable = Custom(operators) if custom else operators
    requested = (3, 6)
    expected = scan.mps_expectation_and_adjoints(
        state, observable, adjoint_qubits=requested
    )

    with patch.object(scan, "_scan_pauli_sites", wraps=scan._scan_pauli_sites) as calls:
        actual = scan.mps_expectation_and_adjoints(
            state, observable, adjoint_qubits=requested, _untouched_zero=True
        )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(calls.call_args_list) == 2
    for call in calls.call_args_list:
        assert len(call.args[1]) == (64 if custom else 4)
        assert call.kwargs["sites"] == ((1, 3, 4, 6) if custom else (1, 3, 6))


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("bond", [15, 16, 33, 64, 128, 129])
@pytest.mark.parametrize("batch", [1, 2, 3])
def test_repeated_right_operand_layout(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, bond: int, batch: int
) -> None:
    from flagquantum.runtime.executors.mps import identity_replay as replay

    generator = torch.Generator().manual_seed(123)
    site = (
        torch.randn(batch, bond, 2, bond, generator=generator, dtype=dtype)
        / (2 * bond) ** 0.5
    )
    seed = torch.randn(batch, bond, bond, generator=generator, dtype=dtype).mT
    inputs = seed.clone(), site.clone()
    monkeypatch.setattr(replay, "_PACK_RIGHT", False)
    expected = replay.transfer_identity_run(seed, [site] * 8, from_right=True)
    monkeypatch.setattr(replay, "_PACK_RIGHT", True)
    operands: list[torch.Tensor] = []
    product = torch.mm if batch == 1 else torch.bmm

    def record(
        left: torch.Tensor, right: torch.Tensor, *, out: torch.Tensor
    ) -> torch.Tensor:
        operands.append(left if len(operands) % 2 == 0 else right)
        return product(left, right, out=out)

    monkeypatch.setattr(torch, "mm" if batch == 1 else "bmm", record)
    actual = replay.transfer_identity_run(seed, [site] * 8, from_right=True)
    assert len(operands) == 16
    assert all(t is operands[i % 2] for i, t in enumerate(operands))
    packed = 16 <= bond <= 128
    assert operands[0].mT.is_contiguous() == packed
    assert operands[1].is_contiguous() == packed
    torch.testing.assert_close((seed, site), inputs, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected)


def test_batch_views_preserve_shared_sites_and_sample_order() -> None:
    from flagquantum.runtime.executors.mps.reverse_observables import _batch_views

    site = torch.randn(7, 3, 2, 3, dtype=torch.complex128)
    tensors = {0: site, 1: site, 2: site.conj(), 3: site.clone()}
    chunks = [_batch_views(tensors, a, b) for a, b in ((0, 2), (2, 4), (4, 7))]
    for part in chunks:
        assert part[0] is part[1]
        assert part[2] is not part[0] and part[3] is not part[0]
    for q, original in tensors.items():
        actual = torch.cat([part[q] for part in chunks])
        torch.testing.assert_close(actual, original, rtol=0, atol=0)


def test_reuse_vote_requires_long_contiguous_runs_in_site_order() -> None:
    from flagquantum.runtime.executors.mps.reverse import _has_repeated_cpu_sites

    tile = torch.zeros(16, 4, 2, 4, dtype=torch.complex64)
    ownership = tuple(tuple(range(start, start + 32)) for start in range(0, 128, 32))
    sites = ownership[1]
    # Interleave insertion order. Three groups of eight reach the threshold.
    blocks = [tile.view_as(tile) for _ in range(3)]
    tensors = {
        q: blocks[i // 8] if i < 24 else tile.view_as(tile)
        for parity in (0, 1)
        for i, q in enumerate(sites)
        if i % 2 == parity
    }
    state = RankOwnedMPSState(128, 16, 1, 4, MPSConfig(), tensors, ownership)
    assert _has_repeated_cpu_sites(state)
    tensors[sites[0]] = tile.view_as(tile)
    assert not _has_repeated_cpu_sites(state)
    # Shared storage alone cannot enable the packed path.
    transposed = tile.transpose(1, 3)
    tensors.update(dict.fromkeys(sites, transposed))
    assert not _has_repeated_cpu_sites(state)


@pytest.mark.parametrize("from_right", [False, True])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_batched_identity_tiles_preserve_order_across_bond_change(
    monkeypatch: pytest.MonkeyPatch, from_right: bool, dtype: torch.dtype
) -> None:
    from flagquantum.runtime.executors.mps import identity_replay as replay
    from flagquantum.simulation.mps.observables import transfer_identity_environment

    rng = torch.Generator().manual_seed(137)

    def tensor(left: int, right: int) -> torch.Tensor:
        return torch.randn(2, left, 2, right, dtype=dtype, generator=rng) / 4

    first, last = tensor(3, 3), tensor(5, 5)
    sites = [first] * 4 + [first.conj()] * 3 + [tensor(3, 5)] + [last] * 6
    if from_right:
        sites.reverse()
    seed = torch.eye(5 if from_right else 3, dtype=dtype).expand(2, -1, -1)
    expected = seed
    for site in sites:
        expected = transfer_identity_environment(expected, site, from_right=from_right)
    repeat = replay._repeat_cpu
    counts: list[int] = []

    def record(
        env: torch.Tensor, site: torch.Tensor, count: int, right: bool
    ) -> torch.Tensor:
        counts.append(count)
        return repeat(env, site, count, right)

    monkeypatch.setattr(replay, "_repeat_cpu", record)
    actual = replay.transfer_identity_run(seed, sites, from_right=from_right)
    assert counts == ([6, 4] if from_right else [4, 6])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("from_right", [False, True])
def test_batched_identity_tiles_keep_derivatives_after_first_tile(
    from_right: bool,
) -> None:
    from flagquantum.runtime.executors.mps import identity_replay as replay
    from flagquantum.simulation.mps.observables import transfer_identity_environment

    rng = torch.Generator().manual_seed(138)
    fixed, active = (
        torch.randn(2, 2, 4, 2, 4, generator=rng, dtype=torch.complex128) / 3
    )
    seed = torch.eye(4, dtype=fixed.dtype).expand(2, -1, -1)

    def compare(middle: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sites = [fixed] * 4 + [middle] * 4 + [fixed] * 4
        ref = seed
        for site in sites:
            ref = transfer_identity_environment(ref, site, from_right=from_right)
        actual = replay.transfer_identity_run(seed, sites, from_right=from_right)
        torch.testing.assert_close(actual, ref)
        return actual, ref

    variable = active.detach().requires_grad_()
    result, expected = compare(variable)
    torch.testing.assert_close(
        torch.autograd.grad(result.real.sum(), variable),
        torch.autograd.grad(expected.real.sum(), variable),
    )
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(active, torch.ones_like(active))
        result, expected = compare(dual)
        torch.testing.assert_close(
            torch.autograd.forward_ad.unpack_dual(result).tangent,
            torch.autograd.forward_ad.unpack_dual(expected).tangent,
        )


@pytest.mark.parametrize("from_right", [False, True])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_distinct_cpu_scan_preserves_order_and_derivatives(
    from_right: bool, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flagquantum.runtime.executors.mps import identity_replay as replay
    from flagquantum.simulation.mps.observables import transfer_identity_environment

    gen = torch.Generator().manual_seed(148)
    sites = [torch.randn(2, 8, 2, 8, generator=gen, dtype=dtype) / 4 for _ in range(17)]
    seed = torch.randn(2, 8, 8, generator=gen, dtype=dtype, requires_grad=True)
    calls = []
    packed = replay._batched_cpu_run

    def record(
        env: torch.Tensor, block: list[torch.Tensor], right: bool
    ) -> torch.Tensor:
        calls.append(len(block))
        return packed(env, block, right)

    monkeypatch.setattr(replay, "_batched_cpu_run", record)

    def compare() -> tuple[torch.Tensor, torch.Tensor]:
        ref = seed
        for site in sites:
            ref = transfer_identity_environment(ref, site, from_right=from_right)
        actual = replay.transfer_identity_run(seed, sites, from_right=from_right)
        torch.testing.assert_close(actual, ref, atol=0, rtol=0)
        return actual, ref

    actual, ref = compare()
    torch.testing.assert_close(
        torch.autograd.grad(actual.real.sum(), seed),
        torch.autograd.grad(ref.real.sum(), seed),
    )
    with torch.autograd.forward_ad.dual_level():
        sites[9] = torch.autograd.forward_ad.make_dual(
            sites[9], torch.ones_like(sites[9])
        )
        actual, ref = compare()
        torch.testing.assert_close(
            torch.autograd.forward_ad.unpack_dual(actual).tangent,
            torch.autograd.forward_ad.unpack_dual(ref).tangent,
        )
    sites[9].requires_grad_()
    actual, ref = compare()
    torch.testing.assert_close(
        torch.autograd.grad(actual.real.sum(), sites[9]),
        torch.autograd.grad(ref.real.sum(), sites[9]),
    )
    assert calls == [17, 17]


@pytest.mark.parametrize("batch,expected", [(2, True), (3, False)])
def test_distinct_cpu_scan_bounds_packed_storage(
    batch: int, expected: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flagquantum.runtime.executors.mps import identity_replay as replay

    seed = torch.eye(16, dtype=torch.complex64).expand(batch, -1, -1)
    sites = [torch.zeros(batch, 16, 2, 16, dtype=seed.dtype) for _ in range(32)]
    sentinel = torch.ones_like(seed)
    monkeypatch.setattr(replay, "_batched_cpu_run", lambda *args: sentinel)
    result = replay.transfer_identity_run(seed, sites, from_right=True)
    assert (result is sentinel) == expected


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("target", [None, 0.125])
@pytest.mark.parametrize("last", [0, 32, 33])
def test_local_pauli_join_reuses_return_environment(
    dtype: torch.dtype, target: float | None, last: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flagquantum.runtime.executors.mps import reverse_observables as scan

    gen = torch.Generator().manual_seed(151)
    n = 65
    sites = {}
    for q in range(n):
        left, right = (2 if q else 1), (2 if q < n - 1 else 1)
        matrix = torch.randn(3, 2 * left, right, dtype=dtype, generator=gen)
        sites[q] = torch.linalg.qr(matrix).Q.reshape(3, left, 2, right)
    state = RankOwnedMPSState(n, 3, 0, 1, MPSConfig(), sites, (tuple(range(n)),))
    observable = {0: "y", 27: "x", 62: "z"}
    requests = (0, last)
    expected, gradients = mps_expectation_and_adjoints(
        state, observable, target, adjoint_qubits=requests
    )
    visits: list[int] = []
    transfer = scan.transfer_mps_operator_environment

    def record(
        env: torch.Tensor, site: torch.Tensor, operator: torch.Tensor
    ) -> torch.Tensor:
        if site.untyped_storage() is sites[62].untyped_storage():
            visits.append(62)
        return transfer(env, site, operator)

    monkeypatch.setattr(scan, "transfer_mps_operator_environment", record)
    actual, adjoints = mps_expectation_and_adjoints(
        state,
        observable,
        target,
        adjoint_qubits=requests,
        _shared_requests=True,
        _batch_parts=2,
    )
    assert visits == ([62, 62] if target is not None or last > 32 else [])
    torch.testing.assert_close(actual, expected)
    for q in requests:
        torch.testing.assert_close(adjoints[q], gradients[q], rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("residual", [False, True])
def test_packed_pauli_rows_keep_operator_bonds_and_weights(
    dtype: torch.dtype, residual: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flagquantum.runtime.executors.mps import reverse_observables as scan

    n, batch = 40, 3
    gen = torch.Generator().manual_seed(156)
    bonds = [1] + [2, 3] * 19 + [2, 1]
    sites = {}
    for q in range(n):
        matrix = torch.randn(
            batch, bonds[q] * 2, bonds[q + 1], generator=gen, dtype=dtype
        )
        sites[q] = (
            torch.linalg.qr(matrix)
            .Q.contiguous()
            .reshape(batch, bonds[q], 2, bonds[q + 1])
        )
    state = RankOwnedMPSState(n, batch, 0, 1, MPSConfig(), sites, (tuple(range(n)),))
    ops = {q: ("x", "y", "z", "i")[q % 4] for q in range(n)}
    target = torch.tensor([0.25, -0.125, 0.5]) if residual else None
    expected, grads = mps_expectation_and_adjoints(state, ops, target)
    sizes = []
    adjoint = scan.mps_local_observable_adjoint

    def record(
        tensor: torch.Tensor,
        left: torch.Tensor,
        right: torch.Tensor,
        operator: torch.Tensor,
        weights: torch.Tensor,
        **kwargs: bool,
    ) -> torch.Tensor:
        sizes.append(tensor.shape[0])
        return adjoint(tensor, left, right, operator, weights, **kwargs)

    monkeypatch.setattr(scan, "mps_local_observable_adjoint", record)
    actual, packed = mps_expectation_and_adjoints(
        state, ops, target, _shared_requests=True
    )
    assert sum(sizes) == batch * n
    assert batch in sizes and max(sizes) == 8 * batch
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert packed.keys() == grads.keys()
    for q in sites:
        torch.testing.assert_close(packed[q], grads[q], rtol=0, atol=0)
    snapshot = packed[5].clone()
    packed[1].zero_()
    assert torch.equal(packed[5], snapshot)


def test_packed_pauli_rows_bound_inputs_and_reject_short_groups() -> None:
    from flagquantum.runtime.executors.mps.reverse_observables import (
        _packed_pauli_adjoints,
    )

    for count, batch, eligible in ((3, 1, False), (4, 16, True), (4, 17, False)):
        site = torch.zeros(batch, 16, 2, 16, dtype=torch.complex128)
        env = torch.eye(16, dtype=site.dtype).expand(batch, -1, -1).contiguous()
        identity = torch.eye(2, dtype=site.dtype)
        sites = list(range(count))
        envs = dict.fromkeys(sites, env)
        packed = _packed_pauli_adjoints(
            sites,
            dict.fromkeys(sites, site),
            envs,
            envs,
            dict.fromkeys(sites, identity),
            identity,
            torch.ones(batch, dtype=torch.float64),
        )
        assert bool(packed) == eligible


@pytest.mark.parametrize("strided", [0, 1, 2])
def test_packed_pauli_rows_leave_strided_operands_in_place(strided: int) -> None:
    from flagquantum.runtime.executors.mps.reverse_observables import (
        _packed_pauli_adjoints,
    )

    site = torch.zeros(2, 8, 2, 8, dtype=torch.complex64)
    env = torch.zeros(2, 8, 8, dtype=site.dtype)
    sites = list(range(5))
    operands = [dict.fromkeys(sites, t) for t in (site, env, env)]
    value = operands[strided][2]
    operands[strided][2] = torch.stack((value, value), -1)[..., 0]
    identity = torch.eye(2, dtype=site.dtype)
    packed = _packed_pauli_adjoints(
        sites,
        operands[0],
        operands[1],
        operands[2],
        dict.fromkeys(sites, identity),
        identity,
        torch.ones(2),
    )
    assert set(packed) == {0, 1, 3, 4}

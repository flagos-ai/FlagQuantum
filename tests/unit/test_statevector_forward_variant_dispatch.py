from collections.abc import Callable
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from flagquantum.simulation.statevector import forward_variant_dispatch as dispatch

pytestmark = pytest.mark.unit

_FLAG = "FQ_STATEVECTOR_FLAGTREE_VARIANTS"


@pytest.mark.parametrize(
    ("switch", "provenance", "enabled"),
    [
        (None, ("flagtree", "0.1", "flagtree", "resolved"), False),
        ("off", ("flagtree", "0.1", "flagtree", "resolved"), False),
        ("1", ("triton", "3.4", "direct", "resolved"), False),
        ("1", (None, None, "unknown", "ambiguous"), False),
        ("1", ("flagtree", "0.1", "flagtree", "resolved"), True),
    ],
)
def test_compiler_and_opt_in_are_required(monkeypatch, switch, provenance, enabled):
    monkeypatch.setattr(dispatch, "triton_compiler_provenance", lambda: provenance)
    if switch is None:
        monkeypatch.delenv(_FLAG, raising=False)
    else:
        monkeypatch.setenv(_FLAG, switch)
    assert dispatch._variants_enabled() is enabled


@pytest.mark.parametrize(
    ("operation", "wires", "symbol", "dtype"),
    [
        ("matrix", (1,), "apply_1q", torch.complex64),
        ("matrix", (1,), "apply_fp64_1q", torch.complex128),
        ("matrix", (2, 0), "apply_2q", torch.complex64),
        ("matrix", (2, 0), "apply_fp64_2q", torch.complex128),
        ("cx", (2, 0), "apply_cx_inplace", torch.complex128),
        ("swap", (0, 2), "apply_swap_inplace", torch.complex64),
    ],
)
def test_catalog_selects_replaceable_launcher(
    monkeypatch, operation, wires, symbol, dtype
):
    monkeypatch.setattr(dispatch, "_variants_enabled", lambda: True)
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(dispatch, "is_supported_matrix", lambda *_, **__: True)
    monkeypatch.setattr(dispatch, "is_supported_state", lambda *_, **__: True)
    state = torch.zeros(2, 8, dtype=dtype)
    width = 1 << len(wires)
    matrix = torch.ones(2, width, width, dtype=dtype)
    expected_bits = tuple(2 - wire for wire in wires)

    def launcher(operand, *args):
        if operation == "matrix":
            assert operand is state
            assert args[0] is matrix
            assert args[1:] == expected_bits
            return operand + 1
        assert args == expected_bits
        assert operand is not state
        return operand.fill_(1)

    def load(implementation):
        expected_module = "permutation"
        if operation == "matrix":
            expected_module = (
                "batched_matrix._double"
                if dtype == torch.complex128
                else "batched_matrix._single"
            )
        assert (
            implementation.module
            == f"flagquantum.simulation.kernels.triton.statevector.{expected_module}"
        )
        assert implementation.symbol == symbol
        return launcher

    monkeypatch.setattr(dispatch, "_load_cataloged_tensor_kernel", load)
    if operation == "matrix":
        result = dispatch._try_apply_batched_matrix(state, matrix, wires, 3)
    else:
        result = dispatch._try_apply_packed_permutation(state, operation, wires, 3)
    torch.testing.assert_close(result, torch.ones_like(state))
    torch.testing.assert_close(state, torch.zeros_like(state))


def test_cpu_and_gradient_operands_do_not_load_accelerator(monkeypatch):
    monkeypatch.setattr(dispatch, "_variants_enabled", lambda: True)
    monkeypatch.setattr(
        dispatch,
        "_load_cataloged_tensor_kernel",
        lambda _: pytest.fail("unexpected GPU import"),
    )
    state = torch.zeros(2, 8, dtype=torch.complex64, requires_grad=True)
    matrix = torch.ones(2, 2, 2, dtype=torch.complex64, requires_grad=True)
    assert dispatch._try_apply_batched_matrix(state, matrix, (1,), 3) is None
    assert dispatch._try_apply_packed_permutation(state, "cx", (1, 0), 3) is None


@pytest.mark.parametrize(
    ("owner", "version", "backend", "arch", "index", "stream", "accepted"),
    [
        ("flagtree", "0.7.0+ascend3.5", "npu", "Ascend910_9382", 0, 42, True),
        ("flagtree", "0.7.0+ascend3.5", "npu", "Ascend910_9382", 0, 0, False),
        ("flagtree", "0.7.0+ascend3.5", "npu", "Ascend910_9382", 0, 43, False),
        ("flagtree", "0.7.0+ascend3.5", "cuda", "Ascend910_9382", 0, 42, False),
        ("flagtree", "0.7.0+ascend3.5", "npu", "Ascend910B", 0, 42, False),
        ("flagtree", "0.7.0+ascend3.5", "npu", "Ascend910_9382", 1, 42, False),
        ("flagtree", "0.7.0", "npu", "Ascend910_9382", 0, 42, False),
        ("triton", "0.7.0+ascend3.5", "npu", "Ascend910_9382", 0, 42, False),
    ],
)
def test_ascend_910c_target_gate(
    monkeypatch: pytest.MonkeyPatch,
    owner: str,
    version: str,
    backend: str,
    arch: str,
    index: int,
    stream: int,
    accepted: bool,
) -> None:
    active = SimpleNamespace(
        get_current_target=lambda: SimpleNamespace(backend=backend, arch=arch),
        get_current_device=lambda: index,
        get_current_stream=lambda _: stream,
    )
    triton = SimpleNamespace(runtime=SimpleNamespace(driver=SimpleNamespace(active=active)))
    modules = {
        "triton": triton,
        "torch_fl.accelerator.ascend.acl_stream": SimpleNamespace(
            current_acl_raw_stream=lambda _: 42
        ),
    }
    monkeypatch.setattr(dispatch, "import_module", modules.__getitem__)
    monkeypatch.setattr(torch.accelerator, "device_index", lambda _: nullcontext())
    monkeypatch.setattr(
        dispatch, "triton_compiler_provenance", lambda: (owner, version, owner, "resolved")
    )
    assert dispatch._matches_ascend_910c(torch.device("privateuseone:0")) is accepted


@pytest.mark.parametrize(
    ("enabled", "matches_target"), [(False, True), (True, False), (True, True)]
)
def test_flagos_1q_dispatch_is_opt_in(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, matches_target: bool
) -> None:
    device = SimpleNamespace(type="flagos", index=0)
    state = SimpleNamespace(device=device, dtype=torch.complex64, shape=(2, 8))
    matrix = object()
    result = torch.empty(2, 8, dtype=torch.complex64)
    monkeypatch.setenv("FQ_STATEVECTOR_FLAGTREE_ASCEND_1Q", str(int(enabled)))

    def valid_inputs(*_args: object, device_type: str) -> bool:
        assert enabled and device_type == "flagos"
        return True

    def load(
        implementation: dispatch.KernelImplementation,
    ) -> Callable[[object, object, int], torch.Tensor]:
        assert enabled and matches_target
        assert implementation.implementation_id == "FQKI-TRITON-SV-022-A"
        assert "flagos" in implementation.devices

        def launch(operand: object, operator: object, target: int) -> torch.Tensor:
            assert operand is state and operator is matrix and target == 1
            return result

        return launch

    monkeypatch.setattr(dispatch, "_matches_ascend_910c", lambda _: matches_target)
    monkeypatch.setattr(dispatch, "is_supported_matrix", valid_inputs)
    monkeypatch.setattr(dispatch, "_load_cataloged_tensor_kernel", load)
    assert dispatch._try_apply_batched_matrix(state, matrix, (1,), 3) is (
        result if enabled and matches_target else None
    )
    assert dispatch._try_apply_batched_matrix(state, matrix, (1, 0), 3) is None

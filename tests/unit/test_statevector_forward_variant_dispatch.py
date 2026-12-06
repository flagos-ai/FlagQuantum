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
    ("operation", "wires", "symbol"),
    [
        ("matrix", (1,), "apply_batched_matrix_1q"),
        ("matrix", (2, 0), "apply_batched_matrix_2q"),
        ("cx", (2, 0), "apply_packed_cx_inplace"),
        ("swap", (0, 2), "apply_tiled_swap_inplace"),
    ],
)
def test_catalog_selects_replaceable_launcher(monkeypatch, operation, wires, symbol):
    monkeypatch.setattr(dispatch, "_variants_enabled", lambda: True)
    monkeypatch.setattr(dispatch, "is_supported_matrix", lambda *_: True)
    monkeypatch.setattr(dispatch, "is_supported_state", lambda *_: True)
    state = torch.zeros(2, 8, dtype=torch.complex64)
    width = 1 << len(wires)
    matrix = torch.ones(2, width, width, dtype=torch.complex64)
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

    def load(module):
        expected_module = "batched_matrix" if operation == "matrix" else "permutation"
        assert (
            module
            == f"flagquantum.simulation.kernels.triton.statevector.{expected_module}"
        )
        return SimpleNamespace(**{symbol: launcher})

    monkeypatch.setattr(dispatch, "import_module", load)
    if operation == "matrix":
        result = dispatch._try_apply_batched_matrix(state, matrix, wires, 3)
    else:
        result = dispatch._try_apply_packed_permutation(state, operation, wires, 3)
    torch.testing.assert_close(result, torch.ones_like(state))
    torch.testing.assert_close(state, torch.zeros_like(state))


def test_cpu_and_gradient_operands_do_not_load_accelerator(monkeypatch):
    monkeypatch.setattr(dispatch, "_variants_enabled", lambda: True)
    monkeypatch.setattr(
        dispatch, "import_module", lambda _: pytest.fail("unexpected GPU import")
    )
    state = torch.zeros(2, 8, dtype=torch.complex64, requires_grad=True)
    matrix = torch.ones(2, 2, 2, dtype=torch.complex64, requires_grad=True)
    assert dispatch._try_apply_batched_matrix(state, matrix, (1,), 3) is None
    assert dispatch._try_apply_packed_permutation(state, "cx", (1, 0), 3) is None

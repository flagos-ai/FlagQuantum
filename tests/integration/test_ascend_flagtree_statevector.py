"""Real-device validation for the experimental FlagTree Ascend launcher."""

from __future__ import annotations

import importlib
import os
from unittest.mock import patch

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.gpu]


def test_ascend_flagtree_batched_1q_on_nondefault_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if os.environ.get("FLAGQUANTUM_TEST_ASCEND_910C") != "1":
        pytest.skip("requires the documented Ascend 910C stack")
    importlib.import_module("torch_fl")
    import torch
    from torch_fl.accelerator.ascend.acl_stream import current_acl_raw_stream

    import flagquantum as fq
    from flagquantum.simulation.kernels.triton.statevector.batched_matrix import _single
    from flagquantum.simulation.statevector import forward_variant_dispatch as dispatch

    device = torch.device("flagos:0")
    assert torch.flagos.is_available(), "Torch-FL could not initialize the Ascend runtime"
    torch.flagos.init()
    assert dispatch._matches_ascend_910c(device)
    monkeypatch.setenv("FQ_STATEVECTOR_FLAGTREE_ASCEND_1Q", "1")
    circuit = fq.Circuit(3, bsz=3, dtype=torch.complex64).rx(
        1, theta=torch.tensor([0.2, -0.7, 1.1], dtype=torch.float32)
    )
    expected = fq.run(
        circuit,
        options=fq.ExecutionOptions(mode="statevector", backend="pytorch", device="cpu"),
    ).state
    assert expected is not None
    options = fq.ExecutionOptions(
        mode="statevector",
        backend="pytorch",
        device="flagos:0",
        precision="complex64",
        allow_backend_fallback=False,
    )
    driver = _single.triton.runtime.driver.active
    with torch.accelerator.device_index(0):
        original_stream = current_acl_raw_stream(0)
        stream = torch.flagos.Stream(device=0)
        with torch.flagos.stream(stream), patch.object(
            _single, "apply_1q", wraps=_single.apply_1q
        ) as launch:
            assert driver.get_current_stream(0) == current_acl_raw_stream(0) != original_stream
            actual = fq.run(circuit, options=options).state
            launch.assert_called_once()
        stream.synchronize()
    assert actual is not None
    assert actual.device == device
    assert actual.dtype == torch.complex64
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-5, atol=2e-5)

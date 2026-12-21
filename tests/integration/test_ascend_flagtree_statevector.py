"""Real-device validation for the experimental FlagTree Ascend launcher."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.gpu]


@pytest.mark.parametrize("wires", [(0, 1), (0, 2), (2, 0)])
@pytest.mark.parametrize("enable_capability", [True, False])
def test_ascend_flagtree_batched_gates_on_nondefault_stream(
    monkeypatch: pytest.MonkeyPatch,
    wires: tuple[int, int],
    enable_capability: bool,
) -> None:
    if (
        os.environ.get("FLAGQUANTUM_TEST_ASCEND") != "1"
        and os.environ.get("FLAGQUANTUM_TEST_ASCEND_910C") != "1"
    ):
        pytest.skip("requires the documented Ascend stack")
    pytest.importorskip("torch_fl")
    import torch
    from torch_fl.accelerator.ascend import acl_stream

    import flagquantum as fq
    from flagquantum.simulation.kernels.triton.statevector.batched_matrix import _single
    from flagquantum.simulation.statevector import forward_variant_dispatch as dispatch

    device = torch.device("flagos:0")
    assert (
        torch.flagos.is_available()
    ), "Torch-FL could not initialize the Ascend runtime"
    torch.flagos.init()
    assert dispatch._matches_ascend(device)
    if not enable_capability:
        monkeypatch.setattr(
            acl_stream, "supports_selected_stream_blocking_copies", lambda: False
        )
    circuit = (
        fq.Circuit(3, bsz=3, dtype=torch.complex64)
        .rx(wires[0], theta=torch.tensor([0.2, -0.7, 1.1], dtype=torch.float32))
        .crx(*wires, theta=torch.tensor([0.4, 0.6, -0.9], dtype=torch.float32))
    )
    expected = fq.run(
        circuit,
        options=fq.ExecutionOptions(
            method="statevector", backend="pytorch", device="cpu"
        ),
    ).state
    assert expected is not None
    options = fq.ExecutionOptions(
        method="statevector",
        backend="pytorch",
        device="flagos:0",
        precision="complex64",
        allow_backend_fallback=False,
    )
    driver = _single.triton.runtime.driver.active
    with torch.accelerator.device_index(0):
        original_stream = acl_stream.current_acl_raw_stream(0)
        stream = torch.flagos.Stream(device=0)
        with (
            torch.flagos.stream(stream),
            patch.object(_single, "apply_1q", wraps=_single.apply_1q) as launch_1q,
            patch.object(_single, "apply_2q", wraps=_single.apply_2q) as launch_2q,
        ):
            assert (
                driver.get_current_stream(0)
                == acl_stream.current_acl_raw_stream(0)
                != original_stream
            )
            actual = fq.run(circuit, options=options).state
            if enable_capability:
                launch_1q.assert_called_once()
                launch_2q.assert_called_once()
                assert launch_2q.call_args.args[2:] == tuple(2 - wire for wire in wires)
            else:
                launch_1q.assert_not_called()
                launch_2q.assert_not_called()
            assert actual is not None
            assert actual.device == device
            assert actual.dtype == torch.complex64
            readback = actual.cpu()
    torch.testing.assert_close(readback, expected, rtol=2e-5, atol=2e-5)

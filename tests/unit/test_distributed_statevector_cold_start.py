"""Check default distributed imports in a fresh interpreter."""

import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit


def test_default_distributed_forward_defers_topology_imports() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import torch
import flagquantum as fq
import flagquantum.runtime as runtime

circuit = fq.Circuit(4).h(0).cx(0, 3)
options = dict(mode="distributed_statevector", device="cpu", world_size=1)
plain = runtime.run_native(circuit, **options)
assert "flagquantum.compiler.pipeline" not in sys.modules
assert "flagquantum.compiler.topology.routing" not in sys.modules
assert "flagquantum.compiler.optimization.pipeline" not in sys.modules

routed = runtime.run_native(circuit, coupling_map=[(0, 1), (1, 2), (2, 3)], **options)
assert "flagquantum.compiler.topology.routing" in sys.modules
for result in (plain, routed):
    torch.testing.assert_close(result.shard_state.amplitudes, circuit.state())

from flagquantum.runtime.execution import compile_program
from flagquantum.compiler import compile
ir = circuit.to_ir()
assert compile_program(ir, coupling_map=None, optimize=False) == compile(ir, optimize=False)
""",
        ],
        env={
            **os.environ,
            "FQ_DISTRIBUTED_PROFILE": "production",
            "WORLD_SIZE": "1",
            "LOCAL_WORLD_SIZE": "1",
        },
        check=True,
        timeout=60,
    )

"""Exercise physical fault locations and the trained logical replay."""

import math
from dataclasses import replace

import pytest
import torch

import flagquantum as fq
from examples.training.sharded_twin_routing import training_workflow
from flagquantum.errors import ValidationError
from flagquantum.qec.codes import RotatedSurfaceCode
from flagquantum.qec.decoders._ai.adaptive_parity import AdaptiveParity
from flagquantum.qec.decoders._ai.surface_pairs import signatures, surface_dem
from flagquantum.qec.execution.logical_vqe import _encode, _trajectory, logical_replay
from flagquantum.qec.logical import derive_anticommuting_logical_product
from flagquantum.runtime.unified import UnifiedRuntime
from tests.integration.test_unified_runtime import request

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("distance", [3, 5, 7])
def test_single_faults(distance: int) -> None:
    code = RotatedSurfaceCode(distance)
    n = distance**2
    checks = signatures(code, torch.device("cpu"))
    support = list(code.logical_observables[0].z_qubits)
    decoder = AdaptiveParity(surface_dem(code, (0.02,) * n), bond=32)
    # One row per stage, patch and wire, then one undetectable control X.
    size = 9 * n + 1
    bits = torch.randint(
        2, (size, 3), generator=torch.Generator().manual_seed(99)
    ).bool()
    data = _encode(code, bits, torch.Generator().manual_seed(14))
    assert not (data.to(torch.int8) @ checks % 2).any()
    assert torch.equal(data[:, :, support].sum(2) % 2, bits)
    faults = torch.zeros(3, size, 3, n, dtype=torch.bool)
    for i in range(size - 1):
        faults[i // (3 * n), i, (i // n) % 3, i % n] = True
    faults[0, -1, 0, list(derive_anticommuting_logical_product(code).x_qubits)] = True
    reads = torch.zeros(2, 3, size, 3, checks.shape[1], dtype=torch.bool)
    reads[:, 0] = True
    ideal, _, raw, corrected, joint = _trajectory(
        bits,
        data,
        checks,
        support,
        decoder,
        faults,
        reads,
        torch.zeros(3, size, 3, dtype=torch.bool),
        torch.full((checks.shape[1],), 0.03, dtype=torch.float64),
    )
    assert torch.equal(ideal, bits[:, 0] ^ bits[:, 1] ^ bits[:, 2])
    assert (raw[:-1] != ideal[:-1]).any()
    assert torch.equal(ideal[:-1], corrected[:-1])
    assert corrected[-1] != ideal[-1]
    assert torch.equal(corrected, joint)


def test_noiseless_and_invalid_inputs() -> None:
    job = training_workflow()
    ir = job.circuit.bind_parameters({"theta": math.pi, "phi": 0.0}).to_ir()
    args = dict(
        energy=-1.0,
        distance=3,
        data_rates=(0.0,) * 9,
        check_rates=(0.0,) * 4,
        shots=2051,
        seed=7,
    )
    row = logical_replay(ir, job.observable, **args)
    assert all(x["energy"] == -1 and x["flips"] == 0 for x in row["results"].values())
    with pytest.raises(ValidationError, match="requires"):
        logical_replay(ir, fq.Z(1), **args)
    with pytest.raises(ValidationError, match="requires"):
        logical_replay(
            replace(ir, instructions=ir.instructions[:-1]), job.observable, **args
        )
    with pytest.raises(ValidationError, match="energy"):
        logical_replay(ir, job.observable, **dict(args, energy=0.0))


def test_trained_replay() -> None:
    pytest.importorskip("stim")
    output = UnifiedRuntime("cpu").run(**request(), logical=True)
    assert output is not None
    report = output.report
    row = report["logical_vqe"]
    assert row["reference_energy"] == report["verification"]["energy"]
    assert row["angles"] == pytest.approx(
        [report["training"]["parameters"][name] for name in ("theta", "phi")]
    )
    assert row["shots"] == 67 and row["seed"] == 13002
    assert row["resources"]["transversal_cx"] == 18
    assert row["resources"]["check_cx"] == 216


@pytest.mark.parametrize("stage,control", [(0, 0), (1, 1)])
def test_split_control_vote_crosses_cx(stage: int, control: int) -> None:
    """Correct a faulty control vote, including its target image after CX."""
    from flagquantum.qec.decoders._ai.logical_history import refine_history

    code = RotatedSurfaceCode(3)
    decoder = AdaptiveParity(surface_dem(code, (0.025,) * 9), bond=32)
    delta = torch.zeros((3, 3, 3, 4), dtype=torch.bool)
    delta[:, stage, control, 0] = True
    delta[:, stage + 1, control, 0] = True
    delta[:, stage + 1, 2, 0] = True
    split = torch.zeros_like(delta[:, :-1])
    split[0, stage, control, 0] = True
    # A competing split on another patch must not override an aligned pair.
    split[0, stage, 1 - control, 0] = True
    split[2, stage, control, 0] = True
    delta[2] = False
    original = delta.clone()
    refined = refine_history(
        decoder, delta, split, torch.full((4,), 0.03), ((0, 2), (1, 2))
    )
    assert torch.equal(original, delta)
    assert not refined[0].any()
    assert torch.equal(refined[1:], original[1:])


def test_paired_audit() -> None:
    job = training_workflow()
    ir = job.circuit.bind_parameters({"theta": 0.0, "phi": 0.0}).to_ir()
    result = logical_replay(
        ir,
        job.observable,
        energy=1.0,
        distance=5,
        data_rates=(0.025,) * 25,
        check_rates=(0.03,) * 12,
        shots=4097,
        seed=19,
    )
    paired = result["history_search"]
    rows = result["results"]
    saved = paired["rescued"] - paired["regressed"]
    assert saved == rows["corrected"]["flips"] - rows["joint"]["flips"]
    assert saved > 0
    assert paired["net_flip_reduction"] == saved / 4097

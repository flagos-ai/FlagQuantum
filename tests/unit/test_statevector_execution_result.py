"""Identity, isolation, and evidence checks for warmed SV result assembly."""

from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest
import torch

from flagquantum.runtime.executors.statevector import sweep_result as result_module
from flagquantum.runtime.executors.statevector.kernel_dispatch import (
    KernelDecision,
    KernelDispatchEvidence,
)
from flagquantum.runtime.executors.statevector.sharding.execution import product
from flagquantum.runtime.executors.statevector.sweep_result import _ResultTemplate

pytestmark = pytest.mark.unit


def _sweep(**overrides):
    values = {
        "persistent_plan": None,
        "resolved_device": torch.device("cuda", 0),
        "backend": "nccl",
        "rank": 3,
        "world_size": 16,
        "plan": SimpleNamespace(world_size=16, local_world_size=8, node_count=2),
        "product_plan": object(),
        "full_cut": True,
        "cut_graph": True,
        "exchange_workspace": None,
        "layers": SimpleNamespace(cut_fast_accounting=(object(), object(), 1, 2)),
        "shard_state": object(),
        "local_count": 12,
        "distributed_count": 4,
        "communication_count": 7,
        "communication_bytes": 4096,
        "peak_scratch": 1024,
        "local_diagonal_count": 3,
        "executed_distributed_segments": 2,
        "fused_cross_shard_regions": 1,
        "fused_cross_shard_gate_count": 5,
        "fuse_cross_shard_gates": True,
        "pipeline_pair_exchange": False,
        "wire_layout": "linear",
        "logical_to_physical": (0, 1, 2, 3),
        "kernel_dispatch_evidence": KernelDispatchEvidence(),
        "persistent_inter_node_ket_checkpoints": (),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _normal(sweep):
    values = vars(sweep).copy()
    values["layers"] = SimpleNamespace(cut_fast_accounting=None)
    return result_module.sweep_result(SimpleNamespace(**values))


def test_result_template_matches_full_construction_and_isolates_outputs():
    first = _sweep()
    expected_first = _normal(first)
    result = result_module.sweep_result(first)
    template = first.layers.result_template
    assert isinstance(template, _ResultTemplate)
    assert result.__dict__ == expected_first.__dict__
    assert template.fields["shard_state"] is None
    assert template.fields["kernel_dispatch_evidence"] is None
    assert template.fields["persistent_inter_node_ket_checkpoints"] == ()

    shard = object()
    evidence = KernelDispatchEvidence()
    first.shard_state = shard
    first.local_count = 99
    first.peak_scratch = 8192
    first.logical_to_physical = (3, 2, 1, 0)
    first.kernel_dispatch_evidence = evidence
    first.persistent_inter_node_ket_checkpoints = ((1, 2, torch.ones(1)),)
    second = result_module.sweep_result(first)
    expected_second = _normal(first)
    assert second is not result
    assert second.shard_state is shard
    assert second.kernel_dispatch_evidence is evidence
    assert second.local_gate_count == 99
    assert second.peak_scratch_bytes == 8192
    assert second.logical_to_physical_qubits == (3, 2, 1, 0)
    assert second.__dict__ == expected_second.__dict__

    # Callers can mutate their evidence or even bypass frozen attributes. No
    # such write may leak into the template or the next result.
    second.kernel_dispatch_evidence.record(
        KernelDecision("probe", "triton", "caller_mutation"), count=5
    )
    second.__dict__["local_gate_count"] = -1
    third_shard = object()
    third_evidence = KernelDispatchEvidence()
    first.shard_state = third_shard
    first.kernel_dispatch_evidence = third_evidence
    first.local_count = 17
    third = result_module.sweep_result(first)
    assert third is not second
    assert third.shard_state is third_shard
    assert third.kernel_dispatch_evidence is third_evidence
    assert third.local_gate_count == 17
    assert third.kernel_dispatch_evidence.decisions == {}
    assert template.fields["shard_state"] is None
    assert template.fields["kernel_dispatch_evidence"] is None
    with pytest.raises(FrozenInstanceError):
        third.local_gate_count = 1


def test_result_template_reuses_across_independent_sweeps():
    first = _sweep()
    first_result = result_module.sweep_result(first)
    template = first.layers.result_template
    assert isinstance(template, _ResultTemplate)

    shard = object()
    evidence = KernelDispatchEvidence()
    second = _sweep(
        plan=first.plan,
        layers=first.layers,
        shard_state=shard,
        local_count=21,
        peak_scratch=2048,
        logical_to_physical=(1, 0, 2, 3),
        kernel_dispatch_evidence=evidence,
    )
    expected = _normal(second)
    second_result = result_module.sweep_result(second)

    assert first.layers.result_template is template
    assert second_result is not first_result
    assert second_result.shard_state is shard
    assert second_result.kernel_dispatch_evidence is evidence
    assert second_result.local_gate_count == 21
    assert second_result.peak_scratch_bytes == 2048
    assert second_result.logical_to_physical_qubits == (1, 0, 2, 3)
    assert second_result.__dict__ == expected.__dict__


@pytest.mark.parametrize(
    "case",
    [
        "plan",
        "backend",
        "device",
        "rank",
        "world",
        "initialized",
        "layout",
        "cross_shard_fusion",
        "exchange_pipeline",
    ],
)
def test_result_template_rechecks_static_identity(monkeypatch, case):
    initialized = [False]
    monkeypatch.setattr(result_module.dist, "is_initialized", lambda: initialized[0])
    sweep = _sweep()
    first = result_module.sweep_result(sweep)
    old_template = sweep.layers.result_template
    assert isinstance(old_template, _ResultTemplate)

    if case == "plan":
        sweep.plan = SimpleNamespace(
            world_size=16, local_world_size=8, node_count=2
        )
    elif case == "backend":
        sweep.backend = "gloo"
    elif case == "device":
        sweep.resolved_device = torch.device("cuda", 1)
    elif case == "rank":
        sweep.rank = 4
    elif case == "world":
        sweep.world_size = 8
    elif case == "initialized":
        initialized[0] = True
    elif case == "layout":
        sweep.wire_layout = "persistent"
    elif case == "cross_shard_fusion":
        sweep.fuse_cross_shard_gates = False
    else:
        sweep.pipeline_pair_exchange = True

    second = result_module.sweep_result(sweep)
    assert second is not first
    assert second.__dict__ == _normal(sweep).__dict__
    template = sweep.layers.result_template
    assert template is not old_template
    if case == "plan":
        assert template.plan is sweep.plan
    elif case == "initialized":
        assert template.initialized is True
    elif case == "cross_shard_fusion":
        assert template.cross_shard_fusion is False
    elif case == "exchange_pipeline":
        assert template.exchange_pipeline is True


@pytest.mark.parametrize(
    "case",
    [
        "cut_fast_accounting",
        "product_plan",
        "full_cut",
        "cut_graph",
        "exchange_workspace",
    ],
)
def test_result_template_is_disabled_when_warm_product_conditions_fail(case):
    sweep = _sweep()
    result_module.sweep_result(sweep)
    old_template = sweep.layers.result_template
    if case == "cut_fast_accounting":
        sweep.layers.cut_fast_accounting = None
    elif case == "product_plan":
        sweep.product_plan = None
    elif case == "full_cut":
        sweep.full_cut = False
    elif case == "cut_graph":
        sweep.cut_graph = False
    else:
        sweep.exchange_workspace = SimpleNamespace(
            allocation_count=1,
            reuse_count=2,
            reserved_bytes=3,
            pipeline_prefetch_count=4,
            pipelined_gate_count=5,
            subgroup_pipelined_gate_count=6,
            intra_node_message_count=7,
            intra_node_bytes=8,
            inter_node_message_count=9,
            inter_node_bytes=10,
        )
    result = result_module.sweep_result(sweep)
    assert result.__dict__ == _normal(sweep).__dict__
    assert sweep.layers.result_template is old_template


def test_product_dispatch_reuses_decision_without_sharing_evidence(monkeypatch):
    monkeypatch.setattr(product, "_PRODUCT_DECISIONS", {})
    monkeypatch.setattr(product, "_execute", lambda _: (3, 64))
    sweep = SimpleNamespace(
        product_plan=SimpleNamespace(tail=0),
        layers=SimpleNamespace(factor_graph=object()),
        full_cut=True,
        complex_cut=False,
        ir=SimpleNamespace(instructions=()),
        kernel_dispatch_evidence=KernelDispatchEvidence(),
    )
    product.run(sweep)
    first_decision = next(iter(sweep.kernel_dispatch_evidence.decisions))
    assert first_decision == KernelDecision(
        "auto_cut", "triton", "exact_real_cx_full_graph"
    )
    assert sweep.kernel_dispatch_evidence.decisions[first_decision] == 3

    sweep.kernel_dispatch_evidence = KernelDispatchEvidence()
    monkeypatch.setattr(product, "_execute", lambda _: (5, 96))
    product.run(sweep)
    second_decision = next(iter(sweep.kernel_dispatch_evidence.decisions))
    assert second_decision is first_decision
    assert sweep.kernel_dispatch_evidence.decisions[second_decision] == 5
    assert sweep.kernel_dispatch_evidence.summary() == {
        "decisions": (
            {
                "feature": "auto_cut",
                "selected": "triton",
                "reason": "exact_real_cx_full_graph",
                "count": 5,
            },
        ),
        "triton_execution_count": 5,
        "pytorch_fallback_count": 0,
    }

    prior = KernelDecision("local", "pytorch", "portable")
    sweep.kernel_dispatch_evidence = KernelDispatchEvidence({prior: 2})
    monkeypatch.setattr(product, "_execute", lambda _: (7, 128))
    product.run(sweep)
    assert sweep.kernel_dispatch_evidence.decisions == {
        prior: 2,
        first_decision: 7,
    }

"""Check user-defined splits, ordering and symbolic binding without a scheduler."""

import pytest
import torch

import flagquantum as fq
from flagquantum.algorithms.transforms import optimize_gates, transform

pytestmark = pytest.mark.unit


def _split(c):
    return (c, c.copy().x(0)), lambda xs: xs[0] - xs[1]


def test_nested_out_of_order_and_shared_gradient():
    original = fq.Circuit(1, dtype="complex128").ry(0, fq.Parameter("angle"))
    batch = transform(original, _split, _split)
    assert batch.stage_counts == ((1,), (1, 2), (1, 2, 2, 3))
    assert len(original) == 1
    angle = torch.tensor(0.31, dtype=torch.float64, requires_grad=True)
    bound = batch.bind({"angle": angle})
    values = [fq.run(c, outputs=fq.expectation(fq.Z(0))).expectation() for c in bound]
    y = batch.combine(reversed(list(enumerate(values))))
    torch.testing.assert_close(y.squeeze(), 4 * angle.cos())
    y.sum().backward()
    torch.testing.assert_close(angle.grad, -4 * angle.sin())


def test_uneven_groups_and_aliased_inputs():
    source = fq.Circuit(1)

    def fork(c):
        c.x(0)
        return (c, c), lambda v: v[0] + v[1]

    batch = transform(source, fork)
    batch.circuits[0].x(0)
    assert [len(source), *map(len, batch.circuits)] == [0, 2, 1]

    def uneven(c):
        return ((c,), lambda v: v[0]) if len(c) == 0 else _split(c)

    tree = transform(source, _split, uneven)
    assert (
        tree.combine(
            [(2, torch.tensor(3)), (0, torch.tensor(10)), (1, torch.tensor(5))]
        ).item()
        == 8
    )


@pytest.mark.parametrize(
    "ids,error",
    [
        ([0], "missing"),
        ([0, 0], "duplicate"),
        ([0, 2], "unknown"),
        ([True, 0], "unknown"),
    ],
)
def test_bad_result_ids(ids, error):
    with pytest.raises(ValueError, match=error):
        transform(fq.Circuit(1), _split).combine((i, torch.tensor(1)) for i in ids)


def test_bind_only_consumed_names():
    def distinct(c):
        return (
            c.rx(0, fq.Parameter("a")),
            fq.Circuit(1).ry(0, fq.Parameter("b")),
        ), torch.stack

    batch = transform(fq.Circuit(1), distinct)
    assert batch.parameter_names == (("a",), ("b",))
    assert all(not c.is_parameterized() for c in batch.bind({"a": 1.0, "b": 2.0}))
    with pytest.raises(ValueError, match="parameters"):
        batch.bind({"a": 1.0, "c": 2.0})


def test_optimizer_preserves_state_and_gradient():
    x = torch.tensor(0.2, requires_grad=True)
    c = fq.Circuit(2).h(1).h(1).ry(0, x).ry(0, x).cx(0, 1)
    batch = transform(c, optimize_gates)
    assert batch.stage_counts == ((5,), (2,))
    a, b = (fq.run(k).to_statevector() for k in (c, batch.circuits[0]))
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(
        *(torch.autograd.grad(v.real.sum(), x)[0] for v in (a, b))
    )


def test_dynamic_and_empty_stages_refused():
    from flagquantum.dynamic import DynamicCircuit

    with pytest.raises(TypeError, match="static"):
        transform(DynamicCircuit(1), optimize_gates)
    with pytest.raises(ValueError, match="nonempty"):
        transform(fq.Circuit(1), lambda c: ([], torch.stack))


def test_plain_circuit_with_mid_measurement_is_dynamic() -> None:
    with pytest.raises(TypeError, match="static"):
        transform(fq.Circuit(1).measure(0))

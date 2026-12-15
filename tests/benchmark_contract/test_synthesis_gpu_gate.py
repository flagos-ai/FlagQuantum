"""Raw paired timings, route validation and the development slowdown policy."""

import pytest

from benchmarks.synthesis.gpu_gate import evaluate, regressions

pytestmark = pytest.mark.benchmark_contract


def rows() -> list[dict[str, object]]:
    return [
        {
            "width": width,
            "keys": keys,
            "path": "sparse",
            "samples_ms": {"0": [10.0] * 6, "1": [11.0] * 6},
            "median_ms": {"0": 1.0, "1": 0.01},
        }
        for width, keys in ((40, 448), (50, 3073))
    ]


def test_measured_medians_override_reported_summary() -> None:
    cases = rows()
    assert not regressions(evaluate(cases))
    cases[1]["samples_ms"] = {"0": [10.0] * 6, "1": [1.0, 10.0, 11.1, 11.1, 12.0, 13.0]}
    assert regressions(evaluate(cases)) == [50]


@pytest.mark.parametrize("sample", [0, -1, float("nan"), float("inf"), True, "1"])
def test_invalid_timings(sample: object) -> None:
    cases = rows()
    cases[0]["samples_ms"] = {"0": [10.0] * 6, "1": [1.0] * 5 + [sample]}
    with pytest.raises(ValueError, match="positive"):
        evaluate(cases)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("width", 50),
        ("width", None),
        ("path", "statevector"),
        ("keys", 0),
        ("samples_ms", {"0": [1] * 6}),
        ("samples_ms", {"0": [1] * 5, "1": [1] * 6}),
    ],
)
def test_incomplete_or_wrong_route(field: str, value: object) -> None:
    cases = rows()
    cases[0][field] = value
    with pytest.raises(ValueError):
        evaluate(cases)
    with pytest.raises(ValueError):
        evaluate(cases[1:])

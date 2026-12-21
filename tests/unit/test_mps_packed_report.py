"""Lossless scalar reports and mixed-source collective transport."""

import json
import math

import pytest
import torch

from flagquantum.runtime.executors.mps import metadata_transport as mt
from flagquantum.runtime.executors.mps.packed_report import (
    _HEADER,
    _RECORD,
    _pack_report,
    _unpack_report,
)

pytestmark = pytest.mark.unit


def _record(**fields):
    return dict(
        dict(
            bond=0,
            rank=2,
            original_rank=4,
            source="rank_local_gate",
            method="svd",
            discarded_weight=-0.0,
        ),
        **fields,
    )


@pytest.mark.parametrize("method", ["qr", "svd", "controlled_expansion"])
def test_packed_lossless(method):
    value = [
        [1, 2**32 - 1],
        2**64 - 1,
        [
            _record(method=method),
            _record(
                source="rank_boundary_gate",
                boundary_bucket_size=0,
                gradient_method="none",
                discarded_weight=5e-324,
                singular_value_gap=math.inf,
            ),
        ],
    ]
    data = _pack_report(value)
    assert data is not None
    result = _unpack_report(bytearray(data))
    assert json.dumps(result) == json.dumps(value, sort_keys=True)
    result[2][0].clear()
    assert _unpack_report(bytearray(data)) == value


@pytest.mark.parametrize(
    "record",
    [
        {},
        _record(rank=True),
        _record(bond=-1),
        _record(rank=2**32),
        _record(method="other"),
        _record(extra=[]),
        _record(gradient_method="custom"),
        _record(singular_value_gap=None),
    ],
)
def test_unknown_report_uses_json(record):
    assert _pack_report(([], 0, [record])) is None


def test_corrupt_report():
    data = bytearray(_pack_report([[], 0, [_record()]]))
    for truncated in (data[:2], data[:-1], data[: -_RECORD.size], data + data):
        with pytest.raises(ValueError):
            _unpack_report(truncated)
    data[_HEADER.size + 12] = 255
    with pytest.raises(ValueError, match="flags"):
        _unpack_report(data)


@pytest.mark.parametrize("capacity", [8, 1024])
def test_mixed_report_sources(monkeypatch, capacity):
    local = [[2], 64, [_record()]]
    other = [[1], 32, [{"new": [1, 2]}]]
    encoded = json.dumps(other).encode()
    monkeypatch.setattr(mt.dist, "get_world_size", lambda: 2)
    header = True

    def gather(rows, value, *, contiguous):
        nonlocal header
        rows[0].copy_(value)
        rows[1].zero_()
        if header:
            rows[1, :16].view(torch.int64).copy_(torch.tensor([-7, len(encoded)]))
            b = encoded[:capacity]
            offset = 16
            header = False
        else:
            b = encoded[capacity:]
            offset = 0
        rows[1, offset : offset + len(b)].copy_(
            torch.tensor(list(b), dtype=torch.uint8)
        )

    monkeypatch.setattr(mt, "_gather_metadata_rows", gather)
    with mt._forward_report_stats(packed=True) as stats:
        fields, reports = mt._gather_forward_report(
            torch.tensor([99]), local, capacity=capacity, contiguous=True
        )
    assert mt._REPORT_STATS.get() is None
    assert reports == (local, other)
    assert fields.tolist() == [[99], [-7]]
    assert stats.encoded == stats.decoded == 1
    assert stats.collective_input_bytes == 16 + max(
        capacity, len(encoded), stats.payload_bytes
    )

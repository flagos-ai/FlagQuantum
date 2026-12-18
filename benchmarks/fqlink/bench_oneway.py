"""Compare adjacent packet gaps within each clock domain in one CSV capture."""

import argparse
import csv
import json
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack
from typing import TextIO


def rows(stream: TextIO, key: str, count: int) -> Iterator[tuple[int, int, str]]:
    reader = csv.DictReader(stream, strict=True)
    fields = reader.fieldnames or []
    if len(set(fields)) != len(fields) or not {"seq", key} <= set(fields):
        raise ValueError(f"expected unique columns including seq,{key}")
    last = last_time = -1
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"{key} line {reader.line_num}: wrong column count")
        seq, t = int(row["seq"]), int(row[key])
        if not 0 <= seq < count:
            raise ValueError("seq outside expected range")
        if seq <= last:
            raise ValueError(f"duplicate or reordered seq {seq}, inspect raw capture")
        if t < 0 or t < last_time:
            raise ValueError(
                "timestamps must be nonnegative and monotonic, unwrap counters first"
            )
        yield seq, t, row.get("ok", "")
        last, last_time = seq, t


def stats(hist: Counter[int]) -> dict[str, int] | None:
    n = sum(hist.values())
    if not n:
        return None
    result = dict(intervals=n, max_ns=max(hist))
    for us in (10, 50, 700):
        result[f"above_{us}us"] = sum(c for t, c in hist.items() if t > 1000 * us)
    k = 0
    for t, c in sorted(hist.items()):
        k += c
        for p, name in [
            (5000, "p50"),
            (9900, "p99"),
            (9990, "p99.9"),
            (9999, "p99.99"),
        ]:
            if k * 10000 >= n * p:
                result.setdefault(name + "_ns", t)
    return result


def analyze(
    rx: TextIO, count: int, tx: TextIO | None = None, threshold: int = 50000
) -> dict[str, object]:
    if count < 2 or threshold <= 0:
        raise ValueError("expected >= 2 packets and positive threshold")
    hist: Counter[int] = Counter()
    sent: Counter[int] = Counter()
    matched: Counter[str] = Counter()
    top: list[tuple[int, int, int | None, str]] = []
    previous = -2
    last_rx = last_tx = 0
    received = unchecked = bad = 0
    gpu = rows(tx, "gpu_submit_ns", count) if tx is not None else None
    for seq, t, ok in rows(rx, "fpga_rx_ns", count):
        if ok not in ("", "0", "1"):
            raise ValueError("ok must be 0, 1 or blank")
        received += 1
        unchecked += ok == ""
        bad += ok == "0"
        submit = 0
        if gpu is not None:
            current = next(gpu, None)
            while current and current[0] < seq:
                current = next(gpu, None)
            if not current or current[0] != seq:
                raise ValueError(f"missing GPU log for received seq {seq}")
            submit = current[1]
        if previous + 1 == seq:
            dr = t - last_rx
            dg = submit - last_tx if gpu is not None else None
            hist[dr] += 1
            if dg is not None:
                sent[dg] += 1
            if dr > threshold or (dg is not None and dg > threshold):
                if dg is None:
                    category = "rx_only_log"
                elif min(dg, dr) > threshold:
                    category = "both_long"
                else:
                    category = "rx_long" if dr > threshold else "submit_long"
                matched[category] += 1
                top.append((dr, seq, dg, category))
                if len(top) > 40:
                    top = sorted(top, reverse=True)[:20]
        previous, last_rx, last_tx = seq, t, submit
    if gpu is not None:
        for _ in gpu:
            pass
    return dict(
        expected=count,
        received=received,
        missing=count - received,
        failed_checks=bad,
        unchecked=unchecked,
        fpga_interarrival=stats(hist),
        submit_for_same_pairs=stats(sent),
        threshold_ns=threshold,
        gap_categories=dict(matched),
        largest_rx_events=[
            dict(seq=i, rx_gap_ns=r, submit_gap_ns=g, category=c)
            for r, i, g, c in sorted(top, reverse=True)[:20]
        ],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rx")
    parser.add_argument("--expected", type=int, required=True)
    parser.add_argument("--tx")
    parser.add_argument("--threshold-ns", type=int, default=50000)
    args = parser.parse_args()
    try:
        with ExitStack() as stack:

            def capture(path: str) -> TextIO:
                return stack.enter_context(open(path, encoding="utf-8-sig", newline=""))

            out = analyze(
                capture(args.rx),
                args.expected,
                capture(args.tx) if args.tx else None,
                args.threshold_ns,
            )
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(out, indent=2))
    return (
        1
        if out["missing"] or out["failed_checks"] or not out["fpga_interarrival"]
        else 0
    )


if __name__ == "__main__":
    raise SystemExit(main())

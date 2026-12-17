"""Presentation-only boundaries for LaTeX circuit panels."""

from collections.abc import Iterator, Sequence
from dataclasses import replace

from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.drawer.circuits.paper_drawer import CircuitGate


def static_panels(ir: CircuitIR, size: int) -> Iterator[tuple[int, CircuitIR]]:
    """Keep readout annotations on the final panel of a unitary circuit."""
    count = len(ir.instructions)
    for start in range(0, max(1, count), size):
        stop = start + size
        yield start, replace(
            ir,
            instructions=ir.instructions[start:stop],
            observables=ir.observables if stop >= count else (),
            measurements=ir.measurements if stop >= count else (),
        )


def feedback_panels(columns: Sequence[CircuitGate], size: int) -> Iterator[range]:
    """Pack indivisible measurement groups greedily, including overlapping reads."""
    # An entry records the last column that must travel with this measurement.
    through = list(range(len(columns)))
    measured: dict[int, int] = {}
    for step, (label, target, controls) in enumerate(columns):
        for control in controls:
            if control.measurement is not None:
                through[control.measurement] = step
            else:
                measured.pop(control.qubit, None)
        previous = measured.pop(target, None)
        if label == "RESET" and previous is not None:
            through[previous] = step
        if label == "measure":
            measured[target] = step

    start = 0
    group = 0
    while group < len(columns):
        # Extend to the transitive end of overlapping feedback lifetimes.
        stop = group + 1
        step = group
        while step < stop:
            stop = max(stop, through[step] + 1)
            step += 1
        if group > start and stop - start > size:
            yield range(start, group)
            start = group
        group = stop
    yield range(start, len(columns))


def stack_pictures(pictures: Sequence[str]) -> str:
    """Stack complete pictures without scaling text or changing single panels."""
    if len(pictures) == 1:
        return pictures[0]
    return (
        "\\begin{tabular}{@{}l@{}}\n"
        + "\\\\[3mm]\n".join(pictures)
        + "\\end{tabular}\n"
    )

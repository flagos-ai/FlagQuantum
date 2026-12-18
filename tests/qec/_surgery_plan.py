"""Build the parallel plans shared by fault-count tests."""

import flagquantum as fq
from flagquantum.experimental import qec


def _plan(c: fq.Circuit, d: int = 3) -> dict:
    return qec.compile_surgery_execution(
        c,
        qec.optimize_surgery_resources(
            c,
            distances=(d,),
            parallelism=(2,),
            physical_qubit_budget=100000,
            error_budget=0,
            physical_error=0,
            raw_state_error=0,
        ),
    )

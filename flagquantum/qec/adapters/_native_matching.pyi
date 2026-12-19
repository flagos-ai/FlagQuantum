"""Optional C++ CPU backend. Build with adapters/csrc/build_matching.py."""

import numpy as np
from numpy.typing import NDArray

class Stream:
    """One caller, independent native matching workers, FIFO delivery.

    Use C-contiguous NumPy arrays. Keep input buffers immutable until the
    current call returns. Always close the stream to join its workers.
    """

    def __init__(
        self,
        dem: str,
        workers: int = 2,
        capacity: int = 64,
        batch: int = 16,
        deadline_ns: int = 1_000_000,
        wake_all: bool = False,
        adaptive: bool = False,
    ) -> None: ...
    def submit(self, rows: NDArray[np.bool_]) -> int:
        """Copy the accepted prefix. Retain the remaining rows upstream."""
        ...

    def read_into(self, out: NDArray[np.bool_], wait: bool = True) -> int:
        """Write up to len(out) FIFO rows. Empty streams return zero."""
        ...

    def replay(
        self, rows: NDArray[np.bool_], offsets: NDArray[np.int64]
    ) -> tuple[NDArray[np.bool_], NDArray[np.int64], NDArray[np.int64], int, int]:
        """Cycle rows at ordered offsets in ns, starting with an idle stream.

        Return predictions, delivery latency and queue wait in ns, peak
        concurrent workers and peak accepted but undelivered shot count.
        """
        ...

    def replay_trace(
        self, rows: NDArray[np.bool_], offsets: NDArray[np.int64]
    ) -> tuple[
        NDArray[np.bool_],
        NDArray[np.int64],
        NDArray[np.int64],
        int,
        int,
        NDArray[np.int64],
    ]:
        """Append a per-shot trace to replay results.

        Columns hold replay sequence, admission, batch claim, decode end,
        occupancy at admission, productive wait return and worker cap at claim.
        Times are ns from replay origin. Add offsets to wait and latency for
        decode start and FIFO delivery. Only the first row of a newly woken
        batch counts the wake. Adaptive mode requires four workers and caps
        concurrent batches at one, two or four for <2, 2–7 or >=8 pending rows.
        """
        ...

    def replay_delivery(
        self, rows: NDArray[np.bool_], offsets: NDArray[np.int64]
    ) -> tuple[
        NDArray[np.bool_],
        NDArray[np.int64],
        NDArray[np.int64],
        int,
        int,
        NDArray[np.int64],
    ]:
        """Extend replay_trace with batch publication and FIFO readiness in ns.

        Publication is sampled under the worker lock after marking the batch
        complete. Readiness is the later of publication and previous delivery.
        The remaining interval includes driver scheduling and output copying.
        """
        ...

    def replay_admission(
        self, rows: NDArray[np.bool_], offsets: NDArray[np.int64]
    ) -> tuple[
        NDArray[np.bool_],
        NDArray[np.int64],
        NDArray[np.int64],
        int,
        int,
        NDArray[np.int64],
    ]:
        """Extend replay_delivery with the driver iteration admitting each row.

        Additional columns are wait entry, return with mutex held, FIFO drain
        completion, enqueue start (all ns from replay origin), and wait type
        (0 initial iteration, 1 timed, 2 capacity). Rows admitted together
        share the first three timestamps. Return includes lock reacquisition.
        """
        ...

    def replay_diagnostics(
        self, rows: NDArray[np.bool_], offsets: NDArray[np.int64]
    ) -> tuple[
        NDArray[np.bool_],
        NDArray[np.int64],
        NDArray[np.int64],
        int,
        int,
        NDArray[np.int64],
    ]:
        """Append stream relock time and driver run-queue delay in ns.

        Diagnostics use condition_variable_any. Relock sums elapsed acquisition
        time during the last predicate wait, including any descheduling.
        Linux schedstat delay can overlap relock time and is -1 if unavailable.
        All rows admitted in one iteration share the same measurements.
        """
        ...

    def close(self) -> None:
        """Stop accepting input. Completed results remain readable."""
        ...

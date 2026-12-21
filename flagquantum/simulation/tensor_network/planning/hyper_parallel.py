"""Bounded asynchronous dispatch for native optimizer trial pools.

Derived from ``cotengra/hyperoptimizers/hyper.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import random
import time
from collections.abc import Generator
from copy import copy
from typing import Any

from .parallel import submit
from .utils import _trial_rng


def run_trial(
    fn: Any, args: tuple[Any, ...], kwargs: dict[str, Any], seed: int
) -> dict[str, Any]:
    """Keep trial randomness local even when the executor shares memory."""
    task = copy(fn)
    task.rng = random.Random(seed)
    token = _trial_rng.set(random.Random(seed))
    try:
        trial: dict[str, Any] = task(*args, **kwargs)
        return trial
    finally:
        _trial_rng.reset(token)


def pool_results(
    opt: Any, repeats: range, trial_fn: Any, trial_args: tuple[Any, ...]
) -> Generator[dict[str, Any], None, None]:
    """Process whichever proposal completes first, limiting queued work."""
    pending: list[tuple[dict[str, Any], Any]] = []

    def receive() -> dict[str, Any]:
        while True:
            for i, (proposal, future) in enumerate(pending):
                if future.done():
                    pending.pop(i)
                    trial: dict[str, Any] = future.result()
                    opt._maybe_report_result(proposal, trial)
                    return trial
            time.sleep(0.0001)

    try:
        for index in repeats:
            setting = opt._optimizer.get_setting()
            method = setting["method"]
            kwargs = {"method": method, **setting["params"], **opt._constants[method]}
            future = submit(
                opt._pool,
                run_trial,
                trial_fn,
                trial_args,
                kwargs,
                opt._trial_seed + index,
            )
            pending.append((setting, future))
            if len(pending) >= opt.pre_dispatch:
                yield receive()
        while pending:
            yield receive()
    finally:
        for _, future in pending:
            future.cancel()

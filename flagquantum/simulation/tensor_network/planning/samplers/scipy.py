"""Hyper optimization using scipy gradient-free optimizers.

Derived from ``cotengra/experimental/hyper_scipy.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import queue
import threading
from typing import Any

from ..optlib import HyperOptLib, register_hyper_optlib
from ._param_mapping import (
    LCBOptimizer,
    build_params,
    convert_raw,
    num_params,
)

_OPTIMIZER_NAMES = {
    "differential_evolution",
    "dual_annealing",
    "direct",
    "shgo",
}


class _StopOptimizationError(Exception):
    """Raised inside the objective to abort the scipy optimizer."""


class ScipyAskTell:
    """Ask/tell wrapper around a scipy global optimizer.

    The optimizer runs in a background thread. Each time it needs an objective
    evaluation it posts the candidate vector to ``_ask_q`` and blocks on
    ``_tell_q``. The caller drives progress by alternating
    ``ask()`` / ``tell()`` calls from the main thread.

    Parameters
    ----------
    method : str
        One of the supported scipy optimizer names.
    bounds : list[tuple[float, float]]
        Bounds for every raw dimension.
    kwargs
        Forwarded to the underlying scipy optimizer.
    """

    def __init__(self, method: Any, bounds: Any, **kwargs: Any) -> None:
        self.method = method
        self.bounds = bounds
        self.kwargs = kwargs

        self._ask_q: queue.Queue[Any] = queue.Queue()
        self._tell_q: queue.Queue[float] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._error: Exception | None = None
        self._stop = threading.Event()
        self.done = False

    # ---- internal --------------------------------------------------------

    def _get_optimizer_fn(self) -> Any:
        from scipy import optimize

        return getattr(optimize, self.method)

    def _objective(self, x: Any) -> Any:
        if self._stop.is_set():
            raise _StopOptimizationError
        self._ask_q.put(x)
        val = self._tell_q.get()
        if self._stop.is_set():
            raise _StopOptimizationError
        return float(val)

    def _run(self) -> Any:
        try:
            fn = self._get_optimizer_fn()
            fn(self._objective, self.bounds, **self.kwargs)
        except _StopOptimizationError:
            pass
        except Exception as exc:
            self._error = exc
        finally:
            self.done = True
            # unblock any pending ask()
            self._ask_q.put(None)

    # ---- public ----------------------------------------------------------

    def start(self) -> None:
        """Launch the optimizer in a background thread."""
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def ask(self) -> Any:
        """Block until the optimizer requests an evaluation.

        Returns
        -------
        x : ndarray or None
            The candidate vector, or ``None`` if the optimizer finished.
        """
        x = self._ask_q.get()
        if x is None and self._error is not None:
            raise self._error
        if self.done and x is None:
            return None
        return x

    def tell(self, score: float) -> None:
        """Provide the objective value back to the optimizer."""
        self._tell_q.put(score)

    def stop(self) -> None:
        """Signal the background thread to stop and wait for it."""
        self._stop.set()
        # unblock if the thread is waiting in _objective for a tell
        try:
            self._tell_q.put_nowait(float("inf"))
        except queue.Full:
            pass
        if self._thread is not None:
            self._thread.join(timeout=5.0)


class HyperScipySampler:
    """Per-method optimizer that wraps a pool of ``ScipyAskTell``
    workers with the ``Param``-based space mapping.

    Each ``ScipyAskTell`` worker is strictly serial
    (ask-tell-ask-tell), so to support parallel pre-dispatch
    (multiple ``ask`` calls before any ``tell``), we maintain a pool
    of workers. Each ``ask`` grabs a candidate from the next idle
    worker; each ``tell`` feeds the score back to the specific worker
    that produced that candidate.

    Parameters
    ----------
    space : dict[str, dict]
        The search space for one method.
    method : str
        Which scipy optimizer to use.
    n_workers : int, optional
        Number of concurrent ``ScipyAskTell`` threads to run.
    exponential_param_power : float, optional
        Power for ``ParamFloatExp``.
    kwargs
        Extra keyword arguments forwarded to the scipy optimizer.
    """

    def __init__(
        self,
        space: Any,
        method: Any = "differential_evolution",
        n_workers: Any = 1,
        exponential_param_power: Any = None,
        **kwargs: Any,
    ) -> None:
        self.params = build_params(
            space, exponential_param_power=exponential_param_power
        )
        self._ndim = num_params(self.params)
        self._method = method
        self._scipy_opts = kwargs
        self._n_workers = n_workers

        # trial bookkeeping
        self._trial_counter = 0
        self._trial_to_worker: dict[int, ScipyAskTell] = {}

        # worker pool: round-robin index for asks
        self._workers: list[ScipyAskTell] = []
        self._worker_idx = 0
        if self._n_workers < 1:
            raise ValueError("n_workers must be positive")

    def _make_worker(self) -> Any:
        """Create and start a fresh ``ScipyAskTell`` instance."""
        w = ScipyAskTell(
            method=self._method,
            bounds=[(-1.0, 1.0)] * self._ndim,
            **self._scipy_opts,
        )
        w.start()
        return w

    def _next_worker(self) -> Any:
        """Pick the next worker in round-robin order, restarting any
        that have finished.
        """
        busy = set(self._trial_to_worker.values())
        for _ in range(len(self._workers)):
            idx = self._worker_idx % len(self._workers)
            self._worker_idx += 1
            worker = self._workers[idx]
            if worker in busy:
                continue
            if worker.done:
                worker.stop()
                worker = self._workers[idx] = self._make_worker()
            return worker
        if len(self._workers) >= self._n_workers:
            raise RuntimeError("All scipy workers are awaiting trial scores")
        worker = self._make_worker()
        self._workers.append(worker)
        return worker

    def ask(self) -> Any:
        """Return ``(trial_number, params_dict)``.

        Picks the next idle worker (round-robin), blocking until it
        has a candidate ready. If a worker has converged, it is
        automatically restarted.
        """
        w = self._next_worker()
        x = w.ask()

        if x is None:
            # worker finished between _next_worker check and ask
            prev = self._workers.index(w)
            w = self._make_worker()
            self._workers[prev] = w
            x = w.ask()
            if x is None:
                raise RuntimeError("SciPy produced no candidates")

        trial_number = self._trial_counter
        self._trial_to_worker[trial_number] = w
        self._trial_counter += 1

        return trial_number, convert_raw(self.params, x)

    def tell(self, trial_number: Any, score: float) -> None:
        """Report a score back to the specific worker that produced
        this trial.
        """
        w = self._trial_to_worker.pop(trial_number, None)
        if w is not None and not w.done:
            w.tell(score)

    def stop(self) -> None:
        """Stop all background threads."""
        for w in self._workers:
            w.stop()
        self._workers.clear()
        self._trial_to_worker.clear()


class ScipyOptLib(HyperOptLib):
    """Hyper-optimization using scipy gradient-free optimizers with
    an LCB method selector.
    """

    def setup(
        self,
        methods: Any,
        space: Any,
        optimizer: Any = None,
        method: Any = "differential_evolution",
        method_exploration: Any = 1.0,
        method_temperature: Any = 1.0,
        exponential_param_power: Any = None,
        **scipy_opts: Any,
    ) -> None:
        """Initialize per-method scipy optimizers.

        Parameters
        ----------
        methods : list[str]
            The contraction methods to optimize over.
        space : dict[str, dict[str, dict]]
            The search space.
        optimizer : HyperOptimizer, optional
            The parent optimizer instance.
        method : str, optional
            Which scipy global optimizer to use. One of
            ``'differential_evolution'``, ``'dual_annealing'``,
            ``'direct'``, ``'shgo'``.
        method_exploration : float, optional
            Exploration parameter for the LCB method selector.
        method_temperature : float, optional
            Temperature parameter for the LCB method selector.
        exponential_param_power : float, optional
            Power for ``ParamFloatExp``.
        scipy_opts
            Extra keyword arguments forwarded to the scipy optimizer.
        """
        if getattr(optimizer, "max_training_steps", None) is not None:
            raise ValueError(
                "This sampler needs feedback for every trial. Leave max_training_steps unset."
            )

        if method not in _OPTIMIZER_NAMES:
            raise ValueError(
                f"method must be one of {sorted(_OPTIMIZER_NAMES)}, " f"got {method!r}"
            )

        n_workers = getattr(optimizer, "_num_workers", 1)
        # need at least as many workers per method as there are
        # parallel pre-dispatch slots, so that asks never block on a
        # worker waiting for its tell
        pre_dispatch = getattr(optimizer, "pre_dispatch", 1)
        n_workers = max(n_workers, pre_dispatch)

        self._method_chooser = LCBOptimizer(
            options=methods,
            exploration=method_exploration,
            temperature=method_temperature,
        )
        self._optimizers = {
            m: HyperScipySampler(
                space[m],
                method=method,
                n_workers=n_workers,
                exponential_param_power=exponential_param_power,
                **scipy_opts,
            )
            for m in methods
        }

    def get_setting(self) -> dict[str, Any]:
        method = self._method_chooser.ask()
        trial_number, params = self._optimizers[method].ask()

        return {
            "method": method,
            "params_token": trial_number,
            "params": params,
        }

    def report_result(self, setting: Any, trial: Any, score: float) -> None:
        self._method_chooser.tell(setting["method"], score)
        self._optimizers[setting["method"]].tell(setting["params_token"], score)

    def cleanup(self) -> None:
        """Stop all background optimizer threads."""
        for sampler in self._optimizers.values():
            sampler.stop()


register_hyper_optlib("scipy", ScipyOptLib)

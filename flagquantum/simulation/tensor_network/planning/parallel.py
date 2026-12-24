"""Reusable local and distributed pools with nested worker protection.

Derived from ``cotengra/parallel.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import atexit
import collections
import functools
import importlib.util
import inspect
import numbers
import operator
import os
import threading
import warnings
from typing import Any

_AUTO_BACKEND: str | None = None
_AUTO_BACKEND_PID: int | None = None
_IS_WORKER = False


def _remember_auto_backend(backend: Any) -> None:
    global _AUTO_BACKEND, _AUTO_BACKEND_PID

    if backend == "threads":
        # threads is special case that shouldn't set the default auto backend
        return

    _AUTO_BACKEND = backend
    _AUTO_BACKEND_PID = os.getpid()


# check for loky, joblib (vendors loky), then default to concurrent.futures
have_loky = importlib.util.find_spec("loky") is not None
have_joblib = importlib.util.find_spec("joblib") is not None
if have_loky or have_joblib:
    _DEFAULT_BACKEND = "loky"
else:
    _DEFAULT_BACKEND = "concurrent.futures"


@functools.lru_cache(None)
def choose_default_num_workers() -> int:
    if "COTENGRA_NUM_WORKERS" in os.environ:
        return int(os.environ["COTENGRA_NUM_WORKERS"])

    if "OMP_NUM_THREADS" in os.environ:
        return int(os.environ["OMP_NUM_THREADS"])

    return os.cpu_count() or 1


def get_pool(
    n_workers: Any = None, maybe_create: bool = False, backend: Any = None
) -> Any:
    """Get a parallel pool."""
    if backend is None:
        backend = _DEFAULT_BACKEND

    if backend == "dask":
        return _get_pool_dask(n_workers=n_workers, maybe_create=maybe_create)

    if backend == "ray":
        return _get_pool_ray(n_workers=n_workers, maybe_create=maybe_create)

    # above backends are distributed, don't specify n_workers
    if n_workers is None:
        n_workers = choose_default_num_workers()

    if backend == "loky":
        get_reusable_executor = get_loky_get_reusable_executor()
        return get_reusable_executor(max_workers=n_workers)

    if backend == "concurrent.futures":
        if not maybe_create and not ProcessPoolHandler.is_initialized():
            return None
        return _get_process_pool_cf(n_workers=n_workers)

    if backend == "threads":
        if not maybe_create and not ThreadPoolHandler.is_initialized():
            return None
        return _get_thread_pool_cf(n_workers=n_workers)


@functools.lru_cache(None)
def _infer_backed_cached(pool_class: Any) -> Any:
    if pool_class.__name__ == "RayExecutor":
        return "ray"

    path = pool_class.__module__.split(".")

    # `concurrent.futures` uses different submodules for thread vs process
    # executors, and we need to keep them distinct here so that only true
    # subprocess workers get the `_IS_WORKER` marker.
    if path[0] == "concurrent":
        if (len(path) > 2) and (path[2] == "thread"):
            return "threads"
        return "concurrent.futures"

    if path[0] == "joblib":
        return "loky"

    if path[0] == "distributed":
        return "dask"

    return path[0]


def _infer_backend(pool: Any) -> Any:
    """Return the backend type of ``pool`` - cached for speed."""
    return _infer_backed_cached(pool.__class__)


def get_n_workers(pool: Any = None) -> Any:
    """Extract how many workers our pool has (mostly for working out how many
    tasks to pre-dispatch).
    """
    if pool is None:
        pool = get_pool()

    try:
        return pool._max_workers
    except AttributeError:
        pass

    backend = _infer_backend(pool)

    if backend == "dask":
        return len(pool.scheduler_info()["workers"])

    if backend == "ray":
        while True:
            try:
                return int(get_ray().available_resources()["CPU"])
            except KeyError:
                import time

                time.sleep(1e-3)

    if backend == "mpi4py":
        from mpi4py import MPI

        return MPI.COMM_WORLD.size

    raise ValueError(f"Can't find number of workers in pool {pool}.")


def copy_search_options(options: dict[str, Any]) -> dict[str, Any]:
    """Copy mutable search settings while borrowing a supplied pool."""
    from copy import deepcopy

    pool = options.get("parallel")
    return deepcopy(options, {id(pool): pool} if hasattr(pool, "submit") else {})


def parse_parallel_arg(parallel: Any) -> Any:
    """ """
    if parallel == "auto":
        if _IS_WORKER:
            # worker subprocesses should not auto-create pools
            return None

        if _AUTO_BACKEND in (None, "threads"):
            _remember_auto_backend(_DEFAULT_BACKEND)

        # distributed backends: discover existing cluster only
        if _AUTO_BACKEND in ("dask", "ray"):
            return get_pool(maybe_create=False, backend=_AUTO_BACKEND)

        # local backends: only create in the originating process
        # (fallback guard for fork, where _IS_WORKER isn't set via submit)
        if _AUTO_BACKEND_PID is not None and os.getpid() != _AUTO_BACKEND_PID:
            return None

        return get_pool(maybe_create=True, backend=_AUTO_BACKEND)

    if parallel is False:
        return None

    if parallel is True:
        if _AUTO_BACKEND in (None, "threads"):
            _remember_auto_backend(_DEFAULT_BACKEND)
        parallel = _AUTO_BACKEND

    if isinstance(parallel, numbers.Integral):
        _remember_auto_backend(_DEFAULT_BACKEND)
        return get_pool(n_workers=parallel, maybe_create=True, backend=_DEFAULT_BACKEND)

    if parallel == "loky":
        _remember_auto_backend("loky")
        return get_pool(maybe_create=True, backend="loky")

    if parallel == "concurrent.futures":
        _remember_auto_backend("concurrent.futures")
        return get_pool(maybe_create=True, backend="concurrent.futures")

    if parallel == "threads":
        return get_pool(maybe_create=True, backend="threads")

    if parallel == "dask":
        _remember_auto_backend("dask")
        return get_pool(maybe_create=True, backend="dask")

    if parallel == "ray":
        _remember_auto_backend("ray")
        return get_pool(maybe_create=True, backend="ray")

    return parallel


def set_parallel_backend(backend: Any) -> Any:
    """Create a parallel pool of type ``backend`` and register persistent
    backends as the default for ``'auto'`` parallel.

    The ``'threads'`` backend remains explicit-only and is never remembered as
    the default for ``'auto'``.
    """
    return parse_parallel_arg(backend)


def maybe_leave_pool(pool: Any) -> Any:
    """Logic required for nested parallelism in dask.distributed."""
    if _infer_backend(pool) == "dask":
        return _maybe_leave_pool_dask()


def maybe_rejoin_pool(is_worker: Any, pool: Any) -> None:
    """Logic required for nested parallelism in dask.distributed."""
    if is_worker and _infer_backend(pool) == "dask":
        _rejoin_pool_dask()


def _worker_call(fn: Any, args: Any, kwargs: Any) -> Any:
    """Run ``fn`` inside a worker, marking the process as a worker first.

    The marker is intentionally sticky for the lifetime of the worker process:
    any later ``parallel=\"auto\"`` work in the same subprocess should remain
    serial rather than creating nested process pools.
    """
    global _IS_WORKER
    _IS_WORKER = True
    return fn(*args, **kwargs)


def submit(pool: Any, fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Interface for submitting ``fn(*args, **kwargs)`` to ``pool``."""
    backend = _infer_backend(pool)

    if backend == "dask":
        kwargs.setdefault("pure", False)
        return pool.submit(fn, *args, **kwargs)

    if backend in ("concurrent.futures", "loky"):
        return pool.submit(_worker_call, fn, args, kwargs)

    return pool.submit(fn, *args, **kwargs)


def scatter(pool: Any, data: Any) -> Any:
    """Interface for maybe turning ``data`` into a remote object or reference."""
    if _infer_backend(pool) in ("dask", "ray"):
        return pool.scatter(data)
    return data


def can_scatter(pool: Any) -> bool:
    """Whether ``pool`` can make objects remote."""
    return _infer_backend(pool) in ("dask", "ray")


def should_nest(pool: Any) -> Any:
    """Given argument ``pool`` should we try nested parallelism."""
    if pool is None:
        return False
    backend = _infer_backend(pool)
    if backend in ("ray", "dask"):
        return backend
    return False


# ---------------------------------- loky ----------------------------------- #


@functools.lru_cache(1)
def get_loky_get_reusable_executor() -> Any:
    try:
        from loky import get_reusable_executor
    except ImportError:
        from joblib.externals.loky import get_reusable_executor
    return get_reusable_executor


# --------------------------- concurrent.futures ---------------------------- #


class CachedProcessPoolExecutor:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._pool: Any = None
        self._n_workers = -1
        self._pid: int | None = None
        atexit.register(self.shutdown)

    def __call__(self, n_workers: Any = None) -> Any:
        with self._lock:
            pid = os.getpid()
            if pid != self._pid or n_workers != self._n_workers:
                if pid == self._pid:
                    self.shutdown()
                else:
                    # after fork, discard stale reference without shutdown
                    self._pool = None
                import multiprocessing
                from concurrent.futures import ProcessPoolExecutor

                self._pool = ProcessPoolExecutor(
                    n_workers,
                    mp_context=multiprocessing.get_context("spawn"),
                )
                self._n_workers = n_workers
                self._pid = pid
            return self._pool

    def is_initialized(self) -> bool:
        with self._lock:
            return self._pool is not None and self._pid == os.getpid()

    def shutdown(self) -> None:
        with self._lock:
            if self._pool is not None:
                self._pool.shutdown()
                self._pool = None
            self._n_workers = -1
            self._pid = None

    def __del__(self) -> None:
        self.shutdown()


ProcessPoolHandler = CachedProcessPoolExecutor()


def _get_process_pool_cf(n_workers: Any = None) -> Any:
    return ProcessPoolHandler(n_workers)


class CachedThreadPoolExecutor:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._pool: Any = None
        self._n_workers = -1
        self._pid: int | None = None
        atexit.register(self.shutdown)

    def __call__(self, n_workers: Any = None) -> Any:
        with self._lock:
            pid = os.getpid()
            if pid != self._pid or n_workers != self._n_workers:
                if pid == self._pid:
                    self.shutdown()
                else:
                    self._pool = None
                from concurrent.futures import ThreadPoolExecutor

                self._pool = ThreadPoolExecutor(n_workers)
                self._n_workers = n_workers
                self._pid = pid
            return self._pool

    def is_initialized(self) -> bool:
        with self._lock:
            return self._pool is not None and self._pid == os.getpid()

    def shutdown(self) -> None:
        with self._lock:
            if self._pool is not None:
                self._pool.shutdown()
                self._pool = None
            self._n_workers = -1
            self._pid = None

    def __del__(self) -> None:
        self.shutdown()


ThreadPoolHandler = CachedThreadPoolExecutor()


def _get_thread_pool_cf(n_workers: Any = None) -> Any:
    return ThreadPoolHandler(n_workers)


# ---------------------------------- DASK ----------------------------------- #


def _get_pool_dask(n_workers: Any = None, maybe_create: bool = False) -> Any:
    """Maybe get an existing or create a new dask.distrbuted client.

    Parameters
    ----------
    n_workers : None or int, optional
        The number of workers to request if creating a new client.
    maybe_create : bool, optional
        Whether to create an new local cluster and client if no existing client
        is found.

    Returns
    -------
    None or dask.distributed.Client
    """
    try:
        from dask.distributed import get_client
    except ImportError:
        if not maybe_create:
            return None
        raise

    try:
        client = get_client()
    except ValueError:
        if not maybe_create:
            return None

        import shutil
        import tempfile

        from dask.distributed import Client, LocalCluster

        local_directory = tempfile.mkdtemp()
        lc = LocalCluster(
            n_workers=n_workers,
            threads_per_worker=1,
            local_directory=local_directory,
            memory_limit=0,
        )
        client = Client(lc)

        warnings.warn(
            "Parallel specified but no existing global dask client found... "
            "created one (with {} workers).".format(get_n_workers(client))
        )

        @atexit.register
        def delete_local_dask_directory() -> None:
            shutil.rmtree(local_directory, ignore_errors=True)

    if n_workers is not None:
        current_n_workers = get_n_workers(client)
        if n_workers != current_n_workers:
            warnings.warn(
                "Found existing client (with {} workers which) doesn't match "
                "the requested {}... using it instead.".format(
                    current_n_workers, n_workers
                )
            )

    return client


def _maybe_leave_pool_dask() -> Any:
    try:
        from dask.distributed import secede

        secede()  # for nested parallelism
        is_dask_worker = True
    except (ImportError, ValueError):
        is_dask_worker = False
    return is_dask_worker


def _rejoin_pool_dask() -> Any:
    from dask.distributed import rejoin

    rejoin()


# ----------------------------------- RAY ----------------------------------- #


@functools.lru_cache(None)
def get_ray() -> Any:
    """ """
    import ray

    return ray


class RayFuture:
    """Basic ``concurrent.futures`` like future wrapping a ray ``ObjectRef``."""

    __slots__ = ("_obj", "_cancelled")

    def __init__(self, obj: Any) -> None:
        self._obj = obj
        self._cancelled = False

    def result(self, timeout: Any = None) -> Any:
        return get_ray().get(self._obj, timeout=timeout)

    def done(self) -> Any:
        return self._cancelled or bool(get_ray().wait([self._obj], timeout=0)[0])

    def cancel(self) -> Any:
        get_ray().cancel(self._obj)
        self._cancelled = True


def _unpack_futures_tuple(x: Any) -> Any:
    return tuple(map(_unpack_futures, x))


def _unpack_futures_list(x: Any) -> Any:
    return list(map(_unpack_futures, x))


def _unpack_futures_dict(x: Any) -> Any:
    return {k: _unpack_futures(v) for k, v in x.items()}


def _unpack_futures_identity(x: Any) -> Any:
    return x


_unpack_dispatch: dict[Any, Any] = collections.defaultdict(
    lambda: _unpack_futures_identity,
    {
        RayFuture: operator.attrgetter("_obj"),
        tuple: _unpack_futures_tuple,
        list: _unpack_futures_list,
        dict: _unpack_futures_dict,
    },
)


def _unpack_futures(x: Any) -> Any:
    """Allows passing futures by reference - takes e.g. args and kwargs and
    replaces all ``RayFuture`` objects with their underyling ``ObjectRef``
    within all nested tuples, lists and dicts.

    [Subclassing ``ObjectRef`` might avoid needing this.]
    """
    return _unpack_dispatch[x.__class__](x)


@functools.lru_cache(2**14)
def get_remote_fn(fn: Any, **remote_opts: Any) -> Any:
    """Cached retrieval of remote function."""
    ray = get_ray()
    if remote_opts:
        return ray.remote(**remote_opts)(fn)
    return ray.remote(fn)


@functools.lru_cache(2**14)
def get_fn_as_remote_object(fn: Any) -> Any:
    ray = get_ray()
    return ray.put(fn)


@functools.lru_cache(None)
def get_deploy(**remote_opts: Any) -> Any:
    """Alternative for 'non-function' callables - e.g. partial
    functions - pass the callable object too.
    """
    ray = get_ray()

    def deploy(fn: Any, *args: Any, **kwargs: Any) -> Any:
        return fn(*args, **kwargs)

    if remote_opts:
        return ray.remote(**remote_opts)(deploy)
    return ray.remote(deploy)


class RayExecutor:
    """Basic ``concurrent.futures`` like interface using ``ray``."""

    def __init__(
        self, *args: Any, default_remote_opts: Any = None, **kwargs: Any
    ) -> None:
        ray = get_ray()
        if not ray.is_initialized():
            ray.init(*args, **kwargs)

        self.default_remote_opts = (
            {} if default_remote_opts is None else dict(default_remote_opts)
        )

    def _maybe_inject_remote_opts(self, remote_opts: Any = None) -> Any:
        """Return the default remote options, possibly overriding some with
        those supplied by a ``submit call``.
        """
        ropts = self.default_remote_opts
        if remote_opts is not None:
            ropts = {**ropts, **remote_opts}
        return ropts

    def submit(
        self,
        fn: Any,
        *args: Any,
        pure: Any = False,
        remote_opts: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Remotely run ``fn(*args, **kwargs)``, returning a ``RayFuture``."""
        # want to pass futures by reference
        args = _unpack_futures_tuple(args)
        kwargs = _unpack_futures_dict(kwargs)

        ropts = self._maybe_inject_remote_opts(remote_opts)

        # this is the same test ray uses to accept functions
        if inspect.isfunction(fn):
            # can use the faster cached remote function
            obj = get_remote_fn(fn, **ropts).remote(*args, **kwargs)
        else:
            fn_obj = get_fn_as_remote_object(fn)
            obj = get_deploy(**ropts).remote(fn_obj, *args, **kwargs)

        return RayFuture(obj)

    def map(self, func: Any, *iterables: Any, remote_opts: Any = None) -> Any:
        """Remote map ``func`` over arguments ``iterables``."""
        ropts = self._maybe_inject_remote_opts(remote_opts)
        remote_fn = get_remote_fn(func, **ropts)
        objs = tuple(map(remote_fn.remote, *iterables))
        ray = get_ray()
        return map(ray.get, objs)

    def scatter(self, data: Any) -> Any:
        """Push ``data`` into the distributed store, returning an ``ObjectRef``
        that can be supplied to ``submit`` calls for example.
        """
        ray = get_ray()
        return ray.put(data)

    def shutdown(self) -> None:
        """Shutdown the parent ray cluster, this ``RayExecutor`` instance
        itself does not need any cleanup.
        """
        get_ray().shutdown()


_RAY_EXECUTOR = None


def _get_pool_ray(n_workers: Any = None, maybe_create: bool = False) -> Any:
    """Maybe get an existing or create a new RayExecutor, thus initializing,
    ray.

    Parameters
    ----------
    n_workers : None or int, optional
        The number of workers to request if creating a new client.
    maybe_create : bool, optional
        Whether to create initialize ray and return a RayExecutor if not
        initialized already.

    Returns
    -------
    None or RayExecutor
    """
    try:
        import ray
    except ImportError:
        if not maybe_create:
            return None
        raise

    global _RAY_EXECUTOR

    if (_RAY_EXECUTOR is None) or (not ray.is_initialized()):
        if not maybe_create:
            return None
        _RAY_EXECUTOR = RayExecutor(num_cpus=n_workers)

    if n_workers is not None:
        current_n_workers = get_n_workers(_RAY_EXECUTOR)
        if n_workers != current_n_workers:
            warnings.warn(
                "Found initialized ray (with {} workers which) doesn't match "
                "the requested {}... sticking with old number.".format(
                    current_n_workers, n_workers
                )
            )

    return _RAY_EXECUTOR

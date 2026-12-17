"""Optional native build and worker. Only the worker loads the device library."""

from __future__ import annotations

import ctypes as ct
import subprocess
from multiprocessing.connection import Connection
from pathlib import Path

Word = ct.c_uint32


class Table(ct.Structure):
    """Fixed device entry points shared with dispatch.h."""

    _fields_ = [("echo", Word), ("vote", Word), ("enabled", Word)]


def build(device: str, directory: Path) -> Path:
    """Compile the selected backend into a private, session-local directory."""
    source = Path(__file__).with_name("csrc")
    library = directory / "fqlink.so"
    if device == "cuda":
        compiler = [
            "nvcc",
            "-Xcompiler=-fPIC",
            "-arch=native",
            str(source / "device.cu"),
        ]
    elif device == "cpu":
        compiler = ["c++", "-fPIC", str(source / "runtime.cpp")]
    else:
        raise ValueError(f"unsupported device: {device}")
    subprocess.run(
        [*compiler, "-std=c++17", "-O2", "-shared", "-o", str(library)], check=True
    )
    return library


def worker(
    conn: Connection,
    library: Path,
    rx: ct.Array[ct.c_ubyte],
    tx: ct.Array[ct.c_ubyte],
    size: int,
    count: int,
    entries: tuple[int, int, int],
) -> None:
    """Accept slot indices only. Pipe notifications transfer ownership of a batch."""
    with conn:
        lib = ct.CDLL(str(library))
        lib.fq_open.argtypes = [Word, Word, Table]
        lib.fq_open.restype = ct.c_void_p
        lib.fq_run.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, Word, Word]
        lib.fq_run.restype = ct.c_int
        lib.fq_close.argtypes = [ct.c_void_p]
        lib.fq_close.restype = None
        context = lib.fq_open(size, count, Table(*entries))
        if not context:
            conn.send("device initialization failed")
            return
        try:
            conn.send("ready")
            while (batch := conn.recv()) is not None:
                first, n = batch
                conn.send(lib.fq_run(context, rx, tx, first, n))
        except EOFError:
            return
        finally:
            lib.fq_close(context)

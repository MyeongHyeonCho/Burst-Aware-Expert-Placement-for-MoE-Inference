"""Four-rank flow replay. Units are decimal GB/s, bytes and microseconds."""

import ctypes
import hashlib
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

# One bit per possible source-owner message in row-major, off-diagonal order.
_REMOTE = ~np.eye(4, dtype=bool)
_NFLOWS = 12


def topology(fabric, edge=25.0, uplink=12.5):
    """Return directed path incidence P[source,owner,link], capacities, names.

    Uniform is a nonblocking fabric with finite rank injection and ejection.
    Shared adds one independent uplink per direction between {0,1} and {2,3}.
    """
    if fabric not in ("uniform", "shared"):
        raise ValueError("fabric must be uniform or shared")
    names = [f"{port}{i}" for port in ("tx", "rx") for i in range(4)]
    caps = [edge] * 8
    if fabric == "shared":
        names += ["up01_23", "up23_01"]
        caps += [uplink] * 2
    cap = np.asarray(caps, dtype=np.float64)
    if not np.all(np.isfinite(cap) & (cap > 0)):
        raise ValueError("each link needs a finite positive capacity")
    paths = np.zeros((4, 4, len(cap)), dtype=np.float64)
    for src, dst in zip(*np.where(_REMOTE)):
        paths[src, dst, (src, 4 + dst)] = 1
        if fabric == "shared" and src // 2 != dst // 2:
            paths[src, dst, 8 + src // 2] = 1
    return paths, cap, names


def traffic(n, owner):
    """Aggregate assignments [window,source,expert] into *remote* messages.

    Local assignments consume compute but zero network bytes. Several experts
    of one token at the same destination still contribute separate payloads.
    """
    n, owner = np.asarray(n), np.asarray(owner)
    if n.ndim != 3 or n.shape[1] != 4 or owner.shape != (n.shape[2],):
        raise ValueError("expected counts [W,4,E] and one owner per expert [E]")
    if not np.issubdtype(owner.dtype, np.integer) or np.any((owner < 0) | (owner > 3)):
        raise ValueError("owners must be integer ranks 0..3")
    if not np.issubdtype(n.dtype, np.integer) or np.any(n < 0):
        raise ValueError("assignment counts must be nonnegative integers")
    # Widen before summing. A 64-request window contains 512 assignments.
    messages = n.astype(np.int64, copy=False) @ np.eye(4, dtype=np.int64)[owner]
    messages[:, np.arange(4), np.arange(4)] = 0
    return messages


@lru_cache(maxsize=16)
def _rate_table(encoded_paths, capacities):
    """Max-min fair absolute rates for all 2^12 possible active-flow sets.

    Only the active set and the paths determine rates. For each set, raise all
    unfrozen flows equally until a link saturates. Freeze every flow using that
    link. Recompute residual capacity and continue filling the other flows.
    """
    paths = np.frombuffer(encoded_paths, dtype=np.uint8).reshape(_NFLOWS, -1)
    masks = np.arange(1 << _NFLOWS)[:, None]
    free = (masks & (1 << np.arange(_NFLOWS))) != 0
    rates = np.zeros(free.shape, dtype=np.float64)
    for _ in range(_NFLOWS):
        rows = np.flatnonzero(free.any(axis=1))
        if not len(rows):
            break
        active = free[rows]
        residual = capacities - np.einsum("ij,jk->ik", rates[rows], paths)
        count = active @ paths
        increments = np.full_like(residual, np.inf)
        np.divide(residual, count, out=increments, where=count > 0)
        bottleneck = increments.argmin(axis=1)
        delta = increments[np.arange(len(rows)), bottleneck].clip(min=0)
        rates[rows] += active * delta[:, None]
        free[rows] &= paths.T[bottleneck] == 0
    return rates


@lru_cache(maxsize=1)
def _native():
    """Build the event loop once per source digest. Install atomically for workers."""
    source = Path(__file__).resolve().with_name("replay.cpp")
    build = source.parents[1] / ".work" / "native"
    build.mkdir(exist_ok=True, parents=True)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    library = build / f"replay_{digest}.so"
    if not library.exists():
        with tempfile.TemporaryDirectory(dir=build) as td:
            temp = Path(td) / "replay.so"
            subprocess.run(
                [
                    os.environ.get("CXX", "g++"),
                    "-O3",
                    "-std=c++17",
                    "-fPIC",
                    "-shared",
                    str(source),
                    "-o",
                    str(temp),
                ],
                env={**os.environ, "TMPDIR": td},
                check=True,
            )
            os.replace(temp, library)
    run = ctypes.CDLL(str(library)).replay_phases
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    run.argtypes = (array, ctypes.c_size_t, array, ctypes.c_double, ctypes.c_double, array)
    run.restype = None
    return run


def replay(m, topo, startup=2.0, payload=4096):
    """Return dispatch and combine completion times [W] in microseconds.

    All nonempty messages launch simultaneously and pay the same startup, so
    startup overlaps across messages in each phase. Empty phases cost zero.
    Combine sends the transposed demand along directed return paths after a
    barrier. The two phases are replayed separately even on symmetric fabrics.
    """
    m = np.require(m, dtype=np.float64, requirements=["C", "A"])
    if m.ndim != 3 or m.shape[1:] != (4, 4) or not np.all(np.isfinite(m) & (m >= 0)):
        raise ValueError("expected nonnegative finite message counts [W,4,4]")
    if not np.isfinite(startup) or startup < 0 or not np.isfinite(payload) or payload <= 0:
        raise ValueError("invalid startup or payload")
    paths, cap, _ = topo
    paths, cap = np.asarray(paths), np.asarray(cap, dtype=float)
    if (
        cap.ndim != 1
        or paths.shape != (4, 4, len(cap))
        or not np.all(np.isfinite(cap) & (cap > 0))
        or not np.all((paths == 0) | (paths == 1))
        or not paths[_REMOTE].any(axis=1).all()
    ):
        raise ValueError("each remote message needs a valid directed path")
    rates = _rate_table(paths[_REMOTE].astype(np.uint8).tobytes(), tuple(cap))
    out = np.empty((2, len(m)), dtype=np.float64)
    # Decimal GB/s equals 1000 bytes/µs. Scale counts after replay.
    _native()(m, len(m), rates, payload / 1000.0, startup, out)
    return out[0], out[1]
